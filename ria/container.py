import csv
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Literal, Protocol, Self, cast

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from ria.agent import agent_name, agent_stage_name, has_native_agent_binaries
from ria.fs import read_regular_text, sanitize_terminal_text

sha256_prefix = "@sha256:"
sha256_digest_re = re.compile(r"[0-9a-f]{64}")
env_key_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
buildkit_ws = " \t\x0b\x0c\r"
buildkit_ws_set = frozenset(buildkit_ws)
parser_directive_key_re = re.compile(r"^([A-Za-z][A-Za-z0-9]*)\s*=\s*(.*)$")
valid_dockerfile_directives = frozenset({"syntax", "escape", "check"})
remote_add_schemes = ("http://", "https://", "git://", "ssh://", "ftp://")
scp_git_source_re = re.compile(r"^[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:.+")
oci_ref_name_re = re.compile(
    r"^(?:[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*(?::[0-9]+)?/)?[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*(?:/[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*)*(?::[A-Za-z0-9_][A-Za-z0-9._-]{0,127})?$"
)
dockerfile_opcode_re = re.compile(
    r"^[ \t\x0b\x0c\r]*([^ \t\x0b\x0c\r]+)(?:[ \t\x0b\x0c\r]+|$)"
)
stage_name_re = re.compile(r"[a-z][a-z0-9._-]*")
heredoc_instructions = frozenset({"RUN", "COPY", "ADD"})
heredoc_stop_chars = frozenset(" \t\x0b\x0c\r\n'\"&|;<>()")
heredoc_run_pre_chars = frozenset(" \t\x0b\x0c\r;&|(!{}")
unterminated_heredoc_sentinel = "<unterminated heredoc>"
empty_syntax_directive_sentinel = "<empty syntax directive>"
min_port = 1
max_port = 65_535
harbor_gost_port = 12_345
ascii_space = 32
ascii_del = 127
copy_from_flag_prefix = "--from="
run_mount_flag_prefix = "--mount="
dockerfile_as_min_tokens = 3
env_step_arity = 2
copy_step_arity = 2
run_step_arity = 1
min_quoted_flag_len = 2
min_add_operands_with_dest = 2
copy_or_add_opcodes = frozenset({"COPY", "ADD"})
valid_escape_chars = frozenset({"\\", "`"})
flag_quote_chars = frozenset({'"', "'"})


def find_heredoc_closing_line(
    raw_lines: list[str],
    start: int,
    delim: str,
    *,
    strip_tabs: bool,
) -> int | None:
    for idx in range(start, len(raw_lines)):
        candidate = raw_lines[idx].lstrip("\t") if strip_tabs else raw_lines[idx]
        if candidate == delim:
            return idx
    return None


def is_invalid_heredoc_delim(delim: str) -> bool:
    return not delim or "\r" in delim


def is_heredoc_delim_stop(ch: str, *, stop_on_brace: bool) -> bool:
    return ch in heredoc_stop_chars or (stop_on_brace and ch == "}")


def is_double_quote_escape_at(
    inner: str,
    line: str,
    pos: int,
    length: int,
    escape_char: str,
) -> bool:
    return (
        inner == escape_char
        and pos + 1 < length
        and line[pos + 1] in {'"', escape_char, "$", "`"}
    )


def read_heredoc_delimiter(
    line: str,
    pos: int,
    *,
    escape_char: str = "\\",
    stop_on_brace: bool = False,
) -> tuple[str, int] | None:
    n = len(line)
    while pos < n and line[pos] in buildkit_ws_set:
        pos += 1
    if pos >= n:
        return None
    parts: list[str] = []
    while pos < n:
        ch = line[pos]
        if ch == "'":
            end = line.find("'", pos + 1)
            if end == -1:
                return None
            parts.append(line[pos + 1 : end])
            pos = end + 1
            continue
        if ch == '"':
            pos += 1
            closed = False
            while pos < n:
                inner = line[pos]
                if is_double_quote_escape_at(
                    inner,
                    line,
                    pos,
                    n,
                    escape_char,
                ):
                    parts.append(line[pos + 1])
                    pos += 2
                    continue
                if inner == '"':
                    pos += 1
                    closed = True
                    break
                parts.append(inner)
                pos += 1
            if not closed:
                return None
            continue
        if ch == escape_char:
            if pos + 1 >= n:
                return None
            parts.append(line[pos + 1])
            pos += 2
            continue
        if is_heredoc_delim_stop(ch, stop_on_brace=stop_on_brace):
            break
        parts.append(ch)
        pos += 1
    delim = "".join(parts)
    if is_invalid_heredoc_delim(delim):
        return None
    return delim, pos


def is_heredoc_strip_dash_at(
    line: str,
    pos: int,
    length: int,
) -> bool:
    return pos < length and line[pos] == "-"


def is_ascii_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def is_copy_or_add(opcode: str) -> bool:
    return opcode in copy_or_add_opcodes


def is_heredoc_boundary(
    line: str,
    idx: int,
    start_offset: int,
    opcode: str,
) -> bool:
    if idx == start_offset:
        return True
    prev = line[idx - 1]
    if is_copy_or_add(opcode):
        return prev.isspace()
    if prev in heredoc_run_pre_chars:
        return True
    pos = idx - 1
    while pos >= start_offset and is_ascii_digits(line[pos]):
        pos -= 1
    if pos == idx - 1:
        return False
    return pos < start_offset or line[pos] in heredoc_run_pre_chars


def is_heredoc_operator_at(
    line: str,
    idx: int,
    start_offset: int,
    opcode: str,
) -> bool:
    return (
        line[idx : idx + 2] == "<<"
        and line[idx : idx + 3] != "<<<"
        and is_heredoc_boundary(
            line,
            idx,
            start_offset,
            opcode,
        )
    )


def starts_double_paren_cmd_at(
    line: str,
    idx: int,
    start_offset: int,
) -> bool:
    return line[idx : idx + 2] == "((" and (
        idx == start_offset or line[idx - 1] in heredoc_run_pre_chars
    )


def is_escaped_char_at(
    ch: str,
    escape_char: str,
    idx: int,
    length: int,
) -> bool:
    return ch == escape_char and idx + 1 < length


def skip_double_paren_expr(
    line: str,
    start: int,
    *,
    escape_char: str = "\\",
) -> int:
    n = len(line)
    idx = start
    depth = 2
    in_single = False
    in_double = False
    while idx < n and depth > 0:
        ch = line[idx]
        if in_single:
            if ch == "'":
                in_single = False
            idx += 1
            continue
        if in_double:
            if is_escaped_char_at(
                ch,
                escape_char,
                idx,
                n,
            ):
                idx += 2
                continue
            if ch == '"':
                in_double = False
            idx += 1
            continue
        if ch == "'":
            in_single = True
        elif ch == '"':
            in_double = True
        elif is_escaped_char_at(
            ch,
            escape_char,
            idx,
            n,
        ):
            idx += 2
            continue
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        idx += 1
    return idx


def starts_arith_expansion_at(line: str, idx: int) -> bool:
    return line[idx : idx + 3] == "$(("


def starts_param_brace_at(
    line: str,
    idx: int,
    *,
    enabled: bool = True,
) -> bool:
    return enabled and line[idx : idx + 2] == "${"


def skip_double_quoted_segment(
    line: str,
    start: int,
    *,
    escape_char: str,
    track_param_braces: bool,
) -> int:
    n = len(line)
    idx = start
    stack: list[Literal["double", "brace", "single"]] = ["double"]
    while idx < n and stack:
        state = stack[-1]
        ch = line[idx]
        if state == "single":
            if ch == "'":
                _ = stack.pop()
            idx += 1
            continue
        if state == "double":
            if is_escaped_char_at(
                ch,
                escape_char,
                idx,
                n,
            ):
                idx += 2
                continue
            if starts_param_brace_at(
                line,
                idx,
                enabled=track_param_braces,
            ):
                stack.append("brace")
                idx += 2
                continue
            if ch == '"':
                _ = stack.pop()
            idx += 1
            continue
        if is_escaped_char_at(
            ch,
            escape_char,
            idx,
            n,
        ):
            idx += 2
            continue
        if ch == "'":
            stack.append("single")
        elif ch == '"':
            stack.append("double")
        elif starts_param_brace_at(line, idx):
            stack.append("brace")
            idx += 2
            continue
        elif ch == "}":
            _ = stack.pop()
        idx += 1
    return idx


def is_closing_param_brace(ch: str, brace_depth: int) -> bool:
    return ch == "}" and brace_depth > 0


def is_string_list(parsed: object) -> bool:
    return isinstance(parsed, list) and all(
        isinstance(item, str) for item in cast(list[object], parsed)
    )


def is_bracketed_json_text(cleaned: str) -> bool:
    return cleaned.startswith("[") and cleaned.endswith("]")


def parse_dockerfile_json_array(body: str) -> list[str] | None:
    cleaned = body.strip()
    if not is_bracketed_json_text(cleaned):
        return None
    try:
        parsed = cast(object, json.loads(cleaned))
    except json.JSONDecodeError, RecursionError:
        return None
    if is_string_list(parsed):
        return cast(list[str], parsed)
    return None


def is_dockerfile_json_array(body: str) -> bool:
    return parse_dockerfile_json_array(body) is not None


def is_end_of_flags_marker(word: str, *, saw_quote_or_escape: bool) -> bool:
    return word == "--" and not saw_quote_or_escape


def is_unterminated_flag_token(in_quote: str | None, *, escaped: bool) -> bool:
    return in_quote is not None or escaped


def is_flag_quote_char(ch: str) -> bool:
    return ch in flag_quote_chars


def is_flag_end(
    rest: str,
    idx: int,
    length: int,
) -> bool:
    return idx >= length or not rest.startswith("--", idx)


def split_instruction_flags_and_body(
    rest: str, *, escape_char: str = "\\"
) -> tuple[str, list[str], str | None]:
    tokens: list[str] = []
    n = len(rest)
    idx = 0
    while idx < n:
        while idx < n and rest[idx].isspace():
            idx += 1
        if is_flag_end(
            rest,
            idx,
            n,
        ):
            break
        word_start = idx
        buf: list[str] = []
        in_quote: str | None = None
        escaped = False
        saw_quote_or_escape = False
        while idx < n:
            ch = rest[idx]
            if escaped:
                buf.append(ch)
                escaped = False
                idx += 1
                continue
            if ch == escape_char:
                escaped = True
                saw_quote_or_escape = True
                idx += 1
                continue
            if in_quote is not None:
                if ch == in_quote:
                    in_quote = None
                else:
                    buf.append(ch)
                idx += 1
                continue
            if is_flag_quote_char(ch):
                in_quote = ch
                saw_quote_or_escape = True
                idx += 1
                continue
            if ch.isspace():
                break
            buf.append(ch)
            idx += 1
        if is_unterminated_flag_token(in_quote, escaped=escaped):
            return rest[idx:], tokens, rest[word_start:idx]
        word = "".join(buf)
        if is_end_of_flags_marker(word, saw_quote_or_escape=saw_quote_or_escape):
            break
        tokens.append(word)
    return rest[idx:], tokens, None


def heredoc_scan_start(line: str) -> tuple[str, int] | None:
    match = dockerfile_opcode_re.match(line)
    if match is None:
        return None
    opcode = match.group(1).upper()
    offset = match.end()
    if opcode == "ONBUILD":
        second = dockerfile_opcode_re.match(line[offset:])
        if second is None:
            return None
        opcode = second.group(1).upper()
        offset += second.end()
    if opcode not in heredoc_instructions:
        return None
    return opcode, offset


def extract_heredoc_delimiters(
    line: str, *, escape_char: str = "\\"
) -> list[tuple[str, bool]]:
    header = heredoc_scan_start(line)
    if header is None:
        return []
    opcode, start_offset = header
    remaining_body, _, _ = split_instruction_flags_and_body(
        line[start_offset:], escape_char=escape_char
    )
    if is_dockerfile_json_array(remaining_body):
        return []
    word_esc = escape_char if opcode in {"COPY", "ADD"} else "\\"
    found: list[tuple[str, bool]] = []
    idx = start_offset
    n = len(line)
    in_single = False
    brace_depth = 0
    while idx < n:
        ch = line[idx]
        if in_single:
            if ch == "'":
                in_single = False
            idx += 1
            continue
        if opcode == "RUN":
            if starts_param_brace_at(line, idx):
                brace_depth += 1
                idx += 2
                continue
            if is_closing_param_brace(ch, brace_depth):
                brace_depth -= 1
                idx += 1
                continue
        if brace_depth == 0:
            if ch == "'":
                in_single = True
                idx += 1
                continue
            if ch == '"':
                idx = skip_double_quoted_segment(
                    line,
                    idx + 1,
                    escape_char=word_esc,
                    track_param_braces=opcode == "RUN",
                )
                continue
        if is_escaped_char_at(
            ch,
            word_esc,
            idx,
            n,
        ):
            idx += 2
            continue
        if opcode == "RUN":
            if starts_arith_expansion_at(line, idx):
                idx = skip_double_paren_expr(
                    line,
                    idx + 3,
                    escape_char=word_esc,
                )
                continue
            if starts_double_paren_cmd_at(
                line,
                idx,
                start_offset,
            ):
                idx = skip_double_paren_expr(
                    line,
                    idx + 2,
                    escape_char=word_esc,
                )
                continue
        if is_heredoc_operator_at(
            line,
            idx,
            start_offset,
            opcode,
        ):
            pos = idx + 2
            strip_tabs = False
            if is_heredoc_strip_dash_at(
                line,
                pos,
                n,
            ):
                strip_tabs = True
                pos += 1
            parsed = read_heredoc_delimiter(
                line,
                pos,
                escape_char=word_esc,
                stop_on_brace=brace_depth > 0,
            )
            if parsed is not None:
                delim, end_pos = parsed
                found.append((delim, strip_tabs))
                idx = end_pos
                continue
        idx += 1
    return found


def strip_trailing_escape(line: str, escape_char: str) -> tuple[str, bool]:
    trimmed_end = line.rstrip(" \t\r")
    if trimmed_end.endswith(escape_char):
        return trimmed_end[:-1], True
    return line, False


def is_blank_or_comment_line(stripped: str) -> bool:
    return not stripped or stripped.startswith("#")


def is_valid_escape_char(val: str) -> bool:
    return val in valid_escape_chars


def is_invalid_directive_key(key: str, seen: set[str]) -> bool:
    return key not in valid_dockerfile_directives or key in seen


def match_directive_line(line: str, *, prefix: str) -> tuple[str, str] | None:
    stripped = line.lstrip()
    if not stripped.startswith(prefix):
        return None
    after = stripped[len(prefix) :].lstrip()
    matched = parser_directive_key_re.match(after)
    if matched is None:
        return None
    return matched.group(1).lower(), matched.group(2).strip()


def is_valid_syntax_tokens(tokens: list[str]) -> bool:
    return len(tokens) == 1 and is_digest_pinned_ref(tokens[0])


def check_syntax_directive_value(val: str, unpinned_directives: list[str]) -> None:
    syntax_tokens = val.split()
    if not is_valid_syntax_tokens(syntax_tokens):
        unpinned_directives.append(val or empty_syntax_directive_sentinel)


def has_multiple_items(items: Sequence[object]) -> bool:
    return len(items) > 1


def collect_syntax_values(top_pairs: list[tuple[str, object]]) -> list[object]:
    return [val for key, val in top_pairs if key == "syntax"]


def is_valid_json_directive_root(
    parsed: object,
    root_pairs: list[list[tuple[str, object]]],
) -> bool:
    return isinstance(parsed, dict) and bool(root_pairs)


def detect_json_syntax_directive(
    lines: Sequence[str], unpinned_directives: list[str]
) -> None:
    joined = "\n".join(lines).lstrip()
    if not joined.startswith("{"):
        return
    root_pairs: list[list[tuple[str, object]]] = []

    def capture_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        root_pairs.append(pairs)
        return dict(pairs)

    try:
        parsed = cast(object, json.loads(joined, object_pairs_hook=capture_pairs))
    except json.JSONDecodeError, RecursionError:
        return
    if not is_valid_json_directive_root(parsed, root_pairs):
        return
    top_pairs = root_pairs[-1]
    syntax_vals = collect_syntax_values(top_pairs)
    if not syntax_vals:
        return
    if has_multiple_items(syntax_vals):
        unpinned_directives.append(empty_syntax_directive_sentinel)
    for raw_val in syntax_vals:
        val_str = raw_val.strip() if isinstance(raw_val, str) else str(raw_val)
        check_syntax_directive_value(val_str, unpinned_directives)


def should_try_slash_directive(*, found_syntax: bool, saw_hash: bool) -> bool:
    return not found_syntax and not saw_hash


def detect_comment_syntax_directive(
    lines: Sequence[str],
    *,
    prefix: str,
    unpinned_directives: list[str],
) -> tuple[bool, bool]:
    seen: set[str] = set()
    saw_any = False
    for line in lines:
        parsed = match_directive_line(line, prefix=prefix)
        if parsed is None:
            break
        key, val = parsed
        if is_invalid_directive_key(key, seen):
            break
        saw_any = True
        seen.add(key)
        if key == "syntax":
            check_syntax_directive_value(val, unpinned_directives)
            return True, True
    return saw_any, False


def parse_dockerfile_directives(
    raw_lines: Sequence[str],
) -> tuple[str, list[str], int]:
    escape_char = "\\"
    unpinned_directives: list[str] = []
    directive_start = 1 if (raw_lines and raw_lines[0].startswith("#!")) else 0
    post_shebang = raw_lines[directive_start:]

    saw_hash, found_syntax = detect_comment_syntax_directive(
        post_shebang,
        prefix="#",
        unpinned_directives=unpinned_directives,
    )
    if should_try_slash_directive(found_syntax=found_syntax, saw_hash=saw_hash):
        _, found_syntax = detect_comment_syntax_directive(
            post_shebang,
            prefix="//",
            unpinned_directives=unpinned_directives,
        )
    if not found_syntax:
        detect_json_syntax_directive(post_shebang, unpinned_directives)

    seen_directives: set[str] = set()
    idx = directive_start
    while idx < len(raw_lines):
        parsed = match_directive_line(raw_lines[idx], prefix="#")
        if parsed is None:
            break
        key, val = parsed
        if is_invalid_directive_key(key, seen_directives):
            break
        seen_directives.add(key)
        if key == "escape":
            if not is_valid_escape_char(val):
                break
            escape_char = val
        idx += 1
    return escape_char, unpinned_directives, idx


def split_dockerfile_lines_strict(text: str) -> list[str]:
    clean = text.removeprefix("\ufeff")
    if not clean:
        return []
    clean = clean.removesuffix("\n")
    return [line.rstrip("\r") for line in clean.split("\n")]


def is_quoted_flag_value(cleaned: str) -> bool:
    return (
        len(cleaned) >= min_quoted_flag_len
        and cleaned[0] == cleaned[-1]
        and cleaned[0] in flag_quote_chars
    )


def unquote_flag_value(raw: str) -> str:
    cleaned = raw.strip()
    if is_quoted_flag_value(cleaned):
        return cleaned[1:-1]
    return cleaned


def is_mount_from_pair(key: str, sep: str) -> bool:
    return bool(sep) and key.strip().lower() == "from"


def is_single_csv_row(rows: list[list[str]]) -> bool:
    return len(rows) == 1


def extract_mount_from_sources(tokens: Sequence[str]) -> list[str]:
    sources: list[str] = []
    for tok in tokens:
        if not tok.startswith("--"):
            break
        if not tok.lower().startswith(run_mount_flag_prefix):
            continue
        spec = tok[len(run_mount_flag_prefix) :].strip()
        try:
            rows = list(csv.reader([spec], strict=True))
        except csv.Error:
            sources.append(spec or tok)
            continue
        if not is_single_csv_row(rows):
            sources.append(spec or tok)
            continue
        for item in rows[0]:
            key, sep, value = item.partition("=")
            if is_mount_from_pair(key, sep):
                cleaned = unquote_flag_value(value.strip())
                if cleaned:
                    sources.append(cleaned)
    return sources


def is_remote_add_source(source: str) -> bool:
    cleaned = source.strip().strip("\"'")
    if not cleaned:
        return False
    lower = cleaned.lower()
    if lower.startswith(remote_add_schemes):
        return True
    base = lower.split("#", 1)[0].split("?", 1)[0]
    if base.endswith(".git"):
        return True
    return scp_git_source_re.match(cleaned) is not None


def collect_remote_add_sources(candidates: Sequence[str]) -> list[str]:
    return [src for src in candidates if is_remote_add_source(src)]


def extract_add_remote_sources(remaining_body: str) -> list[str]:
    json_args = parse_dockerfile_json_array(remaining_body)
    operands = json_args if json_args is not None else remaining_body.split()
    if not operands:
        return []
    candidates = (
        operands[:-1] if len(operands) >= min_add_operands_with_dest else operands
    )
    return collect_remote_add_sources(candidates)


def is_unpinned_external_ref(ref: str, stages: set[str]) -> bool:
    lower = ref.lower()
    return lower != "scratch" and lower not in stages and not is_digest_pinned_ref(ref)


def is_local_stage_index(source: str, stage_count: int) -> bool:
    return is_ascii_digits(source) and 0 <= int(source) < stage_count


def check_external_source(
    source: str,
    stages: set[str],
    stage_count: int,
    unpinned: list[str],
) -> None:
    if not source:
        return
    if is_local_stage_index(source, stage_count):
        return
    if is_unpinned_external_ref(source, stages):
        unpinned.append(source)


def has_stage_alias(args: Sequence[str]) -> bool:
    return len(args) >= dockerfile_as_min_tokens and args[1].upper() == "AS"


def collect_from_args(tokens: Sequence[str]) -> list[str]:
    return [tok for tok in tokens if not tok.startswith("--")]


def has_control_chars(value: str) -> bool:
    return any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in value)


class resource_spec(Protocol):
    @property
    def cpus(self) -> int | float | None: ...

    @property
    def gpus(self) -> int | None: ...

    @property
    def memory_mb(self) -> int | None: ...

    @property
    def gpu_types(self) -> list[str]: ...

    @property
    def env(self) -> dict[str, str]: ...


def has_whitespace_or_control(value: str) -> bool:
    return has_control_chars(value) or any(ch.isspace() for ch in value)


def is_invalid_digest_parts(
    name: str,
    sep: str,
    digest: str,
) -> bool:
    return not sep or not name or not sha256_digest_re.fullmatch(digest)


def is_clean_token(value: str) -> bool:
    return (
        bool(value.strip())
        and not has_control_chars(value)
        and not any(ch.isspace() for ch in value)
    )


def is_invalid_gpu_type(gpu_type: str) -> bool:
    return not gpu_type.strip() or has_control_chars(gpu_type)


def has_gpu_types_without_gpus(spec: resource_spec) -> bool:
    return bool(spec.gpu_types) and (spec.gpus is None or spec.gpus <= 0)


def is_invalid_positive_int(value: int | None) -> bool:
    return isinstance(value, bool) or (value is not None and value <= 0)


def is_invalid_gpus(gpus: int | None) -> bool:
    return isinstance(gpus, bool) or (gpus is not None and gpus < 0)


def is_invalid_cpus(cpus: float | None) -> bool:
    return isinstance(cpus, bool) or (
        cpus is not None and (not math.isfinite(cpus) or cpus <= 0)
    )


def ensure_refs_pinned(
    unpinned: Sequence[str],
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    if not unpinned:
        return
    safe_label = sanitize_terminal_text(label)
    refs = ", ".join(repr(sanitize_terminal_text(ref)) for ref in unpinned)
    msg = f"{safe_label} has unpinned image ref(s): {refs}; pin an @sha256:<digest>"
    if dangerously_allow_unpinned_containers:
        print(f"WARNING: {msg}", file=sys.stderr)
        return
    raise ValueError(f"{msg} or pass --dangerously-allow-unpinned-containers")


def parse_dockerfile(text: str) -> parsed_dockerfile:
    """Parse Dockerfile text in O(N) time matching BuildKit line, escape, directive, and heredoc rules."""
    raw_lines = split_dockerfile_lines_strict(text)
    escape_char, unpinned_directives, start_idx = parse_dockerfile_directives(raw_lines)
    entries: list[dockerfile_entry] = []
    trailing_continuation = False
    if start_idx > 0:
        entries.append(
            dockerfile_entry(kind="passthrough", raw_lines=tuple(raw_lines[:start_idx]))
        )
    idx = start_idx
    total = len(raw_lines)
    while idx < total:
        line = raw_lines[idx]
        stripped_ascii = line.strip(buildkit_ws)
        if is_blank_or_comment_line(stripped_ascii):
            entries.append(dockerfile_entry(kind="passthrough", raw_lines=(line,)))
            idx += 1
            continue
        group: list[str] = [line]
        parts: list[str] = []
        chunk, continued = strip_trailing_escape(line.lstrip(buildkit_ws), escape_char)
        parts.append(chunk)
        idx += 1
        while continued and idx < total:
            nxt = raw_lines[idx]
            group.append(nxt)
            idx += 1
            nxt_stripped = nxt.strip(buildkit_ws)
            if is_blank_or_comment_line(nxt_stripped):
                continue
            nxt_chunk, continued = strip_trailing_escape(nxt, escape_char)
            parts.append(nxt_chunk)
        if continued:
            trailing_continuation = True
        logical_line = "".join(parts)
        delims = extract_heredoc_delimiters(logical_line, escape_char=escape_char)
        heredoc_lines: list[str] = []
        heredoc_unclosed = False
        cursor = idx
        for delim, strip_tabs in delims:
            close_idx = find_heredoc_closing_line(
                raw_lines,
                cursor,
                delim,
                strip_tabs=strip_tabs,
            )
            if close_idx is None:
                heredoc_lines.extend(raw_lines[cursor:])
                cursor = total
                heredoc_unclosed = True
                break
            heredoc_lines.extend(raw_lines[cursor : close_idx + 1])
            cursor = close_idx + 1
        entries.append(
            dockerfile_entry(
                kind="instruction",
                raw_lines=tuple(group),
                logical_line=logical_line,
                heredoc_lines=tuple(heredoc_lines),
                heredoc_unclosed=heredoc_unclosed,
            )
        )
        idx = cursor
    return parsed_dockerfile(
        escape_char=escape_char,
        unpinned_directives=tuple(unpinned_directives),
        entries=tuple(entries),
        trailing_continuation=trailing_continuation,
    )


def ensure_no_remote_add_sources(sources: Sequence[str], *, label: str) -> None:
    if not sources:
        return
    safe_label = sanitize_terminal_text(label)
    refs = ", ".join(repr(sanitize_terminal_text(src)) for src in sources)
    raise ValueError(
        f"{safe_label} uses forbidden remote ADD source(s): {refs}; fetch assets explicitly inside a pinned build instead"
    )


def dockerfile_unpinned_refs_text(text: str) -> tuple[str, ...]:
    """Return unpinned external image refs from directives, `FROM`, `COPY/ADD --from=`, and `RUN --mount=from=`."""
    parsed = parse_dockerfile(text)
    unpinned: list[str] = list(parsed.unpinned_directives)
    stages: set[str] = set()
    stage_count = 0
    for entry in parsed.entries:
        if entry.kind != "instruction":
            continue
        if entry.heredoc_unclosed:
            unpinned.append(unterminated_heredoc_sentinel)
        line = entry.logical_line
        first = dockerfile_opcode_re.match(line)
        if first is None:
            continue
        opcode = first.group(1).upper()
        rest = line[first.end() :]
        if opcode == "ONBUILD":
            second = dockerfile_opcode_re.match(rest)
            if second is None:
                continue
            opcode = second.group(1).upper()
            rest = rest[second.end() :]
        match opcode:
            case "FROM":
                tokens = rest.split()
                args = collect_from_args(tokens)
                if not args:
                    continue
                ref = args[0]
                if is_unpinned_external_ref(ref, stages):
                    unpinned.append(ref)
                stage_count += 1
                if has_stage_alias(args):
                    stage_name = args[2].lower()
                    if stage_name_re.fullmatch(stage_name):
                        stages.add(stage_name)
            case "COPY" | "ADD":
                remaining_body, flags, malformed = split_instruction_flags_and_body(
                    rest, escape_char=parsed.escape_char
                )
                if malformed is not None:
                    unpinned.append(malformed)
                for tok in flags:
                    if not tok.lower().startswith(copy_from_flag_prefix):
                        continue
                    source = unquote_flag_value(tok[len(copy_from_flag_prefix) :])
                    check_external_source(
                        source,
                        stages,
                        stage_count,
                        unpinned,
                    )
                if opcode == "ADD":
                    unpinned.extend(extract_add_remote_sources(remaining_body))
            case "RUN":
                _, flags, malformed = split_instruction_flags_and_body(
                    rest, escape_char=parsed.escape_char
                )
                if malformed is not None:
                    unpinned.append(malformed)
                for source in extract_mount_from_sources(flags):
                    check_external_source(
                        source,
                        stages,
                        stage_count,
                        unpinned,
                    )
            case _:
                pass
    return tuple(unpinned)


def dockerfile_remote_add_sources_text(text: str) -> tuple[str, ...]:
    parsed = parse_dockerfile(text)
    found: list[str] = []
    for entry in parsed.entries:
        if entry.kind != "instruction":
            continue
        line = entry.logical_line
        first = dockerfile_opcode_re.match(line)
        if first is None:
            continue
        opcode = first.group(1).upper()
        rest = line[first.end() :]
        if opcode == "ONBUILD":
            second = dockerfile_opcode_re.match(rest)
            if second is None:
                continue
            opcode = second.group(1).upper()
            rest = rest[second.end() :]
        if opcode == "ADD":
            remaining_body, _, _ = split_instruction_flags_and_body(
                rest, escape_char=parsed.escape_char
            )
            found.extend(extract_add_remote_sources(remaining_body))
    return tuple(found)


def validate_env_key(key: str, *, label: str = "env var") -> str:
    if not env_key_re.fullmatch(key):
        raise ValueError(f"invalid {label} name: {key!r}")
    return key


def is_digest_pinned_ref(ref: str) -> bool:
    name, sep, digest = ref.partition(sha256_prefix)
    if is_invalid_digest_parts(
        name,
        sep,
        digest,
    ):
        return False
    if has_whitespace_or_control(name):
        return False
    return oci_ref_name_re.fullmatch(name) is not None


def is_dockerfile_name(name: str) -> bool:
    lower = name.lower()
    return (
        lower == "dockerfile"
        or lower.startswith("dockerfile.")
        or lower.endswith(".dockerfile")
    )


def split_nonempty_slash_parts(path_str: str) -> list[str]:
    return [part for part in path_str.split("/") if part]


def split_instruction_flags(rest: str, *, escape_char: str = "\\") -> list[str]:
    _, tokens, malformed = split_instruction_flags_and_body(
        rest, escape_char=escape_char
    )
    if malformed is not None:
        tokens.append(malformed)
    return tokens


def is_missing_dockerfile(dockerfile: Path | None) -> bool:
    return dockerfile is not None and not dockerfile.is_file()


def is_invalid_sidecar_command_token(token: str) -> bool:
    return not token or has_control_chars(token)


def is_invalid_sidecar_artifact(artifact: str) -> bool:
    return (
        not artifact
        or artifact != artifact.strip()
        or has_control_chars(artifact)
        or any(ch.isspace() for ch in artifact)
        or "\\" in artifact
        or "$" in artifact
        or "//" in artifact
        or not artifact.startswith("/sidecar/")
    )


@dataclass(frozen=True, slots=True)
class dockerfile_entry:
    """Single passthrough block or BuildKit logical instruction with raw lines and heredocs."""

    kind: Literal["passthrough", "instruction"]
    raw_lines: tuple[str, ...]
    logical_line: str = ""
    heredoc_lines: tuple[str, ...] = ()
    heredoc_unclosed: bool = False


@dataclass(frozen=True, slots=True)
class parsed_dockerfile:
    """Single-pass BuildKit-accurate Dockerfile parse result."""

    escape_char: str
    unpinned_directives: tuple[str, ...]
    entries: tuple[dockerfile_entry, ...]
    trailing_continuation: bool = False


def is_invalid_run_args(args: tuple[str, ...]) -> bool:
    return len(args) != run_step_arity or not args[0].strip()


def is_invalid_port(port: int) -> bool:
    return isinstance(port, bool) or not min_port <= port <= max_port


def is_invalid_copy_pair(src_str: str, dst_str: str) -> bool:
    return (
        not src_str.strip()
        or not dst_str.strip()
        or has_control_chars(src_str)
        or has_control_chars(dst_str)
    )


def is_invalid_apt_pkg(pkg: str) -> bool:
    return not is_clean_token(pkg) or pkg.startswith("-")


def has_run_line_break_or_nul(cmd: str) -> bool:
    return "\n" in cmd or "\r" in cmd or "\x00" in cmd


def has_layers_on_dockerfile(img: image) -> bool:
    return img.dockerfile is not None and bool(img.steps or img.agents)


def has_invalid_base_ref(base: str | None) -> bool:
    return base is not None and not is_clean_token(base)


def has_empty_copy_endpoint(src_str: str, dst: str) -> bool:
    return not src_str.strip() or not dst.strip()


def has_duplicate_agents(agents: tuple[agent_name, ...]) -> bool:
    return len(set(agents)) != len(agents)


def has_dot_segments(parts: list[str]) -> bool:
    return "." in parts or ".." in parts


def has_both_or_neither_source(img: image) -> bool:
    return (img.base is None) == (img.dockerfile is None)


def has_arity(args: tuple[str, ...], expected: int) -> bool:
    return len(args) == expected


def dockerfile_unpinned_refs(path: Path) -> tuple[str, ...]:
    """Return unpinned external image refs from a regular Dockerfile."""
    return dockerfile_unpinned_refs_text(read_regular_text(path, context="Dockerfile"))


@dataclass(frozen=True, slots=True)
class image_step:
    """Single immutable Dockerfile layer operation."""

    kind: Literal["apt", "env", "run", "copy"]
    args: tuple[str, ...]

    def __post_init__(self) -> None:
        match self.kind:
            case "apt":
                if not self.args:
                    raise ValueError("image.apt() requires at least one package")
                for pkg in self.args:
                    if is_invalid_apt_pkg(pkg):
                        raise ValueError(f"invalid apt package name: {pkg!r}")
            case "env":
                if not has_arity(self.args, env_step_arity):
                    raise ValueError("image.env() step requires (key, value)")
                _ = validate_env_key(self.args[0], label="image env var")
            case "run":
                if is_invalid_run_args(self.args):
                    raise ValueError("image.run() command must be non-empty")
                if has_run_line_break_or_nul(self.args[0]):
                    raise ValueError(
                        "image.run() command must be a single line without newlines"
                    )
                if self.args[0].rstrip(" \t\r").endswith("\\"):
                    raise ValueError(
                        "image.run() command cannot end with a trailing backslash continuation"
                    )
            case "copy":
                if not has_arity(self.args, copy_step_arity):
                    raise ValueError("image.copy() step requires (src, dst)")
                src_str, dst_str = self.args
                if is_invalid_copy_pair(src_str, dst_str):
                    raise ValueError(
                        f"image.copy() requires clean non-empty src and dst, got {(src_str, dst_str)!r}"
                    )


@dataclass(frozen=True, slots=True)
class image:
    """Immutable Dockerfile DSL or raw Dockerfile reference."""

    base: str | None = None
    dockerfile: Path | None = None
    steps: tuple[image_step, ...] = ()
    agents: tuple[agent_name, ...] = ()

    def __post_init__(self) -> None:
        if has_both_or_neither_source(self):
            raise ValueError("image requires exactly one of 'base' or 'dockerfile'")
        if has_layers_on_dockerfile(self):
            raise ValueError(
                "cannot layer steps or agents onto image.from_dockerfile()"
            )
        if has_invalid_base_ref(self.base):
            raise ValueError(f"invalid base image ref: {self.base!r}")
        if has_duplicate_agents(self.agents):
            raise ValueError(f"duplicate agent builder on image: {self.agents!r}")

    @classmethod
    def from_base(cls, ref: str) -> Self:
        return cls(base=ref)

    @classmethod
    def from_dockerfile(cls, path: str | Path) -> Self:
        return cls(dockerfile=Path(path))

    def append_steps(self, *new_steps: image_step) -> Self:
        return replace(self, steps=(*self.steps, *new_steps))

    def apt(self, *packages: str) -> Self:
        if not packages:
            raise ValueError("image.apt() requires at least one package")
        for pkg in packages:
            if not is_clean_token(pkg):
                raise ValueError(f"invalid apt package name: {pkg!r}")
        return self.append_steps(image_step(kind="apt", args=packages))

    def env(self, **vars: str) -> Self:
        if not vars:
            raise ValueError("image.env() requires at least one variable")
        return self.append_steps(
            *(image_step(kind="env", args=(key, value)) for key, value in vars.items())
        )

    def run(self, *commands: str) -> Self:
        if not commands:
            raise ValueError("image.run() requires at least one command")
        for cmd in commands:
            if not cmd.strip():
                raise ValueError("image.run() command must be non-empty")
        return self.append_steps(
            *(image_step(kind="run", args=(cmd,)) for cmd in commands)
        )

    def copy(
        self,
        src: str | Path,
        dst: str,
    ) -> Self:
        src_str = str(src)
        if has_empty_copy_endpoint(src_str, dst):
            raise ValueError("image.copy() requires non-empty src and dst")
        return self.append_steps(image_step(kind="copy", args=(src_str, dst)))

    def append_agent(self, name: agent_name) -> Self:
        dockerfile = self.dockerfile
        if dockerfile is not None:
            raise ValueError("cannot layer agent builders onto image.from_dockerfile()")
        if name in self.agents:
            raise ValueError(f"agent builder {name!r} already added to image")
        return replace(self, agents=(*self.agents, name))

    def claude_code(self) -> Self:
        return self.append_agent(agent_name.claude_code)

    def codex(self) -> Self:
        return self.append_agent(agent_name.codex)

    def antigravity(self) -> Self:
        return self.append_agent(agent_name.antigravity_cli)

    def terminus_2(self) -> Self:
        return self.append_agent(agent_name.terminus_2)

    def unpinned_refs(self) -> tuple[str, ...]:
        """Return unpinned external image refs across base, steps, and raw Dockerfiles."""
        base = self.base
        if base is not None:
            lines: list[str] = []
            if has_native_agent_binaries(self.agents):
                lines.append(f"FROM {base} AS {agent_stage_name}")
            lines.append(f"FROM {base}")
            for step in self.steps:
                match step.kind:
                    case "env":
                        lines.append(f"ENV {step.args[0]}={json.dumps(step.args[1])}")
                    case "run":
                        lines.append(f"RUN {step.args[0]}")
                    case "copy":
                        lines.append(f"COPY {json.dumps([step.args[0], step.args[1]])}")
                    case "apt":
                        pass
            return dockerfile_unpinned_refs_text("\n".join(lines) + "\n")
        assert self.dockerfile is not None
        return dockerfile_unpinned_refs(self.dockerfile)

    @property
    def is_pinned(self) -> bool:
        """True if every external image ref uses an immutable `@sha256:<64-hex>` digest."""
        if is_missing_dockerfile(self.dockerfile):
            return False
        return not self.unpinned_refs()


def check_container_resources(
    spec: resource_spec,
    *,
    storage_mb: int | None = None,
    env_label: str,
) -> None:
    if is_invalid_cpus(spec.cpus):
        raise ValueError(f"cpus must be > 0 and finite, got {spec.cpus}")
    if is_invalid_gpus(spec.gpus):
        raise ValueError(f"gpus must be >= 0, got {spec.gpus}")
    if is_invalid_positive_int(spec.memory_mb):
        raise ValueError(f"memory_mb must be > 0, got {spec.memory_mb}")
    if is_invalid_positive_int(storage_mb):
        raise ValueError(f"storage_mb must be > 0, got {storage_mb}")
    if has_gpu_types_without_gpus(spec):
        raise ValueError("gpu_types requires gpus > 0")
    for gpu_type in spec.gpu_types:
        if is_invalid_gpu_type(gpu_type):
            raise ValueError(
                f"gpu_types entries must be non-empty strings without control chars, got {gpu_type!r}"
            )
    for key in spec.env:
        _ = validate_env_key(key, label=env_label)


class container(BaseModel):
    """Container image, uv venv directory, and hardware resource config."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    image: image
    venv: Path | None = None
    cpus: int | float | None = None
    gpus: int | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpu_types: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_resources(self) -> Self:
        check_container_resources(
            self,
            storage_mb=self.storage_mb,
            env_label="container env var",
        )
        return self


class sidecar(BaseModel):
    """Compose sidecar service attached to a stage."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    image: image
    cpus: int | float | None = None
    gpus: int | None = None
    memory_mb: int | None = None
    gpu_types: list[str] = Field(default_factory=list)
    ports: list[StrictInt] = Field(default_factory=list)
    command: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_sidecar(self) -> Self:
        if self.image.agents:
            raise ValueError("sidecar image cannot use agent CLI builders")
        check_container_resources(self, env_label="sidecar env var")
        seen_ports: set[int] = set()
        for port in self.ports:
            if is_invalid_port(port):
                raise ValueError(f"port must be in {min_port}..{max_port}, got {port}")
            if port == harbor_gost_port:
                raise ValueError(
                    f"port {harbor_gost_port} is reserved by Harbor's egress proxy"
                )
            if port in seen_ports:
                raise ValueError(f"duplicate sidecar port: {port}")
            seen_ports.add(port)
        for token in self.command:
            if is_invalid_sidecar_command_token(token):
                raise ValueError(
                    f"sidecar command items must be non-empty without control chars, got {token!r}"
                )
        for artifact in self.artifacts:
            if is_invalid_sidecar_artifact(artifact):
                raise ValueError(
                    f"sidecar artifact must be a clean absolute path under /sidecar/<name>/: {artifact!r}"
                )
            parts = split_nonempty_slash_parts(artifact)
            if has_dot_segments(parts):
                raise ValueError(
                    f"sidecar artifact must not contain '.' or '..': {artifact!r}"
                )
        return self
