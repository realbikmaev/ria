import csv
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from ria.core.file_io import read_regular_text
from ria.core.terminal import sanitize_terminal_text
from ria.parse.dockerfile_flags import (
    dockerfile_opcode_re,
    flag_quote_chars,
    is_ascii_digits,
    parse_dockerfile_json_array,
    split_instruction_flags_and_body,
    split_instruction_flags_strict,
)
from ria.parse.dockerfile_heredoc import unterminated_heredoc_sentinel
from ria.parse.dockerfile_lex import parse_dockerfile
from ria.parse.dockerfile_ref import is_digest_pinned_ref

run_mount_flag_prefix = "--mount="
scp_git_source_re = re.compile(r"^[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:.+")
remote_add_schemes = ("http://", "https://", "git://", "ssh://", "ftp://")
remote_add_flag_prefixes = ("--checksum=", "--keep-git-dir")
min_add_operands_with_dest = 2
stage_name_re = re.compile(r"[a-z][a-z0-9._-]*")
copy_from_flag_prefix = "--from="
dockerfile_as_min_tokens = 3
min_quoted_flag_len = 2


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


def is_scp_git_source(candidate: str) -> bool:
    return scp_git_source_re.match(candidate) is not None


def is_escape_pair_at(
    ch: str,
    escape_char: str,
    idx: int,
    n: int,
) -> bool:
    return ch == escape_char and idx + 1 < n


def unescape_add_operand(raw: str, *, escape_char: str) -> str:
    chars: list[str] = []
    idx = 0
    n = len(raw)
    while idx < n:
        ch = raw[idx]
        if is_escape_pair_at(
            ch,
            escape_char,
            idx,
            n,
        ):
            chars.append(raw[idx + 1])
            idx += 2
            continue
        if ch not in flag_quote_chars:
            chars.append(ch)
        idx += 1
    return "".join(chars)


def is_remote_add_source(source: str, *, escape_char: str = "\\") -> bool:
    for candidate in (
        source.strip().strip("\"'"),
        unescape_add_operand(source.strip(), escape_char=escape_char),
    ):
        if not candidate:
            continue
        if "$" in candidate:
            return True
        lower = candidate.lower()
        if lower.startswith(remote_add_schemes):
            return True
        base = lower.split("#", 1)[0].split("?", 1)[0]
        if base.endswith(".git"):
            return True
        if is_scp_git_source(candidate):
            return True
    return False


def collect_remote_add_sources(
    candidates: Sequence[str],
    *,
    escape_char: str = "\\",
) -> list[str]:
    return [
        src for src in candidates if is_remote_add_source(src, escape_char=escape_char)
    ]


def is_remote_only_add_flag(flag: str) -> bool:
    lower = flag.lower()
    return any(
        lower == prefix or lower.startswith(prefix)
        for prefix in remote_add_flag_prefixes
    )


def extract_add_remote_sources(
    remaining_body: str,
    *,
    flags: Sequence[str] = (),
    escape_char: str = "\\",
) -> list[str]:
    found = [flag for flag in flags if is_remote_only_add_flag(flag)]
    json_args = parse_dockerfile_json_array(remaining_body)
    operands = json_args if json_args is not None else remaining_body.split()
    if not operands:
        return found
    candidates = (
        operands[:-1] if len(operands) >= min_add_operands_with_dest else operands
    )
    found.extend(collect_remote_add_sources(candidates, escape_char=escape_char))
    return found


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


def merge_unique_flags(primary: Sequence[str], secondary: Sequence[str]) -> list[str]:
    merged = list(primary)
    seen = set(merged)
    for tok in secondary:
        if tok not in seen:
            merged.append(tok)
            seen.add(tok)
    return merged


def split_instruction_flags_dual(
    rest: str, *, escape_char: str
) -> tuple[str, str, list[str], str | None]:
    remaining_body, flags, malformed = split_instruction_flags_and_body(
        rest, escape_char=escape_char
    )
    strict_body, strict_flags = split_instruction_flags_strict(rest)
    return (
        remaining_body,
        strict_body,
        merge_unique_flags(flags, strict_flags),
        malformed,
    )


def has_stage_alias(args: Sequence[str]) -> bool:
    return len(args) >= dockerfile_as_min_tokens and args[1].upper() == "AS"


def collect_from_args(tokens: Sequence[str]) -> list[str]:
    return [tok for tok in tokens if not tok.startswith("--")]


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
                remaining_body, strict_body, flags, malformed = (
                    split_instruction_flags_dual(rest, escape_char=parsed.escape_char)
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
                    for body in (remaining_body, strict_body):
                        for src in extract_add_remote_sources(
                            body,
                            flags=flags,
                            escape_char=parsed.escape_char,
                        ):
                            if src not in unpinned:
                                unpinned.append(src)
            case "RUN":
                _, _, flags, malformed = split_instruction_flags_dual(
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


def is_bind_context_mount_flag(tok: str) -> bool:
    if not tok.lower().startswith(run_mount_flag_prefix):
        return False
    spec = tok[len(run_mount_flag_prefix) :].strip()
    try:
        rows = list(csv.reader([spec], strict=True))
    except csv.Error:
        return True
    if not is_single_csv_row(rows):
        return True
    mount_type = "bind"
    has_from = False
    for item in rows[0]:
        key, sep, value = item.partition("=")
        if not sep:
            continue
        norm_key = key.strip().lower()
        norm_val = unquote_flag_value(value.strip())
        if norm_key == "type":
            mount_type = norm_val.lower()
        elif norm_key == "from" and norm_val:
            has_from = True
    return mount_type == "bind" and not has_from


def has_context_copy_operand(body: str) -> bool:
    json_args = parse_dockerfile_json_array(body)
    operands = json_args if json_args is not None else body.split()
    if not operands:
        return True
    sources = operands[:-1] if len(operands) >= min_add_operands_with_dest else operands
    return any(not src.startswith("<<") for src in sources)


def reads_build_context(
    *,
    has_from: bool,
    remaining_body: str,
    strict_body: str,
) -> bool:
    return not has_from and (
        has_context_copy_operand(remaining_body)
        or has_context_copy_operand(strict_body)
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


def ensure_no_remote_add_sources(sources: Sequence[str], *, label: str) -> None:
    if not sources:
        return
    safe_label = sanitize_terminal_text(label)
    refs = ", ".join(repr(sanitize_terminal_text(src)) for src in sources)
    raise ValueError(
        f"{safe_label} uses forbidden remote ADD source(s): {refs}; fetch assets explicitly inside a pinned build instead"
    )


def ensure_no_disallowed_directives(text: str, *, label: str) -> None:
    directives = parse_dockerfile(text).unpinned_directives
    if not directives:
        return
    safe_label = sanitize_terminal_text(label)
    refs = ", ".join(repr(sanitize_terminal_text(item)) for item in directives)
    raise ValueError(
        f"{safe_label} uses forbidden Dockerfile syntax directive or embedded CR: {refs}"
    )


def dockerfile_unpinned_refs(path: Path) -> tuple[str, ...]:
    """Return unpinned external image refs from a regular Dockerfile."""
    return dockerfile_unpinned_refs_text(read_regular_text(path, context="Dockerfile"))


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
            remaining_body, strict_body, flags, malformed = (
                split_instruction_flags_dual(rest, escape_char=parsed.escape_char)
            )
            if malformed is not None:
                found.append(malformed)
            for body in (remaining_body, strict_body):
                for src in extract_add_remote_sources(
                    body,
                    flags=flags,
                    escape_char=parsed.escape_char,
                ):
                    if src not in found:
                        found.append(src)
    return tuple(found)


def dockerfile_raw_context_access_text(text: str) -> tuple[str, ...]:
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
        match opcode:
            case "COPY" | "ADD":
                remaining_body, strict_body, flags, malformed = (
                    split_instruction_flags_dual(rest, escape_char=parsed.escape_char)
                )
                if malformed is not None:
                    found.append(f"{opcode} malformed flag {malformed!r}")
                has_from = any(
                    tok.lower().startswith(copy_from_flag_prefix) for tok in flags
                )
                if reads_build_context(
                    has_from=has_from,
                    remaining_body=remaining_body,
                    strict_body=strict_body,
                ):
                    found.append(f"{opcode} without --from=")
            case "RUN":
                _, _, flags, malformed = split_instruction_flags_dual(
                    rest, escape_char=parsed.escape_char
                )
                if malformed is not None:
                    found.append(f"RUN malformed flag {malformed!r}")
                for tok in flags:
                    if is_bind_context_mount_flag(tok):
                        found.append(tok)
            case _:
                pass
    return tuple(found)
