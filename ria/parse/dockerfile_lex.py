import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import (
    Literal,
    cast,
)

from ria.core.json_toml import check_json_nesting_depth
from ria.parse.dockerfile_flags import buildkit_ws
from ria.parse.dockerfile_heredoc import (
    extract_heredoc_delimiters,
    find_heredoc_closing_line,
)
from ria.parse.dockerfile_ref import is_digest_pinned_ref

valid_escape_chars = frozenset({"\\", "`"})


empty_syntax_directive_sentinel = "<empty syntax directive>"


valid_dockerfile_directives = frozenset({"syntax", "escape", "check"})


parser_directive_key_re = re.compile(r"^([A-Za-z][A-Za-z0-9]*)\s*=\s*(.*)$")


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


def strip_trailing_escape(line: str, escape_char: str) -> tuple[str, bool]:
    trimmed_end = line.rstrip(" \t\r")
    if trimmed_end.endswith(escape_char):
        return trimmed_end[:-1], True
    return line, False


def is_blank_or_comment_line(stripped: str) -> bool:
    return not stripped or stripped.startswith("#")


def has_embedded_cr(raw_lines: Sequence[str]) -> bool:
    return any("\r" in line for line in raw_lines)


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
        check_json_nesting_depth(joined)
    except ValueError:
        unpinned_directives.append(empty_syntax_directive_sentinel)
        return
    try:
        parsed = cast(object, json.loads(joined, object_pairs_hook=capture_pairs))
    except json.JSONDecodeError:
        return
    except RecursionError:
        unpinned_directives.append(empty_syntax_directive_sentinel)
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
    idx = 0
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
    return escape_char, unpinned_directives, max(idx, directive_start)


def split_dockerfile_lines_strict(text: str) -> list[str]:
    clean = text.removeprefix("\ufeff")
    if not clean:
        return []
    clean = clean.removesuffix("\n")
    return [line.removesuffix("\r") for line in clean.split("\n")]


def parse_dockerfile(text: str) -> parsed_dockerfile:
    """Parse Dockerfile text in O(N) time matching BuildKit line, escape, directive, and heredoc rules."""
    raw_lines = split_dockerfile_lines_strict(text)
    escape_char, unpinned_directives, start_idx = parse_dockerfile_directives(raw_lines)
    if has_embedded_cr(raw_lines):
        unpinned_directives.append("<embedded carriage return>")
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
