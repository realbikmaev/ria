from typing import Literal

from ria.parse.dockerfile_flags import (
    buildkit_ws_set,
    dockerfile_opcode_re,
    parse_dockerfile_json_array,
    split_instruction_flags_and_body,
    split_instruction_flags_strict,
)

unterminated_heredoc_sentinel = "<unterminated heredoc>"
heredoc_run_pre_chars = frozenset(" \t\x0b\x0c\r;&|(!{}")
heredoc_instructions = frozenset({"RUN", "COPY", "ADD"})
heredoc_stop_chars = frozenset(" \t\x0b\x0c\r\n'\"&|;<>()")
copy_or_add_opcodes = frozenset({"COPY", "ADD"})


def is_invalid_heredoc_delim(delim: str) -> bool:
    return not delim or any(ch.isspace() for ch in delim)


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
    return prev not in {"<", ">"}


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


def is_shell_comment_start(
    line: str,
    idx: int,
    body_start: int,
) -> bool:
    return line[idx] == "#" and (
        idx == body_start or line[idx - 1] in heredoc_run_pre_chars
    )


def is_run_shell_comment(
    opcode: str,
    line: str,
    idx: int,
    body_start: int,
) -> bool:
    return opcode == "RUN" and is_shell_comment_start(
        line,
        idx,
        body_start,
    )


def is_closing_param_brace(ch: str, brace_depth: int) -> bool:
    return ch == "}" and brace_depth > 0


def is_dockerfile_json_array(body: str) -> bool:
    return parse_dockerfile_json_array(body) is not None


def has_json_array_body(remaining_body: str, strict_body: str) -> bool:
    return is_dockerfile_json_array(remaining_body) or is_dockerfile_json_array(
        strict_body
    )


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


def extract_heredoc_delimiters(
    line: str, *, escape_char: str = "\\"
) -> list[tuple[str, bool]]:
    header = heredoc_scan_start(line)
    if header is None:
        return []
    opcode, start_offset = header
    rest = line[start_offset:]
    remaining_body, _, malformed = split_instruction_flags_and_body(
        rest, escape_char=escape_char
    )
    strict_body, _ = split_instruction_flags_strict(rest)
    scan_body = strict_body if malformed is not None else remaining_body
    if has_json_array_body(remaining_body, strict_body):
        return []
    body_start = len(line) - len(scan_body)
    word_esc = escape_char if opcode in {"COPY", "ADD"} else "\\"
    found: list[tuple[str, bool]] = []
    idx = body_start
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
            if is_run_shell_comment(
                opcode,
                line,
                idx,
                body_start,
            ):
                break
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
                body_start,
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
            body_start,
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
