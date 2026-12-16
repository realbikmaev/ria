import json
import re
from typing import cast

buildkit_ws = " \t\x0b\x0c\r"
buildkit_ws_set = frozenset(buildkit_ws)
dockerfile_opcode_re = re.compile(
    r"^[ \t\x0b\x0c\r]*([^ \t\x0b\x0c\r]+)(?:[ \t\x0b\x0c\r]+|$)"
)
flag_quote_chars = frozenset({'"', "'"})


def is_flag_end(
    rest: str,
    idx: int,
    length: int,
) -> bool:
    return idx >= length or not rest.startswith("--", idx)


def is_end_of_flags_marker(word: str, *, saw_quote_or_escape: bool) -> bool:
    return word == "--" and not saw_quote_or_escape


def is_unterminated_flag_token(in_quote: str | None, *, escaped: bool) -> bool:
    return in_quote is not None or escaped


def is_flag_quote_char(ch: str) -> bool:
    return ch in flag_quote_chars


def is_string_list(parsed: object) -> bool:
    return isinstance(parsed, list) and all(
        isinstance(item, str) for item in cast(list[object], parsed)
    )


def is_bracketed_json_text(cleaned: str) -> bool:
    return cleaned.startswith("[") and cleaned.endswith("]")


def split_instruction_flags_strict(rest: str) -> tuple[str, list[str]]:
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
        start = idx
        while idx < n and not rest[idx].isspace():
            idx += 1
        word = rest[start:idx]
        if word == "--":
            break
        tokens.append(word)
    return rest[idx:], tokens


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


def is_ascii_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def split_instruction_flags(rest: str, *, escape_char: str = "\\") -> list[str]:
    _, tokens, malformed = split_instruction_flags_and_body(
        rest, escape_char=escape_char
    )
    if malformed is not None:
        tokens.append(malformed)
    return tokens
