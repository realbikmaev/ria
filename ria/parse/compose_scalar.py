import json
import re
from typing import cast

yaml_ambiguous_num_re = re.compile(
    r"^(?:[+-]?0[0-9_]+|[+-]?0[xXoObB][0-9A-Fa-f_]+|\+[0-9][0-9_]*(?:\.[0-9_]*)?|[+-]?[0-9]+_[0-9_]*(?:\.[0-9_]*)?|[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+|[+-]?\.[0-9]+|[+-]?\.(?:inf|nan))$",
    re.IGNORECASE,
)

yaml_space_chars = frozenset({" ", "\t"})

yaml_strict_int_re = re.compile(r"^-?(?:0|[1-9][0-9]*)$")

max_yaml_flow_depth = 16

yaml_strict_float_re = re.compile(r"^-?(?:0|[1-9][0-9]*)\.[0-9]+$")

yaml_null_literals = frozenset({"null", "~"})

yaml_doc_markers = frozenset({"---", "..."})

yaml_forbidden_leading_chars = frozenset("&*!%@`|>")

yaml_flow_chars = frozenset({"{", "}", "[", "]"})

yaml_quote_start_prev_chars = frozenset({"", ":", ",", "{", "["})

yaml_quote_chars = frozenset({'"', "'"})

min_quoted_scalar_len = 2


def is_yaml_null_literal(lowered: str) -> bool:
    return lowered in yaml_null_literals


def starts_forbidden_yaml(cleaned: str) -> bool:
    return cleaned[0] in yaml_forbidden_leading_chars


def has_yaml_flow_chars(cleaned: str) -> bool:
    return any(ch in yaml_flow_chars for ch in cleaned)


def has_unterminated_flow(
    in_single: bool,
    in_double: bool,
    escaped: bool,
    brace_depth: int,
    bracket_depth: int,
) -> bool:
    return in_single or in_double or escaped or brace_depth != 0 or bracket_depth != 0


def is_top_level_flow_comma(
    ch: str,
    brace_depth: int,
    bracket_depth: int,
) -> bool:
    return ch == "," and brace_depth == 0 and bracket_depth == 0


def is_single_quote_pair_at(
    ch: str,
    text: str,
    idx: int,
    length: int,
) -> bool:
    return ch == "'" and idx + 1 < length and text[idx + 1] == "'"


def split_yaml_flow_items(inner: str, *, filename: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    brace_depth = 0
    bracket_depth = 0
    idx = 0
    length = len(inner)
    while idx < length:
        ch = inner[idx]
        if escaped:
            buf.append(ch)
            escaped = False
            idx += 1
            continue
        if in_double:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            idx += 1
            continue
        if in_single:
            if is_single_quote_pair_at(
                ch,
                inner,
                idx,
                length,
            ):
                buf.append("''")
                idx += 2
                continue
            buf.append(ch)
            if ch == "'":
                in_single = False
            idx += 1
            continue
        if ch == '"':
            if not is_yaml_quote_start(inner, idx):
                raise ValueError(
                    f"{filename} has unexpected double quote inside YAML flow scalar"
                )
            in_double = True
            buf.append(ch)
        elif ch == "'":
            if not is_yaml_quote_start(inner, idx):
                raise ValueError(
                    f"{filename} has unexpected single quote inside YAML flow scalar"
                )
            in_single = True
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth -= 1
            if brace_depth < 0:
                raise ValueError(f"{filename} has unmatched '}}' in YAML flow syntax")
            buf.append(ch)
        elif ch == "[":
            bracket_depth += 1
            buf.append(ch)
        elif ch == "]":
            bracket_depth -= 1
            if bracket_depth < 0:
                raise ValueError(f"{filename} has unmatched ']' in YAML flow syntax")
            buf.append(ch)
        elif is_top_level_flow_comma(
            ch,
            brace_depth,
            bracket_depth,
        ):
            part = "".join(buf)
            if not strip_yaml_ascii(part):
                raise ValueError(f"{filename} has empty item in YAML flow collection")
            items.append(part)
            buf = []
        else:
            buf.append(ch)
        idx += 1
    if has_unterminated_flow(
        in_single,
        in_double,
        escaped,
        brace_depth,
        bracket_depth,
    ):
        raise ValueError(f"{filename} has unterminated YAML flow syntax")
    if buf:
        part = "".join(buf)
        if not strip_yaml_ascii(part):
            raise ValueError(f"{filename} has trailing comma in YAML flow collection")
        items.append(part)
    return items


def parse_yaml_flow_sequence(
    cleaned: str,
    *,
    filename: str,
    flow_depth: int,
) -> list[object]:
    if not cleaned.endswith("]"):
        raise ValueError(f"{filename} uses unsupported multiline YAML flow list")
    inner = strip_yaml_ascii(cleaned[1:-1])
    if not inner:
        return []
    return [
        parse_yaml_scalar(
            part,
            filename=filename,
            allow_flow=True,
            flow_depth=flow_depth + 1,
        )
        for part in split_yaml_flow_items(inner, filename=filename)
    ]


def is_single_quote_at(text: str, idx: int) -> bool:
    return text[idx] == "'"


def is_invalid_single_quoted_scalar(raw: str) -> bool:
    return len(raw) < min_quoted_scalar_len or not raw.endswith("'")


def parse_yaml_single_quoted(raw: str, *, filename: str) -> str:
    if is_invalid_single_quoted_scalar(raw):
        raise ValueError(f"{filename} has invalid single-quoted YAML string: {raw!r}")
    inner = raw[1:-1]
    inner_len = len(inner)
    out: list[str] = []
    idx = 0
    while idx < inner_len:
        if is_single_quote_at(inner, idx):
            if is_doubled_single_quote(
                inner,
                idx,
                inner_len,
            ):
                out.append("'")
                idx += 2
                continue
            raise ValueError(
                f"{filename} has unescaped quote in single-quoted YAML string: {raw!r}"
            )
        out.append(inner[idx])
        idx += 1
    return "".join(out)


def is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def is_yaml_mapping_colon_at(
    text: str,
    idx: int,
    length: int,
    ch: str,
    brace_depth: int,
    bracket_depth: int,
    *,
    flow: bool,
    last_nonspace: str,
) -> bool:
    return (
        ch == ":"
        and brace_depth == 0
        and bracket_depth == 0
        and (
            idx + 1 == length
            or text[idx + 1] in yaml_space_chars
            or (flow and last_nonspace in yaml_quote_chars)
        )
    )


def strip_yaml_ascii(text: str) -> str:
    return text.strip(" \t")


def parse_yaml_scalar(
    raw: str,
    *,
    filename: str,
    allow_flow: bool = True,
    flow_depth: int = 0,
) -> object:
    if flow_depth > max_yaml_flow_depth:
        raise ValueError(
            f"{filename} exceeds YAML flow nesting cap ({max_yaml_flow_depth})"
        )
    cleaned = strip_yaml_ascii(raw)
    if not cleaned:
        return None
    if cleaned.startswith('"'):
        try:
            decoded = cast(object, json.loads(cleaned))
        except json.JSONDecodeError as err:
            raise ValueError(
                f"{filename} uses unsupported YAML double-quoted string syntax: {cleaned!r}"
            ) from err
        if not isinstance(decoded, str):
            raise ValueError(f"{filename} invalid quoted YAML scalar: {cleaned!r}")
        return decoded
    if cleaned.startswith("'"):
        return parse_yaml_single_quoted(cleaned, filename=filename)
    if cleaned.startswith("{"):
        if not allow_flow:
            raise ValueError(
                f"{filename} uses unsupported YAML flow mapping in key: {cleaned!r}"
            )
        return parse_yaml_flow_mapping(
            cleaned,
            filename=filename,
            flow_depth=flow_depth,
        )
    if cleaned.startswith("["):
        if not allow_flow:
            raise ValueError(
                f"{filename} uses unsupported YAML flow list in key: {cleaned!r}"
            )
        return parse_yaml_flow_sequence(
            cleaned,
            filename=filename,
            flow_depth=flow_depth,
        )
    if has_yaml_flow_chars(cleaned):
        raise ValueError(f"{filename} uses unsupported YAML flow syntax: {cleaned!r}")
    if starts_forbidden_yaml(cleaned):
        raise ValueError(
            f"{filename} uses unsupported YAML anchor/alias/tag/block syntax: {cleaned!r}"
        )
    if is_yaml_doc_marker(cleaned):
        raise ValueError(f"{filename} uses unsupported multi-document YAML marker")
    lowered = cleaned.lower()
    if is_yaml_null_literal(lowered):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if yaml_strict_int_re.fullmatch(cleaned):
        return int(cleaned)
    if yaml_strict_float_re.fullmatch(cleaned):
        return float(cleaned)
    if yaml_ambiguous_num_re.fullmatch(cleaned):
        raise ValueError(
            f"{filename} uses ambiguous unquoted YAML numeric scalar {cleaned!r}; quote it as a string"
        )
    return cleaned


def parse_yaml_key(raw_key: str, *, filename: str) -> str:
    parsed = parse_yaml_scalar(
        raw_key,
        filename=filename,
        allow_flow=False,
    )
    if not is_nonempty_str(parsed):
        raise ValueError(f"{filename} has invalid YAML mapping key: {raw_key!r}")
    key_str = cast(str, parsed)
    if key_str == "<<":
        raise ValueError(f"{filename} uses unsupported YAML merge key '<<'")
    return key_str


def parse_yaml_flow_mapping(
    cleaned: str,
    *,
    filename: str,
    flow_depth: int,
) -> dict[str, object]:
    if not cleaned.endswith("}"):
        raise ValueError(f"{filename} uses unsupported multiline YAML flow mapping")
    inner = strip_yaml_ascii(cleaned[1:-1])
    if not inner:
        return {}
    mapping: dict[str, object] = {}
    for raw_item in split_yaml_flow_items(inner, filename=filename):
        item = strip_yaml_ascii(raw_item)
        colon = find_yaml_mapping_colon(item, flow=True)
        if colon is None:
            raise ValueError(
                f"{filename} uses unsupported YAML flow mapping entry: {item!r}"
            )
        key = parse_yaml_key(item[:colon], filename=filename)
        if key in mapping:
            raise ValueError(f"{filename} has duplicate YAML key: {key!r}")
        val_raw = strip_yaml_ascii(item[colon + 1 :])
        mapping[key] = (
            parse_yaml_scalar(
                val_raw,
                filename=filename,
                allow_flow=True,
                flow_depth=flow_depth + 1,
            )
            if val_raw
            else None
        )
    return mapping


def is_yaml_quote_start(text: str, idx: int) -> bool:
    pos = idx - 1
    while pos >= 0 and text[pos] in yaml_space_chars:
        pos -= 1
    if pos < 0:
        return True
    prev = text[pos]
    if prev in yaml_quote_start_prev_chars:
        return True
    if prev == "-":
        before_dash = pos - 1
        while before_dash >= 0 and text[before_dash] in yaml_space_chars:
            before_dash -= 1
        return before_dash < 0
    return False


def is_yaml_doc_marker(text: str) -> bool:
    return text in yaml_doc_markers


def is_doubled_single_quote(
    text: str,
    idx: int,
    length: int,
) -> bool:
    return idx + 1 < length and text[idx + 1] == "'"


def find_yaml_mapping_colon(text: str, *, flow: bool = False) -> int | None:
    in_single = False
    in_double = False
    escaped = False
    brace_depth = 0
    bracket_depth = 0
    last_nonspace = ""
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
                last_nonspace = ch
            idx += 1
            continue
        if in_single:
            if is_single_quote_pair_at(
                ch,
                text,
                idx,
                n,
            ):
                idx += 2
                continue
            if ch == "'":
                in_single = False
                last_nonspace = ch
            idx += 1
            continue
        if ch == '"':
            if not is_yaml_quote_start(text, idx):
                raise ValueError("unexpected double quote inside plain YAML scalar")
            in_double = True
        elif ch == "'":
            if not is_yaml_quote_start(text, idx):
                raise ValueError("unexpected single quote inside plain YAML scalar")
            in_single = True
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
        elif is_yaml_mapping_colon_at(
            text,
            idx,
            n,
            ch,
            brace_depth,
            bracket_depth,
            flow=flow,
            last_nonspace=last_nonspace,
        ):
            return idx
        elif ch not in yaml_space_chars:
            last_nonspace = ch
        idx += 1
    return None
