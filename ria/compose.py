import json
import math
import os
import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import PurePosixPath
from typing import cast

from ria.container import ensure_refs_pinned, is_digest_pinned_ref
from ria.fs import open_dir_checked, read_regular_text
from ria.harbor import (
    has_control_chars,
    has_only_paired_dollars,
    validate_sidecar_name,
    validate_stage_env_key,
)

canonical_compose_filename = "docker-compose.yaml"
compose_filenames = (
    canonical_compose_filename,
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
    "docker-compose.override.yaml",
    "docker-compose.override.yml",
    "compose.override.yaml",
    "compose.override.yml",
)
yaml_forbidden_leading_chars = frozenset("&*!%@`|>")
yaml_space_chars = frozenset({" ", "\t"})
yaml_quote_start_prev_chars = frozenset({"", ":", ",", "{", "["})
max_yaml_flow_depth = 16
max_yaml_block_depth = 32
max_json_compose_depth = 32
min_compose_cpus = 0.001
max_compose_cpus = 1024.0
max_compose_memory_bytes = 1 << 62
max_compose_gpu_count = 1024
surrogate_low = 0xD800
surrogate_high = 0xDFFF
compose_allowed_service_keys = frozenset(
    {"image", "build", "environment", "command", "deploy"}
)
compose_allowed_build_keys = frozenset({"context", "dockerfile"})
compose_allowed_deploy_resources_keys = frozenset({"limits", "reservations"})
compose_allowed_limits_keys = frozenset({"cpus", "memory"})
compose_allowed_gpu_device_keys = frozenset({"driver", "count", "capabilities"})
compose_env_ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
compose_whole_env_var_re = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
compose_memory_re = re.compile(r"^([1-9][0-9]*)([bBkKmMgG]?)$")
compose_cpus_str_re = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
compose_memory_unit_scale: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "m": 1024**2,
    "g": 1024**3,
}
yaml_strict_int_re = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
yaml_strict_float_re = re.compile(r"^-?(?:0|[1-9][0-9]*)\.[0-9]+$")
yaml_ambiguous_num_re = re.compile(
    r"^(?:[+-]?0[0-9_]+|[+-]?0[xXoObB][0-9A-Fa-f_]+|\+[0-9][0-9_]*(?:\.[0-9_]*)?|[+-]?[0-9]+_[0-9_]*(?:\.[0-9_]*)?|[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+|[+-]?\.[0-9]+|[+-]?\.(?:inf|nan))$",
    re.IGNORECASE,
)
compose_path_segment_re = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
min_quoted_scalar_len = 2
min_multi_segment_parts = 2
yaml_flow_chars = frozenset({"{", "}", "[", "]"})
yaml_doc_markers = frozenset({"---", "..."})
yaml_null_literals = frozenset({"null", "~"})
yaml_forbidden_line_chars = frozenset({"\u0085", "\u2028", "\u2029", "\x0b", "\x0c"})
yaml_quote_chars = frozenset({'"', "'"})


def has_trailing_yaml_lines(next_idx: int, lines: list[tuple[int, str]]) -> bool:
    return next_idx != len(lines)


def is_yaml_seq_line(content: str) -> bool:
    return content == "-" or content.startswith(("- ", "-\t"))


def is_same_indent_mapping_next(
    lines: list[tuple[int, str]],
    idx: int,
    target_indent: int,
) -> bool:
    return (
        idx < len(lines)
        and lines[idx][0] == target_indent
        and not is_yaml_seq_line(lines[idx][1])
    )


def is_same_indent_seq_next(
    lines: list[tuple[int, str]],
    idx: int,
    target_indent: int,
) -> bool:
    return (
        idx < len(lines)
        and lines[idx][0] == target_indent
        and is_yaml_seq_line(lines[idx][1])
    )


def is_yaml_null_literal(lowered: str) -> bool:
    return lowered in yaml_null_literals


def is_yaml_doc_marker(text: str) -> bool:
    return text in yaml_doc_markers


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


def strip_yaml_ascii(text: str) -> str:
    return text.strip(" \t")


def is_top_level_flow_comma(
    ch: str,
    brace_depth: int,
    bracket_depth: int,
) -> bool:
    return ch == "," and brace_depth == 0 and bracket_depth == 0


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


def is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value)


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


def is_doubled_single_quote(
    text: str,
    idx: int,
    length: int,
) -> bool:
    return idx + 1 < length and text[idx + 1] == "'"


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


def has_more_indented_next(
    lines: list[tuple[int, str]],
    idx: int,
    parent_indent: int,
) -> bool:
    return idx < len(lines) and lines[idx][0] > parent_indent


def parse_yaml_sequence(
    lines: list[tuple[int, str]],
    idx: int,
    seq_indent: int,
    *,
    filename: str,
    depth: int = 0,
) -> tuple[list[object], int]:
    if depth > max_yaml_block_depth:
        raise ValueError(
            f"{filename} exceeds YAML block nesting cap ({max_yaml_block_depth})"
        )
    items: list[object] = []
    n = len(lines)
    while idx < n:
        indent, content = lines[idx]
        if indent < seq_indent:
            break
        if indent > seq_indent:
            raise ValueError(f"{filename} has unexpected YAML sequence indentation")
        if not is_yaml_seq_line(content):
            break
        rest = content[1:]
        if not strip_yaml_ascii(rest):
            idx += 1
            if has_more_indented_next(
                lines,
                idx,
                seq_indent,
            ):
                child, idx = parse_yaml_block(
                    lines,
                    idx,
                    lines[idx][0],
                    filename=filename,
                    depth=depth + 1,
                )
                items.append(child)
            else:
                items.append(None)
            continue
        pad_after_dash = len(rest) - len(rest.lstrip(" \t"))
        item_text = rest[pad_after_dash:]
        if is_yaml_seq_line(item_text):
            raise ValueError(
                f"{filename} uses unsupported compact nested YAML sequence: {content!r}"
            )
        item_indent = seq_indent + 1 + pad_after_dash
        colon = find_yaml_mapping_colon(item_text)
        if colon is not None:
            key = parse_yaml_key(item_text[:colon], filename=filename)
            val_raw = strip_yaml_ascii(item_text[colon + 1 :])
            idx += 1
            entry_map: dict[str, object] = {}
            if val_raw:
                entry_map[key] = parse_yaml_scalar(val_raw, filename=filename)
            elif has_more_indented_next(
                lines,
                idx,
                item_indent,
            ):
                entry_map[key], idx = parse_yaml_block(
                    lines,
                    idx,
                    lines[idx][0],
                    filename=filename,
                    depth=depth + 1,
                )
            elif is_same_indent_seq_next(
                lines,
                idx,
                item_indent,
            ):
                entry_map[key], idx = parse_yaml_sequence(
                    lines,
                    idx,
                    item_indent,
                    filename=filename,
                    depth=depth + 1,
                )
            else:
                entry_map[key] = None
            if is_same_indent_mapping_next(
                lines,
                idx,
                item_indent,
            ):
                more, idx = parse_yaml_mapping(
                    lines,
                    idx,
                    item_indent,
                    filename=filename,
                    depth=depth + 1,
                )
                for mk, mv in more.items():
                    if mk in entry_map:
                        raise ValueError(f"{filename} has duplicate YAML key: {mk!r}")
                    entry_map[mk] = mv
            items.append(entry_map)
            continue
        items.append(parse_yaml_scalar(item_text, filename=filename))
        idx += 1
    return items, idx


def parse_yaml_mapping(
    lines: list[tuple[int, str]],
    idx: int,
    map_indent: int,
    *,
    filename: str,
    depth: int = 0,
) -> tuple[dict[str, object], int]:
    if depth > max_yaml_block_depth:
        raise ValueError(
            f"{filename} exceeds YAML block nesting cap ({max_yaml_block_depth})"
        )
    mapping: dict[str, object] = {}
    n = len(lines)
    while idx < n:
        indent, content = lines[idx]
        if indent < map_indent:
            break
        if indent > map_indent:
            raise ValueError(f"{filename} has unexpected YAML mapping indentation")
        if is_yaml_seq_line(content):
            break
        colon = find_yaml_mapping_colon(content)
        if colon is None:
            raise ValueError(
                f"{filename} uses unsupported YAML syntax (expected key: value): {content!r}"
            )
        key = parse_yaml_key(content[:colon], filename=filename)
        if key in mapping:
            raise ValueError(f"{filename} has duplicate YAML key: {key!r}")
        val_raw = strip_yaml_ascii(content[colon + 1 :])
        idx += 1
        if val_raw:
            mapping[key] = parse_yaml_scalar(val_raw, filename=filename)
        elif has_more_indented_next(
            lines,
            idx,
            map_indent,
        ):
            mapping[key], idx = parse_yaml_block(
                lines,
                idx,
                lines[idx][0],
                filename=filename,
                depth=depth + 1,
            )
        elif is_same_indent_seq_next(
            lines,
            idx,
            map_indent,
        ):
            mapping[key], idx = parse_yaml_sequence(
                lines,
                idx,
                map_indent,
                filename=filename,
                depth=depth + 1,
            )
        else:
            mapping[key] = None
    return mapping, idx


def parse_yaml_block(
    lines: list[tuple[int, str]],
    idx: int,
    block_indent: int,
    *,
    filename: str,
    depth: int = 0,
) -> tuple[object, int]:
    if depth > max_yaml_block_depth:
        raise ValueError(
            f"{filename} exceeds YAML block nesting cap ({max_yaml_block_depth})"
        )
    _, content = lines[idx]
    if content.startswith("{"):
        return (
            parse_yaml_flow_mapping(
                content,
                filename=filename,
                flow_depth=0,
            ),
            idx + 1,
        )
    if is_yaml_seq_line(content):
        return parse_yaml_sequence(
            lines,
            idx,
            block_indent,
            filename=filename,
            depth=depth + 1,
        )
    return parse_yaml_mapping(
        lines,
        idx,
        block_indent,
        filename=filename,
        depth=depth + 1,
    )


def is_explicit_yaml_key(content: str) -> bool:
    return content == "?" or content.startswith("? ")


def is_leading_doc_marker(
    content: str,
    lead_len: int,
    *,
    seen_content: bool,
) -> bool:
    return not seen_content and lead_len == 0 and content == "---"


def has_yaml_tab_indent(stripped_no_comment: str, lead_len: int) -> bool:
    return "\t" in stripped_no_comment[:lead_len] or stripped_no_comment[
        lead_len:
    ].startswith("\t")


def is_non_ascii_yaml_space(ch: str, *, in_double: bool) -> bool:
    return not in_double and ch.isspace() and ch not in yaml_space_chars


def is_yaml_comment_start(
    line: str,
    idx: int,
    ch: str,
    *,
    in_double: bool,
) -> bool:
    return (
        ch == "#" and not in_double and (idx == 0 or line[idx - 1] in yaml_space_chars)
    )


def is_unescaped_single_quote(ch: str, *, in_double: bool) -> bool:
    return ch == "'" and not in_double


def is_unexpected_double_quote(
    line: str,
    idx: int,
    *,
    in_double: bool,
) -> bool:
    return not in_double and not is_yaml_quote_start(line, idx)


def is_unescaped_double_quote(ch: str, *, in_single: bool) -> bool:
    return ch == '"' and not in_single


def strip_yaml_inline_comment(line: str, *, filename: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    idx = 0
    length = len(line)
    while idx < length:
        ch = line[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if in_double and ch == "\\":
            escaped = True
            idx += 1
            continue
        if in_single:
            if ch == "'":
                if is_doubled_single_quote(
                    line,
                    idx,
                    length,
                ):
                    idx += 2
                    continue
                in_single = False
            idx += 1
            continue
        if is_unescaped_double_quote(ch, in_single=in_single):
            if is_unexpected_double_quote(
                line,
                idx,
                in_double=in_double,
            ):
                raise ValueError(
                    f"{filename} has unexpected double quote inside plain YAML scalar"
                )
            in_double = not in_double
            idx += 1
            continue
        if is_unescaped_single_quote(ch, in_double=in_double):
            if not is_yaml_quote_start(line, idx):
                raise ValueError(
                    f"{filename} has unexpected single quote inside plain YAML scalar"
                )
            in_single = True
            idx += 1
            continue
        if is_yaml_comment_start(
            line,
            idx,
            ch,
            in_double=in_double,
        ):
            return line[:idx]
        if is_non_ascii_yaml_space(ch, in_double=in_double):
            raise ValueError(
                f"{filename} contains unsupported non-ASCII whitespace outside quotes: {ch!r}"
            )
        idx += 1
    if in_single or in_double or escaped:
        raise ValueError(f"{filename} contains unterminated quoted string")
    return line


def has_forbidden_yaml_line_chars(raw_line: str) -> bool:
    return any(ch in yaml_forbidden_line_chars for ch in raw_line)


def split_yaml_lines_strict(text: str) -> list[str]:
    clean = text.removeprefix("\ufeff")
    return clean.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def preprocess_yaml_lines(text: str, *, filename: str) -> list[tuple[int, str]]:
    raw_lines = split_yaml_lines_strict(text)
    lines: list[tuple[int, str]] = []
    seen_content = False
    for raw_line in raw_lines:
        if has_forbidden_yaml_line_chars(raw_line):
            raise ValueError(
                f"{filename} contains unsupported non-ASCII line separator or control whitespace"
            )
        stripped_no_comment = strip_yaml_inline_comment(
            raw_line, filename=filename
        ).rstrip(" \t")
        if not strip_yaml_ascii(stripped_no_comment):
            continue
        lead_len = len(stripped_no_comment) - len(stripped_no_comment.lstrip(" "))
        if has_yaml_tab_indent(stripped_no_comment, lead_len):
            raise ValueError(f"{filename} uses tabs in YAML indentation")
        content = stripped_no_comment[lead_len:]
        if is_leading_doc_marker(
            content,
            lead_len,
            seen_content=seen_content,
        ):
            seen_content = True
            continue
        seen_content = True
        if is_yaml_doc_marker(content):
            raise ValueError(f"{filename} uses unsupported multi-document YAML marker")
        if is_explicit_yaml_key(content):
            raise ValueError(f"{filename} uses unsupported explicit YAML mapping key")
        lines.append((lead_len, content))
    return lines


def has_surrogate_codepoint(text: str) -> bool:
    return any(surrogate_low <= ord(ch) <= surrogate_high for ch in text)


def reject_compose_surrogates(node: object, *, filename: str) -> None:
    match node:
        case str():
            if has_surrogate_codepoint(node):
                raise ValueError(
                    f"{filename} contains invalid UTF-16 surrogate code point"
                )
        case dict():
            for key, value in cast(dict[object, object], node).items():
                reject_compose_surrogates(key, filename=filename)
                reject_compose_surrogates(value, filename=filename)
        case list():
            for item in cast(list[object], node):
                reject_compose_surrogates(item, filename=filename)
        case _:
            pass


def check_json_depth(
    node: object,
    *,
    filename: str,
    depth: int = 0,
) -> None:
    if depth > max_json_compose_depth:
        raise ValueError(
            f"{filename} exceeds JSON nesting cap ({max_json_compose_depth})"
        )
    match node:
        case dict():
            for value in cast(dict[object, object], node).values():
                check_json_depth(
                    value,
                    filename=filename,
                    depth=depth + 1,
                )
        case list():
            for item in cast(list[object], node):
                check_json_depth(
                    item,
                    filename=filename,
                    depth=depth + 1,
                )
        case _:
            pass


def reject_json_constant(token: str, *, filename: str) -> object:
    raise ValueError(f"{filename} uses unsupported JSON constant: {token!r}")


def reject_duplicate_json_pairs(
    pairs: Sequence[tuple[str, object]], *, filename: str
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"{filename} has duplicate JSON key: {key!r}")
        result[key] = value
    return result


def is_invalid_gpu_caps(caps: object) -> bool:
    return not isinstance(caps, list) or caps != ["gpu"]


def is_invalid_gpu_count(count: object) -> bool:
    return (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        or count > max_compose_gpu_count
    )


def is_nonempty_list(value: object) -> bool:
    return isinstance(value, list) and bool(cast(list[object], value))


def has_exact_keys[K](mapping: Mapping[K, object], expected: frozenset[str]) -> bool:
    return frozenset(mapping.keys()) == expected


def validate_compose_deploy_reservations(
    raw_res: object,
    *,
    service_name: str,
    filename: str,
) -> dict[str, list[dict[str, object]]]:
    match raw_res:
        case Mapping():
            res_map = cast(Mapping[object, object], raw_res)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} deploy.resources.reservations must be a mapping"
            )
    if not has_exact_keys(res_map, frozenset({"devices"})):
        raise ValueError(
            f"{filename} service {service_name!r} deploy.resources.reservations must contain only 'devices'"
        )
    raw_devices = res_map["devices"]
    if not is_nonempty_list(raw_devices):
        raise ValueError(
            f"{filename} service {service_name!r} deploy.resources.reservations.devices must be a non-empty list"
        )
    devices: list[dict[str, object]] = []
    for entry in cast(list[object], raw_devices):
        match entry:
            case Mapping():
                dev_map = cast(Mapping[object, object], entry)
            case _:
                raise ValueError(
                    f"{filename} service {service_name!r} GPU device reservation must be a mapping"
                )
        if not has_exact_keys(dev_map, compose_allowed_gpu_device_keys):
            raise ValueError(
                f"{filename} service {service_name!r} GPU device reservation must contain exact keys {{driver, count, capabilities}}"
            )
        driver = dev_map["driver"]
        count = dev_map["count"]
        caps = dev_map["capabilities"]
        if driver != "nvidia":
            raise ValueError(
                f"{filename} service {service_name!r} GPU device reservation driver must be 'nvidia'"
            )
        if is_invalid_gpu_count(count):
            raise ValueError(
                f"{filename} service {service_name!r} GPU device reservation count must be an int in 1..{max_compose_gpu_count}"
            )
        if is_invalid_gpu_caps(caps):
            raise ValueError(
                f"{filename} service {service_name!r} GPU device reservation capabilities must be ['gpu']"
            )
        devices.append({"driver": "nvidia", "count": count, "capabilities": ["gpu"]})
    return {"devices": devices}


def is_invalid_dollar_key(raw_key: object) -> bool:
    return not isinstance(raw_key, str) or "$" in raw_key


def is_invalid_cpu_string(cleaned: str, raw_val: str) -> bool:
    return (
        not cleaned
        or cleaned != raw_val
        or "$" in cleaned
        or not compose_cpus_str_re.fullmatch(cleaned)
    )


def is_invalid_cpu_number(value: float) -> bool:
    return (
        not math.isfinite(value) or value < min_compose_cpus or value > max_compose_cpus
    )


def is_disallowed_mapping_key(raw_key: object, allowed: frozenset[str]) -> bool:
    return not isinstance(raw_key, str) or raw_key not in allowed


def validate_compose_deploy_limits(
    raw_limits: object,
    *,
    service_name: str,
    filename: str,
) -> dict[str, str]:
    match raw_limits:
        case Mapping():
            limits_map = cast(Mapping[object, object], raw_limits)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} deploy.resources.limits must be a mapping"
            )
    if not limits_map:
        raise ValueError(
            f"{filename} service {service_name!r} deploy.resources.limits cannot be empty"
        )
    normalized: dict[str, str] = {}
    for raw_key, raw_val in limits_map.items():
        if is_disallowed_mapping_key(raw_key, compose_allowed_limits_keys):
            raise ValueError(
                f"{filename} service {service_name!r} deploy.resources.limits uses disallowed key: {raw_key!r}"
            )
        if raw_key == "cpus":
            match raw_val:
                case bool():
                    raise ValueError(
                        f"{filename} service {service_name!r} deploy.resources.limits.cpus must be a positive number"
                    )
                case int() | float():
                    if is_invalid_cpu_number(raw_val):
                        raise ValueError(
                            f"{filename} service {service_name!r} deploy.resources.limits.cpus must be in [{min_compose_cpus}, {max_compose_cpus}]"
                        )
                    normalized["cpus"] = str(raw_val)
                case str():
                    cleaned = raw_val.strip()
                    if is_invalid_cpu_string(cleaned, raw_val):
                        raise ValueError(
                            f"{filename} service {service_name!r} deploy.resources.limits.cpus is invalid: {raw_val!r}"
                        )
                    parsed_cpus = float(cleaned)
                    if is_invalid_cpu_number(parsed_cpus):
                        raise ValueError(
                            f"{filename} service {service_name!r} deploy.resources.limits.cpus must be in [{min_compose_cpus}, {max_compose_cpus}]"
                        )
                    normalized["cpus"] = cleaned
                case _:
                    raise ValueError(
                        f"{filename} service {service_name!r} deploy.resources.limits.cpus must be a positive number"
                    )
        else:
            if is_invalid_dollar_key(raw_val):
                raise ValueError(
                    f"{filename} service {service_name!r} deploy.resources.limits.memory is invalid: {raw_val!r}"
                )
            mem_str = cast(str, raw_val)
            mem_match = compose_memory_re.fullmatch(mem_str)
            if mem_match is None:
                raise ValueError(
                    f"{filename} service {service_name!r} deploy.resources.limits.memory is invalid: {mem_str!r}"
                )
            mem_bytes = (
                int(mem_match.group(1))
                * compose_memory_unit_scale[mem_match.group(2).lower()]
            )
            if mem_bytes > max_compose_memory_bytes:
                raise ValueError(
                    f"{filename} service {service_name!r} deploy.resources.limits.memory exceeds 64-bit cap: {mem_str!r}"
                )
            normalized["memory"] = mem_str
    return normalized


def is_nonempty_mapping(value: object) -> bool:
    return isinstance(value, Mapping) and bool(cast(Mapping[object, object], value))


def validate_compose_service_deploy(
    raw_deploy: object,
    *,
    service_name: str,
    filename: str,
) -> dict[str, object]:
    match raw_deploy:
        case Mapping():
            deploy_map = cast(Mapping[object, object], raw_deploy)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} deploy must be a mapping"
            )
    if not has_exact_keys(deploy_map, frozenset({"resources"})):
        raise ValueError(
            f"{filename} service {service_name!r} deploy must contain only 'resources'"
        )
    raw_resources = deploy_map["resources"]
    if not is_nonempty_mapping(raw_resources):
        raise ValueError(
            f"{filename} service {service_name!r} deploy.resources must be a non-empty mapping"
        )
    resources_map = cast(Mapping[object, object], raw_resources)
    normalized_resources: dict[str, object] = {}
    for raw_key, raw_val in resources_map.items():
        if is_disallowed_mapping_key(raw_key, compose_allowed_deploy_resources_keys):
            raise ValueError(
                f"{filename} service {service_name!r} deploy.resources uses disallowed key: {raw_key!r}"
            )
        if raw_key == "limits":
            normalized_resources["limits"] = validate_compose_deploy_limits(
                raw_val,
                service_name=service_name,
                filename=filename,
            )
        else:
            normalized_resources["reservations"] = validate_compose_deploy_reservations(
                raw_val,
                service_name=service_name,
                filename=filename,
            )
    return {"resources": normalized_resources}


def has_unpaired_dollar(token: str) -> bool:
    return "$" in token and not has_only_paired_dollars(token)


def is_invalid_command_token(token: object) -> bool:
    return not isinstance(token, str) or has_control_chars(token)


def validate_compose_service_command(
    raw_cmd: object,
    *,
    service_name: str,
    filename: str,
) -> list[str]:
    match raw_cmd:
        case list():
            cmd_list = cast(list[object], raw_cmd)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} command must be a list of strings"
            )
    normalized: list[str] = []
    for token in cmd_list:
        if is_invalid_command_token(token):
            raise ValueError(
                f"{filename} service {service_name!r} command items must be control-free strings"
            )
        token_str = cast(str, token)
        if has_unpaired_dollar(token_str):
            raise ValueError(
                f"{filename} service {service_name!r} command cannot interpolate variables: {token_str!r}"
            )
        normalized.append(token_str)
    return normalized


def is_invalid_compose_env_key(raw_key: object) -> bool:
    return not isinstance(raw_key, str) or not compose_env_ident_re.fullmatch(raw_key)


def validate_compose_service_environment(
    raw_env: object,
    *,
    service_name: str,
    filename: str,
    allowed_vars: frozenset[str],
) -> dict[str, str]:
    match raw_env:
        case Mapping():
            env_map = cast(Mapping[object, object], raw_env)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} environment must be a key/value mapping"
            )
    normalized: dict[str, str] = {}
    for raw_key, raw_val in env_map.items():
        if is_invalid_compose_env_key(raw_key):
            raise ValueError(
                f"{filename} service {service_name!r} environment uses invalid key: {raw_key!r}"
            )
        key_str = cast(str, raw_key)
        _ = validate_stage_env_key(
            key_str, label=f"{filename} service {service_name!r} environment"
        )
        match raw_val:
            case bool():
                val_str = "true" if raw_val else "false"
            case int():
                val_str = str(raw_val)
            case float():
                if not math.isfinite(raw_val):
                    raise ValueError(
                        f"{filename} service {service_name!r} environment.{key_str} must be finite"
                    )
                val_str = str(raw_val)
            case str():
                val_str = raw_val
            case _:
                raise ValueError(
                    f"{filename} service {service_name!r} environment.{key_str} must be a non-null scalar"
                )
        if "$" in val_str:
            whole_match = compose_whole_env_var_re.fullmatch(val_str)
            if whole_match is not None:
                var_name = whole_match.group(1)
                if var_name not in allowed_vars:
                    raise ValueError(
                        f"{filename} service {service_name!r} environment.{key_str} interpolates unapproved host env var: {var_name}; declare shared sidecar vars under [env] in ria.toml"
                    )
            elif not has_only_paired_dollars(val_str):
                raise ValueError(
                    f"{filename} service {service_name!r} environment.{key_str} uses disallowed interpolation syntax: {val_str!r}"
                )
        normalized[key_str] = val_str
    return normalized


def mismatches_strict_build(
    ctx: str,
    expected_ctx: str,
    df_rel: str,
) -> bool:
    return ctx != expected_ctx or df_rel != "Dockerfile"


def validate_compose_service_build(
    raw_build: object,
    *,
    service_name: str,
    filename: str,
    dangerously_allow_vanilla_tasks: bool,
) -> tuple[dict[str, str], tuple[str, str]]:
    match raw_build:
        case Mapping():
            build_map = cast(Mapping[object, object], raw_build)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} build must be a mapping with keys {{context, dockerfile}}"
            )
    keys: set[str] = set()
    for raw_key in build_map:
        if is_invalid_dollar_key(raw_key):
            raise ValueError(
                f"{filename} service {service_name!r} build uses invalid key: {raw_key!r}"
            )
        key_str = cast(str, raw_key)
        if key_str not in compose_allowed_build_keys:
            raise ValueError(
                f"{filename} service {service_name!r} build uses disallowed key: {raw_key!r}"
            )
        keys.add(key_str)
    if "context" not in keys:
        raise ValueError(
            f"{filename} service {service_name!r} build must specify 'context'"
        )
    match build_map["context"]:
        case str() as raw_ctx:
            ctx = validate_compose_local_path(
                raw_ctx,
                filename=filename,
                label=f"service {service_name!r} build.context",
            )
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} build.context must be a string"
            )
    match build_map.get("dockerfile", "Dockerfile"):
        case str() as raw_df:
            df_rel = validate_compose_local_path(
                raw_df,
                filename=filename,
                label=f"service {service_name!r} build.dockerfile",
            )
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} build.dockerfile must be a string"
            )
    if not dangerously_allow_vanilla_tasks:
        expected_ctx = f"sidecar/{service_name}"
        if mismatches_strict_build(
            ctx,
            expected_ctx,
            df_rel,
        ):
            raise ValueError(
                f"{filename} service {service_name!r} build must equal {{context: {expected_ctx!r}, dockerfile: 'Dockerfile'}} in strict mode"
            )
    return {"context": ctx, "dockerfile": df_rel}, (ctx, df_rel)


def is_invalid_compose_image(raw_img: object) -> bool:
    return (
        not isinstance(raw_img, str)
        or not raw_img.strip()
        or raw_img != raw_img.strip()
        or has_control_chars(raw_img)
        or "$" in raw_img
    )


def has_dotted_parent_segment(parts: list[str]) -> bool:
    return len(parts) >= min_multi_segment_parts and "." in parts[0]


def escapes_compose_path(parts: list[str]) -> bool:
    return any(part.lower().endswith(".git") for part in parts) or ".." in parts


def is_untrimmed_or_empty(raw: str) -> bool:
    return not raw or raw != strip_yaml_ascii(raw)


def is_first_doc_marker(stripped: str, *, seen_doc_marker: bool) -> bool:
    return not seen_doc_marker and stripped == "---"


def is_blank_or_comment(stripped: str) -> bool:
    return not stripped or stripped.startswith("#")


def is_invalid_compose_parts(parts: list[str]) -> bool:
    return not parts or ".." in parts


def collect_nonzero_posix_parts(rel_path: PurePosixPath) -> list[str]:
    return [part for part in rel_path.parts if part not in {"", "."}]


def parse_compose_manifest(compose_text: str, *, filename: str) -> dict[str, object]:
    """Parse a strict JSON or YAML Compose manifest into a plain Python mapping."""
    json_body = try_extract_json_compose_body(compose_text)
    if json_body is not None:
        try:
            parsed = cast(
                object,
                json.loads(
                    json_body,
                    object_pairs_hook=lambda pairs: reject_duplicate_json_pairs(
                        pairs, filename=filename
                    ),
                    parse_constant=lambda token: reject_json_constant(
                        token, filename=filename
                    ),
                ),
            )
        except json.JSONDecodeError:
            parsed = None
        except RecursionError as err:
            raise ValueError(
                f"{filename} exceeds JSON nesting cap ({max_json_compose_depth})"
            ) from err
        if parsed is not None:
            if not isinstance(parsed, dict):
                raise ValueError(f"{filename} root must be a mapping")
            parsed_map = cast(dict[str, object], parsed)
            check_json_depth(parsed_map, filename=filename)
            reject_compose_surrogates(parsed_map, filename=filename)
            return parsed_map

    lines = preprocess_yaml_lines(compose_text, filename=filename)
    if not lines:
        return {}
    root_indent = lines[0][0]
    root, next_idx = parse_yaml_block(
        lines,
        0,
        root_indent,
        filename=filename,
    )
    if has_trailing_yaml_lines(next_idx, lines):
        raise ValueError(f"{filename} contains unexpected trailing YAML content")
    if not isinstance(root, dict):
        raise TypeError(f"{filename} root must be a mapping")
    parsed_root = cast(dict[str, object], root)
    reject_compose_surrogates(parsed_root, filename=filename)
    return parsed_root


def validate_compose_manifest(
    compose_text: str,
    *,
    filename: str,
    allowed_vars: frozenset[str],
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
) -> tuple[dict[str, object], list[tuple[str, str]]]:
    """Validate Compose YAML/JSON against the closed allowlist schema and return canonical JSON doc."""
    parsed = parse_compose_manifest(compose_text, filename=filename)
    if not has_exact_keys(parsed, frozenset({"services"})):
        extra = sorted(str(k) for k in parsed if k != "services")
        if extra:
            raise ValueError(
                f"{filename} uses disallowed top-level Compose key(s): {', '.join(repr(k) for k in extra)}"
            )
        raise ValueError(f"{filename} must define a non-empty 'services' mapping")
    raw_services = parsed["services"]
    if not is_nonempty_mapping(raw_services):
        raise ValueError(f"{filename} 'services' must be a non-empty mapping")

    canonical_services: dict[str, dict[str, object]] = {}
    custom_dockerfiles: list[tuple[str, str]] = []
    for raw_name, raw_svc in cast(Mapping[object, object], raw_services).items():
        if is_invalid_dollar_key(raw_name):
            raise ValueError(f"{filename} has invalid service name: {raw_name!r}")
        service_name = validate_sidecar_name(cast(str, raw_name))
        match raw_svc:
            case Mapping():
                svc_map = cast(Mapping[object, object], raw_svc)
            case _:
                raise ValueError(
                    f"{filename} service {service_name!r} must be a mapping"
                )
        svc_keys: set[str] = set()
        for raw_key in svc_map:
            if is_invalid_dollar_key(raw_key):
                raise ValueError(
                    f"{filename} service {service_name!r} uses invalid directive key: {raw_key!r}"
                )
            key_str = cast(str, raw_key)
            if key_str not in compose_allowed_service_keys:
                raise ValueError(
                    f"{filename} uses disallowed Compose directive: {raw_key!r}"
                )
            svc_keys.add(key_str)
        has_image = "image" in svc_keys
        has_build = "build" in svc_keys
        if has_image == has_build:
            raise ValueError(
                f"{filename} service {service_name!r} must specify exactly one of 'image' or 'build'"
            )

        canonical_svc: dict[str, object] = {}
        if has_image:
            raw_img = svc_map["image"]
            if is_invalid_compose_image(raw_img):
                raise ValueError(
                    f"{filename} service {service_name!r} image must be a literal OCI ref without '$': {raw_img!r}"
                )
            img_str = cast(str, raw_img)
            if not is_digest_pinned_ref(img_str):
                ensure_refs_pinned(
                    (img_str,),
                    label=f"{filename} image",
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                )
            canonical_svc["image"] = img_str
        else:
            canonical_build, df_target = validate_compose_service_build(
                svc_map["build"],
                service_name=service_name,
                filename=filename,
                dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            )
            canonical_svc["build"] = canonical_build
            custom_dockerfiles.append(df_target)

        if "environment" in svc_keys:
            canonical_svc["environment"] = validate_compose_service_environment(
                svc_map["environment"],
                service_name=service_name,
                filename=filename,
                allowed_vars=allowed_vars,
            )
        if "command" in svc_keys:
            canonical_svc["command"] = validate_compose_service_command(
                svc_map["command"],
                service_name=service_name,
                filename=filename,
            )
        if "deploy" in svc_keys:
            canonical_svc["deploy"] = validate_compose_service_deploy(
                svc_map["deploy"],
                service_name=service_name,
                filename=filename,
            )
        canonical_services[service_name] = canonical_svc

    return {"services": canonical_services}, custom_dockerfiles


def read_compose_relative_text(
    base_dir_fd: int,
    *,
    subdir_label: str,
    context_rel: str,
    dockerfile_rel: str,
) -> str:
    parts = compose_relative_parts(
        context_rel,
        dockerfile_rel,
        subdir_label=subdir_label,
    )
    rel_label = f"{subdir_label}/{'/'.join(parts)}"
    with open_compose_relative_parent_fd(
        base_dir_fd,
        parts,
        label=rel_label,
    ) as parent_fd:
        return read_regular_text(
            parts[-1],
            label=rel_label,
            context="Dockerfile",
            dir_fd=parent_fd,
        )


def validate_compose_local_path(
    raw: str,
    *,
    filename: str,
    label: str,
) -> str:
    if raw == ".":
        return raw
    if is_untrimmed_or_empty(raw):
        raise ValueError(f"{filename} {label} must stay inside task directory: {raw!r}")
    parts = raw.split("/")
    if escapes_compose_path(parts):
        raise ValueError(f"{filename} {label} cannot escape task directory: {raw!r}")
    if any(not compose_path_segment_re.fullmatch(part) for part in parts):
        raise ValueError(f"{filename} {label} must stay inside task directory: {raw!r}")
    if has_dotted_parent_segment(parts):
        raise ValueError(f"{filename} {label} must stay inside task directory: {raw!r}")
    return raw


def try_extract_json_compose_body(text: str) -> str | None:
    raw_lines = split_yaml_lines_strict(text)
    idx = 0
    seen_doc_marker = False
    while idx < len(raw_lines):
        stripped = strip_yaml_ascii(raw_lines[idx])
        if is_blank_or_comment(stripped):
            idx += 1
            continue
        if is_first_doc_marker(stripped, seen_doc_marker=seen_doc_marker):
            seen_doc_marker = True
            idx += 1
            continue
        break
    rest = "\n".join(raw_lines[idx:]).strip(" \t\n\r")
    if rest.startswith("{"):
        return rest
    return None


@contextmanager
def open_compose_relative_parent_fd(
    base_dir_fd: int,
    parts: Sequence[str],
    *,
    label: str,
) -> Generator[int]:
    opened_fds: list[int] = []
    cur_fd = base_dir_fd
    try:
        for segment in parts[:-1]:
            cur_fd = open_dir_checked(
                segment,
                label=label,
                context="compose build context",
                dir_fd=cur_fd,
            )
            opened_fds.append(cur_fd)
        yield cur_fd
    finally:
        for fd in reversed(opened_fds):
            os.close(fd)


def compose_relative_parts(
    context_rel: str,
    dockerfile_rel: str,
    *,
    subdir_label: str,
) -> list[str]:
    rel_path = PurePosixPath(context_rel) / PurePosixPath(dockerfile_rel)
    parts = collect_nonzero_posix_parts(rel_path)
    if is_invalid_compose_parts(parts):
        raise ValueError(
            f"{subdir_label} custom Dockerfile path cannot escape directory: {rel_path.as_posix()!r}"
        )
    return parts
