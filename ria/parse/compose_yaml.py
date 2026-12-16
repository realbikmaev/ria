import json
from collections.abc import Sequence
from typing import cast

from ria.parse.compose_scalar import (
    find_yaml_mapping_colon,
    is_doubled_single_quote,
    is_yaml_doc_marker,
    is_yaml_quote_start,
    parse_yaml_flow_mapping,
    parse_yaml_key,
    parse_yaml_scalar,
    strip_yaml_ascii,
    yaml_space_chars,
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

max_yaml_block_depth = 32

max_json_compose_depth = 32

yaml_forbidden_line_chars = frozenset({"\u0085", "\u2028", "\u2029", "\x0b", "\x0c"})

surrogate_low = 0xD800

surrogate_high = 0xDFFF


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


def is_first_doc_marker(stripped: str, *, seen_doc_marker: bool) -> bool:
    return not seen_doc_marker and stripped == "---"


def is_blank_or_comment(stripped: str) -> bool:
    return not stripped or stripped.startswith("#")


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
