import json
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import PurePosixPath
from typing import cast

from ria.fs import open_dir_checked, read_regular_text
from ria.harbor import has_control_chars

compose_filenames = (
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
    "docker-compose.override.yaml",
    "docker-compose.override.yml",
    "compose.override.yaml",
    "compose.override.yml",
)
yaml_forbidden_leading_chars = frozenset("&*!%@`|>")
max_yaml_flow_depth = 16


def strip_yaml_inline_comment(line: str, *, filename: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if (
            ch == "#"
            and not in_single
            and not in_double
            and (idx == 0 or line[idx - 1].isspace())
        ):
            return line[:idx]
    if in_single or in_double or escaped:
        raise ValueError(f"{filename} contains unterminated quoted string")
    return line


def split_yaml_flow_items(inner: str, *, filename: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    brace_depth = 0
    bracket_depth = 0
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == "'":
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
        elif ch == "," and brace_depth == 0 and bracket_depth == 0:
            part = "".join(buf)
            if not part.strip():
                raise ValueError(f"{filename} has empty item in YAML flow collection")
            items.append(part)
            buf = []
        else:
            buf.append(ch)
    if in_single or in_double or escaped or brace_depth != 0 or bracket_depth != 0:
        raise ValueError(f"{filename} has unterminated YAML flow syntax")
    if buf:
        part = "".join(buf)
        if not part.strip():
            raise ValueError(f"{filename} has trailing comma in YAML flow collection")
        items.append(part)
    return items


def find_yaml_mapping_colon(text: str, *, flow: bool = False) -> int | None:
    in_single = False
    in_double = False
    escaped = False
    brace_depth = 0
    bracket_depth = 0
    last_nonspace = ""
    n = len(text)
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
                last_nonspace = ch
            continue
        if in_single:
            if ch == "'":
                in_single = False
                last_nonspace = ch
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
        elif (
            ch == ":"
            and brace_depth == 0
            and bracket_depth == 0
            and (
                idx + 1 == n
                or text[idx + 1].isspace()
                or (flow and last_nonspace in {'"', "'"})
            )
        ):
            return idx
        elif not ch.isspace():
            last_nonspace = ch
    return None


def parse_yaml_single_quoted(raw: str, *, filename: str) -> str:
    if len(raw) < 2 or not raw.endswith("'"):
        raise ValueError(f"{filename} has invalid single-quoted YAML string: {raw!r}")
    inner = raw[1:-1]
    out: list[str] = []
    idx = 0
    while idx < len(inner):
        if inner[idx] == "'":
            if idx + 1 < len(inner) and inner[idx + 1] == "'":
                out.append("'")
                idx += 2
                continue
            raise ValueError(
                f"{filename} has unescaped quote in single-quoted YAML string: {raw!r}"
            )
        out.append(inner[idx])
        idx += 1
    return "".join(out)


def parse_yaml_flow_mapping(
    cleaned: str, *, filename: str, flow_depth: int
) -> dict[str, object]:
    if not cleaned.endswith("}"):
        raise ValueError(f"{filename} uses unsupported multiline YAML flow mapping")
    inner = cleaned[1:-1].strip()
    if not inner:
        return {}
    mapping: dict[str, object] = {}
    for raw_item in split_yaml_flow_items(inner, filename=filename):
        item = raw_item.strip()
        colon = find_yaml_mapping_colon(item, flow=True)
        if colon is None:
            raise ValueError(
                f"{filename} uses unsupported YAML flow mapping entry: {item!r}"
            )
        key = parse_yaml_key(item[:colon], filename=filename)
        if key in mapping:
            raise ValueError(f"{filename} has duplicate YAML key: {key!r}")
        val_raw = item[colon + 1 :].strip()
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


def parse_yaml_flow_sequence(
    cleaned: str, *, filename: str, flow_depth: int
) -> list[object]:
    if not cleaned.endswith("]"):
        raise ValueError(f"{filename} uses unsupported multiline YAML flow list")
    inner = cleaned[1:-1].strip()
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
    cleaned = raw.strip()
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
            cleaned, filename=filename, flow_depth=flow_depth
        )
    if cleaned.startswith("["):
        if not allow_flow:
            raise ValueError(
                f"{filename} uses unsupported YAML flow list in key: {cleaned!r}"
            )
        return parse_yaml_flow_sequence(
            cleaned, filename=filename, flow_depth=flow_depth
        )
    if any(ch in cleaned for ch in ("{", "}", "[", "]")):
        raise ValueError(f"{filename} uses unsupported YAML flow syntax: {cleaned!r}")
    if cleaned[0] in yaml_forbidden_leading_chars:
        raise ValueError(
            f"{filename} uses unsupported YAML anchor/alias/tag/block syntax: {cleaned!r}"
        )
    if cleaned in {"---", "..."}:
        raise ValueError(f"{filename} uses unsupported multi-document YAML marker")
    lowered = cleaned.lower()
    if lowered in {"null", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if cleaned.isdigit() or (cleaned.startswith("-") and cleaned[1:].isdigit()):
        return int(cleaned)
    return cleaned


def preprocess_yaml_lines(text: str, *, filename: str) -> list[tuple[int, str]]:
    clean_text = text.removeprefix("\ufeff")
    raw_lines = clean_text.splitlines()
    lines: list[tuple[int, str]] = []
    seen_content = False
    for raw_line in raw_lines:
        stripped_no_comment = strip_yaml_inline_comment(
            raw_line, filename=filename
        ).rstrip()
        if not stripped_no_comment.strip():
            continue
        lead_len = len(stripped_no_comment) - len(stripped_no_comment.lstrip(" "))
        if "\t" in stripped_no_comment[:lead_len] or stripped_no_comment[
            lead_len:
        ].startswith("\t"):
            raise ValueError(f"{filename} uses tabs in YAML indentation")
        content = stripped_no_comment[lead_len:]
        if not seen_content and lead_len == 0 and content == "---":
            seen_content = True
            continue
        seen_content = True
        if content in {"---", "..."}:
            raise ValueError(f"{filename} uses unsupported multi-document YAML marker")
        if content == "?" or content.startswith("? "):
            raise ValueError(f"{filename} uses unsupported explicit YAML mapping key")
        lines.append((lead_len, content))
    return lines


def parse_yaml_key(raw_key: str, *, filename: str) -> str:
    parsed = parse_yaml_scalar(raw_key, filename=filename, allow_flow=False)
    if not isinstance(parsed, str) or not parsed:
        raise ValueError(f"{filename} has invalid YAML mapping key: {raw_key!r}")
    if parsed == "<<":
        raise ValueError(f"{filename} uses unsupported YAML merge key '<<'")
    return parsed


def parse_yaml_sequence(
    lines: list[tuple[int, str]],
    idx: int,
    seq_indent: int,
    *,
    filename: str,
) -> tuple[list[object], int]:
    items: list[object] = []
    n = len(lines)
    while idx < n:
        indent, content = lines[idx]
        if indent < seq_indent:
            break
        if indent > seq_indent:
            raise ValueError(f"{filename} has unexpected YAML sequence indentation")
        if content != "-" and not content.startswith("- "):
            break
        rest = content[1:]
        if not rest.strip():
            idx += 1
            if idx < n and lines[idx][0] > seq_indent:
                child, idx = parse_yaml_block(
                    lines, idx, lines[idx][0], filename=filename
                )
                items.append(child)
            else:
                items.append(None)
            continue
        pad_after_dash = len(rest) - len(rest.lstrip(" "))
        item_text = rest[pad_after_dash:]
        item_indent = seq_indent + 1 + pad_after_dash
        colon = find_yaml_mapping_colon(item_text)
        if colon is not None:
            key = parse_yaml_key(item_text[:colon], filename=filename)
            val_raw = item_text[colon + 1 :].strip()
            idx += 1
            entry_map: dict[str, object] = {}
            if val_raw:
                entry_map[key] = parse_yaml_scalar(val_raw, filename=filename)
            elif idx < n and lines[idx][0] > item_indent:
                entry_map[key], idx = parse_yaml_block(
                    lines, idx, lines[idx][0], filename=filename
                )
            elif (
                idx < n
                and lines[idx][0] == item_indent
                and (lines[idx][1] == "-" or lines[idx][1].startswith("- "))
            ):
                entry_map[key], idx = parse_yaml_sequence(
                    lines, idx, item_indent, filename=filename
                )
            else:
                entry_map[key] = None
            if (
                idx < n
                and lines[idx][0] == item_indent
                and not (lines[idx][1] == "-" or lines[idx][1].startswith("- "))
            ):
                more, idx = parse_yaml_mapping(
                    lines, idx, item_indent, filename=filename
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
) -> tuple[dict[str, object], int]:
    mapping: dict[str, object] = {}
    n = len(lines)
    while idx < n:
        indent, content = lines[idx]
        if indent < map_indent:
            break
        if indent > map_indent:
            raise ValueError(f"{filename} has unexpected YAML mapping indentation")
        if content == "-" or content.startswith("- "):
            break
        colon = find_yaml_mapping_colon(content)
        if colon is None:
            raise ValueError(
                f"{filename} uses unsupported YAML syntax (expected key: value): {content!r}"
            )
        key = parse_yaml_key(content[:colon], filename=filename)
        if key in mapping:
            raise ValueError(f"{filename} has duplicate YAML key: {key!r}")
        val_raw = content[colon + 1 :].strip()
        idx += 1
        if val_raw:
            mapping[key] = parse_yaml_scalar(val_raw, filename=filename)
        elif idx < n and lines[idx][0] > map_indent:
            mapping[key], idx = parse_yaml_block(
                lines, idx, lines[idx][0], filename=filename
            )
        elif (
            idx < n
            and lines[idx][0] == map_indent
            and (lines[idx][1] == "-" or lines[idx][1].startswith("- "))
        ):
            mapping[key], idx = parse_yaml_sequence(
                lines, idx, map_indent, filename=filename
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
) -> tuple[object, int]:
    _, content = lines[idx]
    if content == "-" or content.startswith("- "):
        return parse_yaml_sequence(lines, idx, block_indent, filename=filename)
    return parse_yaml_mapping(lines, idx, block_indent, filename=filename)


def try_extract_json_compose_body(text: str) -> str | None:
    clean_text = text.removeprefix("\ufeff")
    raw_lines = clean_text.splitlines()
    idx = 0
    seen_doc_marker = False
    while idx < len(raw_lines):
        stripped = raw_lines[idx].strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if not seen_doc_marker and stripped == "---":
            seen_doc_marker = True
            idx += 1
            continue
        break
    rest = "\n".join(raw_lines[idx:]).strip()
    if rest.startswith("{"):
        return rest
    return None


def parse_compose_manifest(compose_text: str, *, filename: str) -> dict[str, object]:
    """Parse a strict JSON or YAML Compose manifest into a plain Python mapping."""
    json_body = try_extract_json_compose_body(compose_text)
    if json_body is not None:
        try:
            parsed = cast(object, json.loads(json_body))
        except json.JSONDecodeError as err:
            raise ValueError(f"{filename} is not valid JSON Compose manifest") from err
        if not isinstance(parsed, dict):
            raise ValueError(f"{filename} root must be a mapping")
        return cast(dict[str, object], parsed)

    lines = preprocess_yaml_lines(compose_text, filename=filename)
    if not lines:
        return {}
    root_indent = lines[0][0]
    root, next_idx = parse_yaml_block(lines, 0, root_indent, filename=filename)
    if next_idx != len(lines):
        raise ValueError(f"{filename} contains unexpected trailing YAML content")
    if not isinstance(root, dict):
        raise TypeError(f"{filename} root must be a mapping")
    return cast(dict[str, object], root)


def validate_compose_local_path(raw: str, *, filename: str, label: str) -> str:
    cleaned = raw.strip()
    if (
        not cleaned
        or cleaned != raw
        or has_control_chars(cleaned)
        or cleaned.startswith(("/", "git@"))
        or "\\" in cleaned
        or "://" in cleaned
        or "$" in cleaned
    ):
        raise ValueError(f"{filename} {label} must stay inside task directory: {raw!r}")
    parts = cleaned.split("/")
    if ".." in parts:
        raise ValueError(f"{filename} {label} cannot escape task directory: {raw!r}")
    return cleaned


def compose_relative_parts(
    context_rel: str, dockerfile_rel: str, *, subdir_label: str
) -> list[str]:
    rel_path = PurePosixPath(context_rel) / PurePosixPath(dockerfile_rel)
    parts = [part for part in rel_path.parts if part not in {"", "."}]
    if not parts or ".." in parts:
        raise ValueError(
            f"{subdir_label} custom Dockerfile path cannot escape directory: {rel_path.as_posix()!r}"
        )
    return parts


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


def read_compose_relative_text(
    base_dir_fd: int,
    *,
    subdir_label: str,
    context_rel: str,
    dockerfile_rel: str,
) -> str:
    parts = compose_relative_parts(
        context_rel, dockerfile_rel, subdir_label=subdir_label
    )
    rel_label = f"{subdir_label}/{'/'.join(parts)}"
    with open_compose_relative_parent_fd(
        base_dir_fd, parts, label=rel_label
    ) as parent_fd:
        return read_regular_text(
            parts[-1],
            label=rel_label,
            context="Dockerfile",
            dir_fd=parent_fd,
        )
