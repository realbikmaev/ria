import datetime
import json
import re
from collections.abc import Mapping, Sequence
from typing import cast

bare_key_re = re.compile(r"[A-Za-z0-9_-]+")

yaml_bare_key_re = re.compile(r"[A-Za-z0-9_.-]+")

yaml_reserved_keys = frozenset({"true", "false", "null", "yes", "no", "on", "off", "~"})

yaml_indent_step = 2

toml_ascii_space = 0x20

toml_ascii_del = 0x7F

toml_surrogate_low = 0xD800

toml_surrogate_high = 0xDFFF

toml_char_escapes: dict[str, str] = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def format_yaml_scalar(value: object) -> str:
    match value:
        case None:
            return "null"
        case bool():
            return "true" if value else "false"
        case int() | float():
            return str(value)
        case str():
            return json.dumps(value)
        case _:
            raise TypeError(f"unsupported YAML scalar type: {type(value).__name__}")


def is_yaml_bare_key(text: str) -> bool:
    return bool(
        yaml_bare_key_re.fullmatch(text) and text.lower() not in yaml_reserved_keys
    )


def format_yaml_key(key: object) -> str:
    text = str(key)
    if is_yaml_bare_key(text):
        return text
    return json.dumps(text)


def emit_yaml_entry(
    lines: list[str],
    prefix: str,
    key: object,
    item: object,
    child_indent: int,
    *,
    preserve_null: bool = False,
) -> None:
    rendered_key = format_yaml_key(key)
    match item:
        case Mapping():
            sub_map = cast(Mapping[object, object], item)
            has_entries = (
                bool(sub_map)
                if preserve_null
                else any(v is not None for v in sub_map.values())
            )
            if not has_entries:
                lines.append(f"{prefix}{rendered_key}: {{}}")
            else:
                lines.append(f"{prefix}{rendered_key}:")
                emit_yaml(
                    lines,
                    cast(object, sub_map),
                    child_indent,
                    preserve_null=preserve_null,
                )
        case list() | tuple():
            seq = cast(Sequence[object], item)
            if not seq:
                lines.append(f"{prefix}{rendered_key}: []")
            else:
                lines.append(f"{prefix}{rendered_key}:")
                emit_yaml(
                    lines,
                    seq,
                    child_indent,
                    preserve_null=preserve_null,
                )
        case _:
            lines.append(f"{prefix}{rendered_key}: {format_yaml_scalar(item)}")


def non_null_mapping_entries(
    mapping: Mapping[object, object],
) -> list[tuple[object, object]]:
    return [(k, v) for k, v in mapping.items() if v is not None]


def emit_yaml_sequence_mapping(
    lines: list[str],
    mapping: Mapping[object, object],
    indent: int,
    *,
    preserve_null: bool = False,
) -> None:
    pad = " " * indent
    entries = (
        list(mapping.items()) if preserve_null else non_null_mapping_entries(mapping)
    )
    if not entries:
        lines.append(f"{pad}- {{}}")
        return
    child_indent = indent + yaml_indent_step * 2
    first_k, first_v = entries[0]
    emit_yaml_entry(
        lines,
        f"{pad}- ",
        first_k,
        first_v,
        child_indent,
        preserve_null=preserve_null,
    )
    for k, v in entries[1:]:
        emit_yaml_entry(
            lines,
            f"{pad}  ",
            k,
            v,
            child_indent,
            preserve_null=preserve_null,
        )


def should_emit_yaml_item(item: object, *, preserve_null: bool) -> bool:
    return preserve_null or item is not None


def emit_yaml(
    lines: list[str],
    value: object,
    indent: int,
    *,
    preserve_null: bool = False,
) -> None:
    pad = " " * indent
    match value:
        case Mapping():
            mapping = cast(Mapping[object, object], value)
            for key, item in mapping.items():
                if should_emit_yaml_item(item, preserve_null=preserve_null):
                    emit_yaml_entry(
                        lines,
                        pad,
                        key,
                        item,
                        indent + yaml_indent_step,
                        preserve_null=preserve_null,
                    )
        case list() | tuple():
            seq = cast(Sequence[object], value)
            for item in seq:
                match item:
                    case Mapping():
                        emit_yaml_sequence_mapping(
                            lines,
                            cast(Mapping[object, object], item),
                            indent,
                            preserve_null=preserve_null,
                        )
                    case list() | tuple():
                        seq_item = cast(Sequence[object], item)
                        if not seq_item:
                            lines.append(f"{pad}- []")
                        else:
                            lines.append(f"{pad}-")
                            emit_yaml(
                                lines,
                                seq_item,
                                indent + yaml_indent_step,
                                preserve_null=preserve_null,
                            )
                    case _:
                        lines.append(f"{pad}- {format_yaml_scalar(item)}")
        case _:
            lines.append(f"{pad}{format_yaml_scalar(value)}")


def is_toml_control_code(code: int) -> bool:
    return code < toml_ascii_space or code == toml_ascii_del


def format_toml_string(value: str) -> str:
    out: list[str] = ['"']
    for ch in value:
        escaped = toml_char_escapes.get(ch)
        if escaped is not None:
            out.append(escaped)
            continue
        code = ord(ch)
        if toml_surrogate_low <= code <= toml_surrogate_high:
            raise ValueError("TOML string cannot contain UTF-16 surrogate code point")
        if is_toml_control_code(code):
            out.append(f"\\u{code:04x}")
            continue
        out.append(ch)
    out.append('"')
    return "".join(out)


def format_toml_key(key: str) -> str:
    if bare_key_re.fullmatch(key):
        return key
    return format_toml_string(key)


def format_toml_value(value: object) -> str:
    match value:
        case bool():
            return "true" if value else "false"
        case int():
            return str(value)
        case float():
            return repr(value)
        case str():
            return format_toml_string(value)
        case datetime.datetime() | datetime.date() | datetime.time():
            return value.isoformat()
        case list() | tuple():
            seq = cast(Sequence[object], value)
            items = ", ".join(format_toml_value(item) for item in seq)
            return f"[{items}]"
        case Mapping():
            mapping = cast(Mapping[object, object], value)
            entries = ", ".join(
                f"{format_toml_key(str(k))} = {format_toml_value(v)}"
                for k, v in mapping.items()
                if v is not None
            )
            return f"{{ {entries} }}"
        case _:
            raise TypeError(f"unsupported TOML value type: {type(value).__name__}")


def should_emit_toml_header(
    emit_header: bool,
    prefix: tuple[str, ...],
    scalars: Sequence[object],
    tables: Sequence[object],
    arrays_of_tables: Sequence[object],
) -> bool:
    return bool(
        emit_header and prefix and (scalars or (not tables and not arrays_of_tables))
    )


def is_table_array(value: object) -> bool:
    match value:
        case list() | tuple():
            seq = cast(Sequence[object], value)
            return bool(seq) and all(isinstance(item, Mapping) for item in seq)
        case _:
            return False


def partition_toml_entries(
    data: Mapping[str, object],
) -> tuple[
    list[tuple[str, object]],
    list[tuple[str, Mapping[str, object]]],
    list[tuple[str, Sequence[Mapping[str, object]]]],
]:
    scalars: list[tuple[str, object]] = []
    tables: list[tuple[str, Mapping[str, object]]] = []
    arrays_of_tables: list[tuple[str, Sequence[Mapping[str, object]]]] = []
    for key, value in data.items():
        match value:
            case None:
                continue
            case Mapping():
                tables.append((key, cast(Mapping[str, object], value)))
            case _ if is_table_array(value):
                arrays_of_tables.append(
                    (key, cast(Sequence[Mapping[str, object]], value))
                )
            case _:
                scalars.append((key, value))
    return scalars, tables, arrays_of_tables


def emit_toml_table(
    lines: list[str],
    data: Mapping[str, object],
    prefix: tuple[str, ...],
    *,
    emit_header: bool = True,
) -> None:
    scalars, tables, arrays_of_tables = partition_toml_entries(data)
    if should_emit_toml_header(
        emit_header,
        prefix,
        scalars,
        tables,
        arrays_of_tables,
    ):
        if lines:
            lines.append("")
        header = ".".join(format_toml_key(part) for part in prefix)
        lines.append(f"[{header}]")
    for key, value in scalars:
        lines.append(f"{format_toml_key(key)} = {format_toml_value(value)}")
    for key, items in arrays_of_tables:
        array_prefix = (*prefix, key)
        header = ".".join(format_toml_key(part) for part in array_prefix)
        for item in items:
            if lines:
                lines.append("")
            lines.append(f"[[{header}]]")
            emit_toml_table(
                lines,
                item,
                array_prefix,
                emit_header=False,
            )
    for key, sub in tables:
        emit_toml_table(
            lines,
            sub,
            (*prefix, key),
        )


def dump_yaml(data: Mapping[str, object], *, preserve_null: bool = False) -> str:
    """Serialize a nested mapping to clean YAML (used for docker-compose.yaml)."""
    lines: list[str] = []
    emit_yaml(
        lines,
        data,
        0,
        preserve_null=preserve_null,
    )
    return "\n".join(lines) + "\n"


def dump_toml(data: Mapping[str, object]) -> str:
    """Serialize a nested mapping to deterministic TOML text."""
    lines: list[str] = []
    emit_toml_table(
        lines,
        data,
        (),
    )
    return "\n".join(lines) + "\n"
