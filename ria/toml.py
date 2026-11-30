import json
import re
from collections.abc import Mapping, Sequence
from typing import cast

bare_key_re = re.compile(r"^[A-Za-z0-9_-]+$")


def format_toml_key(key: str) -> str:
    if bare_key_re.match(key):
        return key
    return json.dumps(key)


def format_toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        seq = cast(Sequence[object], value)
        items = [format_toml_value(item) for item in seq]
        return "[" + ", ".join(items) + "]"
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        entries = [
            f"{format_toml_key(str(k))} = {format_toml_value(v)}"
            for k, v in mapping.items()
            if v is not None
        ]
        return "{ " + ", ".join(entries) + " }"
    raise TypeError(f"unsupported TOML value type: {type(value).__name__}")


def is_table_array(value: object) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    seq = cast(Sequence[object], value)
    return bool(seq) and all(isinstance(item, Mapping) for item in seq)


def emit_toml_table(
    lines: list[str],
    data: Mapping[str, object],
    prefix: tuple[str, ...],
) -> None:
    scalars: list[tuple[str, object]] = []
    tables: list[tuple[str, Mapping[str, object]]] = []
    arrays_of_tables: list[tuple[str, Sequence[Mapping[str, object]]]] = []

    for key, value in data.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            tables.append((key, cast(Mapping[str, object], value)))
        elif is_table_array(value):
            arrays_of_tables.append((key, cast(Sequence[Mapping[str, object]], value)))
        else:
            scalars.append((key, value))

    if prefix and (scalars or (not tables and not arrays_of_tables)):
        if lines:
            lines.append("")
        header = ".".join(format_toml_key(part) for part in prefix)
        lines.append(f"[{header}]")

    for key, value in scalars:
        lines.append(f"{format_toml_key(key)} = {format_toml_value(value)}")

    for key, items in arrays_of_tables:
        header = ".".join(format_toml_key(part) for part in (*prefix, key))
        for item in items:
            if lines:
                lines.append("")
            lines.append(f"[[{header}]]")
            emit_toml_table(lines, item, ())

    for key, sub in tables:
        emit_toml_table(lines, sub, (*prefix, key))


def dump_toml(data: Mapping[str, object]) -> str:
    """Serialize a nested mapping to deterministic TOML text."""
    lines: list[str] = []
    emit_toml_table(lines, data, ())
    return "\n".join(lines) + "\n"


def format_yaml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    raise TypeError(f"unsupported YAML scalar type: {type(value).__name__}")


def emit_yaml(lines: list[str], value: object, indent: int) -> None:
    pad = " " * indent
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        for key, item in mapping.items():
            if item is None:
                continue
            if isinstance(item, Mapping):
                lines.append(f"{pad}{key}:")
                emit_yaml(lines, cast(object, item), indent + 2)
            elif isinstance(item, (list, tuple)):
                seq = cast(Sequence[object], item)
                if not seq:
                    lines.append(f"{pad}{key}: []")
                else:
                    lines.append(f"{pad}{key}:")
                    emit_yaml(lines, seq, indent + 2)
            else:
                lines.append(f"{pad}{key}: {format_yaml_scalar(item)}")
        return
    if isinstance(value, (list, tuple)):
        seq = cast(Sequence[object], value)
        for item in seq:
            if isinstance(item, Mapping):
                mapping = cast(Mapping[object, object], item)
                entries = [(k, v) for k, v in mapping.items() if v is not None]
                if not entries:
                    lines.append(f"{pad}- {{}}")
                    continue
                first_k, first_v = entries[0]
                if isinstance(first_v, (Mapping, list, tuple)):
                    lines.append(f"{pad}- {first_k}:")
                    emit_yaml(lines, cast(object, first_v), indent + 4)
                else:
                    lines.append(f"{pad}- {first_k}: {format_yaml_scalar(first_v)}")
                for k, v in entries[1:]:
                    if isinstance(v, (Mapping, list, tuple)):
                        lines.append(f"{pad}  {k}:")
                        emit_yaml(lines, cast(object, v), indent + 4)
                    else:
                        lines.append(f"{pad}  {k}: {format_yaml_scalar(v)}")
            else:
                lines.append(f"{pad}- {format_yaml_scalar(item)}")
        return
    lines.append(f"{pad}{format_yaml_scalar(value)}")


def dump_yaml(data: Mapping[str, object]) -> str:
    """Serialize a nested mapping to clean YAML (used for docker-compose.yaml)."""
    lines: list[str] = []
    emit_yaml(lines, data, 0)
    return "\n".join(lines) + "\n"
