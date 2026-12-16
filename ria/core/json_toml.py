import json
import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ria.core.file_io import read_regular_text
from ria.core.trust import max_metadata_file_bytes

max_json_nesting_depth = 64

task_id_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

json_string_escape_re = re.compile(r'["\\]')

json_struct_token_re = re.compile(r'["{}\[\]]')


def is_invalid_task_id_text(cleaned: str, raw: str) -> bool:
    return not cleaned or cleaned != raw or not task_id_re.fullmatch(cleaned)


def validate_task_id(task_id: str) -> str:
    cleaned = task_id.strip()
    if is_invalid_task_id_text(cleaned, task_id):
        raise ValueError(
            f"invalid task_id {task_id!r}: must match {task_id_re.pattern}"
        )
    return cleaned


def is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_toml_file(
    path: Path, *, max_bytes: int = max_metadata_file_bytes
) -> dict[str, object]:
    text = read_regular_text(
        path,
        max_bytes=max_bytes,
        context="toml file",
    )
    return cast(dict[str, object], tomllib.loads(text))


def check_json_nesting_depth(
    text: str,
    *,
    max_depth: int = max_json_nesting_depth,
    label: str = "json",
) -> None:
    depth = 0
    idx = 0
    in_string = False
    while True:
        if in_string:
            matched = json_string_escape_re.search(text, idx)
            if matched is None:
                return
            tok = matched.group(0)
            if tok == "\\":
                idx = matched.end() + 1
            else:
                in_string = False
                idx = matched.end()
            continue
        matched = json_struct_token_re.search(text, idx)
        if matched is None:
            return
        tok = matched.group(0)
        idx = matched.end()
        if tok == '"':
            in_string = True
        elif tok in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting too deep (>{max_depth}) in {label}")
        else:
            depth = max(0, depth - 1)


def task_id_from_toml(data: Mapping[str, object], *, fallback: str) -> str:
    metadata = data.get("metadata")
    if isinstance(metadata, Mapping):
        raw = cast(Mapping[str, object], metadata).get("task_id")
        if is_nonempty_str(raw):
            return validate_task_id(cast(str, raw))
    return validate_task_id(fallback)


def load_task_toml(task_dir: Path) -> dict[str, object]:
    task_toml_path = task_dir / "task.toml"
    try:
        _ = os.lstat(task_toml_path)
    except FileNotFoundError as err:
        raise FileNotFoundError(
            f"not a Harbor task directory (missing {task_toml_path})"
        ) from err
    return load_toml_file(task_toml_path)


def load_json_object(
    path: str | Path,
    *,
    max_bytes: int = max_metadata_file_bytes,
    label: str | None = None,
    context: str = "json file",
    dir_fd: int | None = None,
) -> dict[str, object]:
    text = read_regular_text(
        path,
        max_bytes=max_bytes,
        label=label,
        context=context,
        dir_fd=dir_fd,
    )
    check_json_nesting_depth(text, label=str(label or path))
    try:
        parsed = cast(object, json.loads(text))
    except RecursionError as err:
        raise ValueError(f"JSON nesting too deep in {label or path}") from err
    match parsed:
        case dict():
            return cast(dict[str, object], parsed)
        case _:
            raise ValueError(f"expected JSON object in {label or path}")
