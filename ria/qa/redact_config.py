import json
import os
import stat
from pathlib import Path
from typing import cast

from ria.core.file_io import (
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.json_toml import load_task_toml
from ria.core.toml_yaml import dump_toml
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
)
from ria.qa.leak_scan import (
    max_config_json_depth,
    max_total_config_json_bytes,
    meets_secret_scan_len,
    redacted_placeholder,
)
from ria.qa.redact_compose import (
    is_command_list_entry,
    is_redactable_str_secret,
    redact_command_secret_args,
)
from ria.qa.redact_docker import discover_mirror_stage_dirs

secret_map_keys = frozenset({"env", "headers"})

env_step_args_len = 2


def is_secret_map_key(key: object) -> bool:
    return str(key).lower() in secret_map_keys


def redact_scalar_override_secret(
    raw_val: object,
    *,
    label: str,
    redacted: list[tuple[str, str]],
) -> tuple[object, bool]:
    match raw_val:
        case None | bool():
            return raw_val, False
        case str():
            if not is_redactable_str_secret(raw_val):
                return raw_val, False
            if meets_secret_scan_len(raw_val):
                redacted.append((label, raw_val))
            return redacted_placeholder, True
        case int() | float():
            val_str = str(raw_val)
            if meets_secret_scan_len(val_str):
                redacted.append((label, val_str))
            return redacted_placeholder, True
        case _:
            return raw_val, False


def redact_toml_secret_node(
    node: object,
    path: str,
    redacted: list[tuple[str, str]],
    *,
    in_secret_map: bool = False,
) -> bool:
    changed = False
    match node:
        case dict():
            mapping = cast(dict[str, object], node)
            for key, value in list(mapping.items()):
                child_path = f"{path}.{key}" if path else str(key)
                if in_secret_map:
                    if isinstance(value, (dict, list)):
                        if redact_toml_secret_node(
                            cast(object, value),
                            child_path,
                            redacted,
                            in_secret_map=True,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            value,
                            label=child_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            mapping[key] = new_val
                            changed = True
                    continue
                if is_secret_map_key(key):
                    if isinstance(value, (dict, list)):
                        if redact_toml_secret_node(
                            cast(object, value),
                            child_path,
                            redacted,
                            in_secret_map=True,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            value,
                            label=child_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            mapping[key] = new_val
                            changed = True
                    continue
                if redact_toml_secret_node(
                    value,
                    child_path,
                    redacted,
                    in_secret_map=False,
                ):
                    changed = True
        case list():
            items = cast(list[object], node)
            for idx, elem in enumerate(items):
                elem_path = f"{path}[{idx}]"
                if in_secret_map:
                    if isinstance(elem, (dict, list)):
                        if redact_toml_secret_node(
                            cast(object, elem),
                            elem_path,
                            redacted,
                            in_secret_map=True,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            elem,
                            label=elem_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            items[idx] = new_val
                            changed = True
                elif redact_toml_secret_node(
                    elem,
                    elem_path,
                    redacted,
                    in_secret_map=False,
                ):
                    changed = True
        case _:
            pass
    return changed


def exceeds_metadata_bytes(rendered: str) -> bool:
    return len(rendered.encode("utf-8")) > max_metadata_file_bytes


def is_env_step_pair(args_list: list[object]) -> bool:
    return len(args_list) == env_step_args_len and isinstance(args_list[0], str)


def is_image_env_step_mapping(
    mapping: dict[str, object],
    *,
    in_image_secret: bool,
) -> bool:
    return (
        in_image_secret
        and mapping.get("kind") == "env"
        and isinstance(mapping.get("args"), list)
    )


def redact_config_override_node(
    node: object,
    *,
    path: str,
    redacted: list[tuple[str, str]],
    in_secret_map: bool = False,
    in_image_secret: bool = False,
) -> bool:
    changed = False
    match node:
        case dict():
            mapping = cast(dict[str, object], node)
            if is_image_env_step_mapping(mapping, in_image_secret=in_image_secret):
                args_list = cast(list[object], mapping["args"])
                if is_env_step_pair(args_list):
                    env_key = cast(str, args_list[0])
                    if env_key != "PATH":
                        new_val, val_changed = redact_scalar_override_secret(
                            args_list[1],
                            label=f"{path}.{env_key}",
                            redacted=redacted,
                        )
                        if val_changed:
                            args_list[1] = new_val
                            changed = True
            for key, value in list(mapping.items()):
                child_path = f"{path}.{key}"
                if in_secret_map:
                    if isinstance(value, (dict, list)):
                        if redact_config_override_node(
                            cast(object, value),
                            path=child_path,
                            redacted=redacted,
                            in_secret_map=True,
                            in_image_secret=in_image_secret,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            value,
                            label=child_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            mapping[key] = new_val
                            changed = True
                    continue
                lower_key = str(key).lower()
                if is_secret_map_key(lower_key):
                    if isinstance(value, (dict, list)):
                        if redact_config_override_node(
                            cast(object, value),
                            path=child_path,
                            redacted=redacted,
                            in_secret_map=True,
                            in_image_secret=in_image_secret,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            value,
                            label=child_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            mapping[key] = new_val
                            changed = True
                    continue
                if is_command_list_entry(lower_key, value):
                    if redact_command_secret_args(
                        cast(list[object], value),
                        label=child_path,
                        redacted=redacted,
                    ):
                        changed = True
                    continue
                next_img_secret = in_image_secret or lower_key in {
                    "verifier",
                    "sidecars",
                }
                if redact_config_override_node(
                    value,
                    path=child_path,
                    redacted=redacted,
                    in_secret_map=False,
                    in_image_secret=next_img_secret,
                ):
                    changed = True
        case list():
            items = cast(list[object], node)
            for idx, elem in enumerate(items):
                elem_path = f"{path}[{idx}]"
                if in_secret_map:
                    if isinstance(elem, (dict, list)):
                        if redact_config_override_node(
                            cast(object, elem),
                            path=elem_path,
                            redacted=redacted,
                            in_secret_map=True,
                            in_image_secret=in_image_secret,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            elem,
                            label=elem_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            items[idx] = new_val
                            changed = True
                elif redact_config_override_node(
                    elem,
                    path=elem_path,
                    redacted=redacted,
                    in_secret_map=False,
                    in_image_secret=in_image_secret,
                ):
                    changed = True
        case _:
            pass
    return changed


def is_command_path_list_entry(parts: list[str], value: object) -> bool:
    return ("command" in parts or "entrypoint" in parts) and isinstance(value, list)


def redact_config_overrides_dict(
    overrides: dict[str, object],
    *,
    rel_label: str,
    redacted: list[tuple[str, str]],
) -> bool:
    changed = False
    for key, value in list(overrides.items()):
        child_path = f"{rel_label}.overrides.{key}"
        parts = [part.lower() for part in key.split(".")]
        has_secret_key = "env" in parts or "headers" in parts
        if has_secret_key:
            if isinstance(value, (dict, list)):
                if redact_config_override_node(
                    cast(object, value),
                    path=child_path,
                    redacted=redacted,
                    in_secret_map=True,
                    in_image_secret=True,
                ):
                    changed = True
            else:
                new_val, val_changed = redact_scalar_override_secret(
                    value,
                    label=child_path,
                    redacted=redacted,
                )
                if val_changed:
                    overrides[key] = new_val
                    changed = True
            continue
        if is_command_path_list_entry(parts, value):
            if redact_command_secret_args(
                cast(list[object], value),
                label=child_path,
                redacted=redacted,
            ):
                changed = True
            continue
        in_img_secret = "verifier" in parts or "sidecars" in parts
        if redact_config_override_node(
            value,
            path=child_path,
            redacted=redacted,
            in_secret_map=False,
            in_image_secret=in_img_secret,
        ):
            changed = True
    return changed


def is_overrides_dict_entry(lower_top: str, top_val: object) -> bool:
    return lower_top == "overrides" and isinstance(top_val, dict)


def check_json_nesting_depth(
    node: object,
    *,
    max_depth: int,
    label: str,
) -> None:
    stack: list[tuple[object, int]] = [(node, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"{label} exceeds JSON nesting cap ({max_depth})")
        match cur:
            case dict():
                for val in cast(dict[object, object], cur).values():
                    if isinstance(val, (dict, list)):
                        stack.append((cast(object, val), depth + 1))
            case list():
                for item in cast(list[object], cur):
                    if isinstance(item, (dict, list)):
                        stack.append((cast(object, item), depth + 1))
            case _:
                pass


def redact_mirror_task_toml_secrets(snapshot_dir: Path) -> list[tuple[str, str]]:
    snap_fd = open_dir_checked(
        snapshot_dir,
        label=str(snapshot_dir),
        context="QA mirror",
    )
    try:
        try:
            toml_st = os.stat(
                "task.toml",
                dir_fd=snap_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return []
        if not stat.S_ISREG(toml_st.st_mode):
            return []
        data = load_task_toml(snapshot_dir)
        redacted: list[tuple[str, str]] = []
        _ = redact_toml_secret_node(
            data,
            "",
            redacted,
        )
        write_regular_text_pinned(
            snap_fd,
            "task.toml",
            dump_toml(data),
            overwrite=True,
            label=str(snapshot_dir / "task.toml"),
            context="QA mirror",
        )
        return redacted
    finally:
        os.close(snap_fd)


def redact_mirror_config_json_secrets(snapshot_dir: Path) -> list[tuple[str, str]]:
    redacted: list[tuple[str, str]] = []
    total_json_bytes = 0
    for stage_dir in discover_mirror_stage_dirs(snapshot_dir, verifier_only=False):
        stage_label = stage_dir.relative_to(snapshot_dir).as_posix()
        stage_fd = open_dir_checked(
            stage_dir,
            label=stage_label,
            context="QA mirror",
        )
        try:
            try:
                ria_st = os.stat(
                    "ria",
                    dir_fd=stage_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(ria_st.st_mode):
                raise ValueError(f"symlink refused in QA mirror: {stage_label}/ria")
            if not stat.S_ISDIR(ria_st.st_mode):
                continue
            ria_fd = open_dir_checked(
                "ria",
                label=f"{stage_label}/ria",
                context="QA mirror",
                dir_fd=stage_fd,
            )
            try:
                with os.scandir(ria_fd) as scanner:
                    names = sorted(entry.name for entry in scanner)
                for name in names:
                    if not name.lower().endswith(".json"):
                        continue
                    rel_label = f"{stage_label}/ria/{name}"
                    entry_st = os.stat(
                        name,
                        dir_fd=ria_fd,
                        follow_symlinks=False,
                    )
                    if stat.S_ISLNK(entry_st.st_mode):
                        raise ValueError(f"symlink refused in QA mirror: {rel_label}")
                    if not stat.S_ISREG(entry_st.st_mode):
                        continue
                    text = read_regular_text(
                        name,
                        max_bytes=max_metadata_file_bytes,
                        label=rel_label,
                        context="config json",
                        dir_fd=ria_fd,
                    )
                    total_json_bytes += len(text.encode("utf-8"))
                    if total_json_bytes > max_total_config_json_bytes:
                        raise ValueError(
                            f"QA config json scan exceeds cumulative byte cap ({max_total_config_json_bytes}): {rel_label}"
                        )
                    try:
                        parsed = cast(object, json.loads(text))
                    except RecursionError as err:
                        raise ValueError(
                            f"{rel_label} exceeds JSON nesting cap ({max_config_json_depth})"
                        ) from err
                    check_json_nesting_depth(
                        parsed,
                        max_depth=max_config_json_depth,
                        label=rel_label,
                    )
                    if not isinstance(parsed, dict):
                        continue
                    parsed_map = cast(dict[str, object], parsed)
                    file_changed = False
                    for top_key, top_val in list(parsed_map.items()):
                        lower_top = str(top_key).lower()
                        if is_overrides_dict_entry(lower_top, top_val):
                            if redact_config_overrides_dict(
                                cast(dict[str, object], top_val),
                                rel_label=rel_label,
                                redacted=redacted,
                            ):
                                file_changed = True
                            continue
                        if is_secret_map_key(lower_top):
                            if isinstance(top_val, (dict, list)):
                                if redact_config_override_node(
                                    cast(object, top_val),
                                    path=f"{rel_label}.{top_key}",
                                    redacted=redacted,
                                    in_secret_map=True,
                                    in_image_secret=True,
                                ):
                                    file_changed = True
                            else:
                                new_val, val_changed = redact_scalar_override_secret(
                                    top_val,
                                    label=f"{rel_label}.{top_key}",
                                    redacted=redacted,
                                )
                                if val_changed:
                                    parsed_map[top_key] = new_val
                                    file_changed = True
                            continue
                        top_img_secret = lower_top in {"verifier", "sidecars"}
                        if redact_config_override_node(
                            top_val,
                            path=f"{rel_label}.{top_key}",
                            redacted=redacted,
                            in_secret_map=False,
                            in_image_secret=top_img_secret,
                        ):
                            file_changed = True
                    if file_changed:
                        rendered = (
                            json.dumps(
                                parsed_map,
                                indent=2,
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        if exceeds_metadata_bytes(rendered):
                            rendered = (
                                json.dumps(
                                    parsed_map,
                                    separators=(",", ":"),
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        if exceeds_metadata_bytes(rendered):
                            raise ValueError(
                                f"sanitized config json exceeds byte cap ({max_metadata_file_bytes}): {rel_label}"
                            )
                        write_regular_text_pinned(
                            ria_fd,
                            name,
                            rendered,
                            overwrite=True,
                            label=rel_label,
                            context="QA mirror",
                        )
            finally:
                os.close(ria_fd)
        finally:
            os.close(stage_fd)
    return redacted
