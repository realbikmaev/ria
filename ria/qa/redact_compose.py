import json
import os
import re
from pathlib import Path
from typing import cast

from ria.core.file_io import (
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.toml_yaml import dump_yaml
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
)
from ria.parse.compose_paths import validate_compose_local_path
from ria.parse.compose_yaml import (
    compose_filenames,
    parse_compose_manifest,
    try_extract_json_compose_body,
)
from ria.qa.leak_scan import (
    bearer_secret_re,
    meets_secret_scan_len,
    placeholder_env_re,
    redacted_placeholder,
    unquote_scalar_literal,
)
from ria.qa.redact_docker import (
    discover_mirror_stage_dirs,
    sanitize_dockerfile_text,
)
from ria.qa.redact_docker_line import (
    is_distinct_scannable_secret,
    is_redactable_arg_value,
)

cmd_flag_shape_re = re.compile(r"^--?[A-Za-z0-9_.-]+$")

secret_cmd_flag_keywords = (
    "key",
    "token",
    "secret",
    "pass",
    "pwd",
    "auth",
    "cred",
    "bearer",
    "cookie",
    "sig",
)

empty_allowed_vars: frozenset[str] = frozenset()

forbidden_compose_qa_keys = frozenset({"env_file", "secrets", "configs"})

command_list_keys = frozenset({"command", "entrypoint"})


def is_services_dict_entry(lower_key: str, value: object) -> bool:
    return lower_key == "services" and isinstance(value, dict)


def is_forbidden_compose_qa_key(lower_key: str) -> bool:
    return lower_key in forbidden_compose_qa_keys


def has_inline_dockerfile(
    raw_inline: object,
    inline_key: object,
) -> bool:
    return raw_inline is not None and inline_key is not None


def record_redacted_secret(
    redacted: list[tuple[str, str]],
    label: str,
    val: str,
    *,
    unescape_compose_dollars: bool = False,
) -> None:
    if meets_secret_scan_len(val):
        redacted.append((label, val))
    if unescape_compose_dollars and "$$" in val:
        unescaped = val.replace("$$", "$")
        if is_distinct_scannable_secret(unescaped, val):
            redacted.append((label, unescaped))


def is_placeholder_or_empty_env(env_v: str) -> bool:
    return not env_v or placeholder_env_re.fullmatch(env_v.strip()) is not None


def redact_compose_environment_value(
    value: object,
    *,
    rel_label: str,
    redacted: list[tuple[str, str]],
) -> bool:
    changed = False
    match value:
        case dict():
            env_dict = cast(dict[str, object], value)
            for env_k, env_v in list(env_dict.items()):
                match env_v:
                    case None | bool():
                        continue
                    case str():
                        if is_placeholder_or_empty_env(env_v):
                            continue
                        record_redacted_secret(
                            redacted,
                            f"{rel_label}.{env_k}",
                            env_v,
                            unescape_compose_dollars=True,
                        )
                        env_dict[env_k] = redacted_placeholder
                        changed = True
                    case int() | float():
                        val_str = str(env_v)
                        if meets_secret_scan_len(val_str):
                            redacted.append((f"{rel_label}.{env_k}", val_str))
                        env_dict[env_k] = redacted_placeholder
                        changed = True
                    case _:
                        raise ValueError(
                            f"{rel_label} has unsupported Compose environment value for {env_k!r}"
                        )
        case list():
            env_list = cast(list[object], value)
            for idx, item in enumerate(env_list):
                match item:
                    case str():
                        if "=" not in item:
                            continue
                    case _:
                        raise ValueError(
                            f"{rel_label} has unsupported non-string Compose environment entry"
                        )
                env_k, env_v = item.split("=", 1)
                if is_redactable_arg_value(env_v):
                    record_redacted_secret(
                        redacted,
                        f"{rel_label}.{env_k.strip()}",
                        env_v,
                        unescape_compose_dollars=True,
                    )
                    unquoted = unquote_scalar_literal(env_v)
                    if unquoted != env_v:
                        record_redacted_secret(
                            redacted,
                            f"{rel_label}.{env_k.strip()}",
                            unquoted,
                            unescape_compose_dollars=True,
                        )
                    env_list[idx] = f"{env_k}={redacted_placeholder}"
                    changed = True
        case None:
            return False
        case _:
            raise ValueError(f"{rel_label} has unsupported Compose environment value")
    return changed


def redact_compose_build_value(
    value: object,
    *,
    stage_dir: Path,
    rel_label: str,
    redacted: list[tuple[str, str]],
    custom_dockerfiles: list[tuple[Path, str, str, bool]],
) -> bool:
    if isinstance(value, str):
        ctx = validate_compose_local_path(
            value,
            filename=rel_label,
            label="build context",
        )
        custom_dockerfiles.append((stage_dir, ctx, "Dockerfile", True))
        return False
    if not isinstance(value, dict):
        raise TypeError(f"{rel_label} build directive must be a path or mapping")
    build_map = cast(dict[str, object], value)
    key_lookup = {str(k).lower(): k for k in build_map}
    raw_ctx = build_map[key_lookup["context"]] if "context" in key_lookup else "."
    if not isinstance(raw_ctx, str):
        raise TypeError(f"{rel_label} build.context must be a string path")
    ctx = validate_compose_local_path(
        raw_ctx,
        filename=rel_label,
        label="build.context",
    )
    raw_df = build_map[key_lookup["dockerfile"]] if "dockerfile" in key_lookup else None
    inline_key = key_lookup.get("dockerfile_inline")
    raw_inline = build_map[inline_key] if inline_key is not None else None
    if raw_df is not None:
        if not isinstance(raw_df, str):
            raise TypeError(f"{rel_label} build.dockerfile must be a string path")
        df_rel = validate_compose_local_path(
            raw_df,
            filename=rel_label,
            label="build.dockerfile",
        )
        custom_dockerfiles.append((stage_dir, ctx, df_rel, True))
    elif raw_inline is None:
        custom_dockerfiles.append((stage_dir, ctx, "Dockerfile", True))

    changed = False
    args_key = key_lookup.get("args")
    raw_args = build_map[args_key] if args_key is not None else None
    if raw_args is not None:
        args_changed = redact_compose_environment_value(
            raw_args,
            rel_label=f"{rel_label}.build.args",
            redacted=redacted,
        )
        changed = changed or args_changed
    if has_inline_dockerfile(raw_inline, inline_key):
        assert inline_key is not None
        if not isinstance(raw_inline, str):
            raise TypeError(f"{rel_label} build.dockerfile_inline must be a string")
        updated_inline, inline_changed = sanitize_dockerfile_text(
            raw_inline,
            rel_label=f"{rel_label}.dockerfile_inline",
            strip_dotenv_copy=True,
            redact_env=True,
            redacted=redacted,
        )
        if inline_changed:
            build_map[inline_key] = updated_inline
            changed = True
    return changed


def redact_compose_service_node(
    node: object,
    *,
    stage_dir: Path,
    rel_label: str,
    redacted: list[tuple[str, str]],
    custom_dockerfiles: list[tuple[Path, str, str, bool]],
) -> bool:
    changed = False
    match node:
        case dict():
            mapping = cast(dict[str, object], node)
            for key, value in list(mapping.items()):
                lower_key = str(key).lower()
                if is_forbidden_compose_qa_key(lower_key):
                    raise ValueError(
                        f"{rel_label} uses forbidden Compose directive {key!r} during QA staging"
                    )
                if lower_key == "environment":
                    if redact_compose_environment_value(
                        value,
                        rel_label=rel_label,
                        redacted=redacted,
                    ):
                        changed = True
                    continue
                if is_command_list_entry(lower_key, value):
                    if redact_command_secret_args(
                        cast(list[object], value),
                        label=f"{rel_label}.{key}",
                        redacted=redacted,
                        unescape_compose_dollars=True,
                    ):
                        changed = True
                    continue
                if lower_key == "build":
                    if redact_compose_build_value(
                        value,
                        stage_dir=stage_dir,
                        rel_label=rel_label,
                        redacted=redacted,
                        custom_dockerfiles=custom_dockerfiles,
                    ):
                        changed = True
                    continue
                if redact_compose_service_node(
                    value,
                    stage_dir=stage_dir,
                    rel_label=rel_label,
                    redacted=redacted,
                    custom_dockerfiles=custom_dockerfiles,
                ):
                    changed = True
        case list():
            for elem in cast(list[object], node):
                if redact_compose_service_node(
                    elem,
                    stage_dir=stage_dir,
                    rel_label=rel_label,
                    redacted=redacted,
                    custom_dockerfiles=custom_dockerfiles,
                ):
                    changed = True
        case _:
            pass
    return changed


def redact_compose_ast_node(
    node: object,
    *,
    stage_dir: Path,
    rel_label: str,
    redacted: list[tuple[str, str]],
    custom_dockerfiles: list[tuple[Path, str, str, bool]],
) -> bool:
    if not isinstance(node, dict):
        return redact_compose_service_node(
            node,
            stage_dir=stage_dir,
            rel_label=rel_label,
            redacted=redacted,
            custom_dockerfiles=custom_dockerfiles,
        )
    changed = False
    root_map = cast(dict[str, object], node)
    for key, value in list(root_map.items()):
        lower_key = str(key).lower()
        if is_forbidden_compose_qa_key(lower_key):
            raise ValueError(
                f"{rel_label} uses forbidden Compose directive {key!r} during QA staging"
            )
        if is_services_dict_entry(lower_key, value):
            for svc_def in cast(dict[object, object], value).values():
                if redact_compose_service_node(
                    svc_def,
                    stage_dir=stage_dir,
                    rel_label=rel_label,
                    redacted=redacted,
                    custom_dockerfiles=custom_dockerfiles,
                ):
                    changed = True
            continue
        if redact_compose_service_node(
            value,
            stage_dir=stage_dir,
            rel_label=rel_label,
            redacted=redacted,
            custom_dockerfiles=custom_dockerfiles,
        ):
            changed = True
    return changed


def is_redactable_bearer_token(secret_tok: str) -> bool:
    return (
        secret_tok != redacted_placeholder
        and placeholder_env_re.fullmatch(secret_tok.strip()) is None
    )


def matches_cmd_flag_shape(token: str) -> bool:
    return cmd_flag_shape_re.fullmatch(token) is not None


def is_secret_cmd_flag(token: str) -> bool:
    if not matches_cmd_flag_shape(token):
        return False
    lowered = token.lower()
    return any(kw in lowered for kw in secret_cmd_flag_keywords)


def has_next_flag_value(
    item: str,
    idx: int,
    cmd: list[object],
) -> bool:
    return is_secret_cmd_flag(item) and idx + 1 < len(cmd)


def is_redactable_flag_assignment(flag: str, raw_val: str) -> bool:
    return (
        is_secret_cmd_flag(flag)
        and bool(raw_val)
        and raw_val != redacted_placeholder
        and placeholder_env_re.fullmatch(raw_val.strip()) is None
    )


def redact_mirror_compose_secrets(
    snapshot_dir: Path,
) -> tuple[list[tuple[str, str]], list[tuple[Path, str, str, bool]]]:
    redacted: list[tuple[str, str]] = []
    custom_dockerfiles: list[tuple[Path, str, str, bool]] = []
    for stage_dir in discover_mirror_stage_dirs(snapshot_dir, verifier_only=False):
        stage_label = stage_dir.relative_to(snapshot_dir).as_posix()
        stage_fd = open_dir_checked(
            stage_dir,
            label=stage_label,
            context="QA mirror",
        )
        try:
            for filename in compose_filenames:
                try:
                    _ = os.stat(
                        filename,
                        dir_fd=stage_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                rel_label = f"{stage_label}/{filename}"
                text = read_regular_text(
                    filename,
                    max_bytes=max_metadata_file_bytes,
                    label=rel_label,
                    context=rel_label,
                    dir_fd=stage_fd,
                )
                parsed = parse_compose_manifest(text, filename=rel_label)
                _ = redact_compose_ast_node(
                    parsed,
                    stage_dir=stage_dir,
                    rel_label=rel_label,
                    redacted=redacted,
                    custom_dockerfiles=custom_dockerfiles,
                )
                rendered = (
                    json.dumps(
                        parsed,
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n"
                    if try_extract_json_compose_body(text) is not None
                    else dump_yaml(parsed, preserve_null=True)
                )
                write_regular_text_pinned(
                    stage_fd,
                    filename,
                    rendered,
                    overwrite=True,
                    label=rel_label,
                    context="QA mirror",
                )
        finally:
            os.close(stage_fd)
    return redacted, custom_dockerfiles


def redact_command_secret_args(
    cmd: list[object],
    *,
    label: str,
    redacted: list[tuple[str, str]],
    unescape_compose_dollars: bool = False,
) -> bool:
    changed = False
    idx = 0
    while idx < len(cmd):
        item = cmd[idx]
        if not isinstance(item, str):
            idx += 1
            continue
        if "=" in item:
            flag, raw_val = item.split("=", 1)
            if is_redactable_flag_assignment(flag, raw_val):
                record_redacted_secret(
                    redacted,
                    f"{label}.{flag}",
                    raw_val,
                    unescape_compose_dollars=unescape_compose_dollars,
                )
                cmd[idx] = f"{flag}={redacted_placeholder}"
                changed = True
                idx += 1
                continue
        if has_next_flag_value(
            item,
            idx,
            cmd,
        ):
            nxt = cmd[idx + 1]
            if is_redactable_str_secret(nxt):
                record_redacted_secret(
                    redacted,
                    f"{label}.{item}",
                    cast(str, nxt),
                    unescape_compose_dollars=unescape_compose_dollars,
                )
                cmd[idx + 1] = redacted_placeholder
                changed = True
                idx += 2
                continue
        bearer_match = bearer_secret_re.search(item)
        if bearer_match is not None:
            secret_tok = bearer_match.group(2)
            if is_redactable_bearer_token(secret_tok):
                record_redacted_secret(
                    redacted,
                    f"{label}.bearer",
                    secret_tok,
                    unescape_compose_dollars=unescape_compose_dollars,
                )
                cmd[idx] = bearer_secret_re.sub(
                    lambda m: f"{m.group(1)}{redacted_placeholder}", item
                )
                changed = True
        idx += 1
    return changed


def is_redactable_str_secret(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value != redacted_placeholder
        and placeholder_env_re.fullmatch(value.strip()) is None
    )


def is_command_list_entry(lower_key: str, value: object) -> bool:
    return lower_key in command_list_keys and isinstance(value, list)
