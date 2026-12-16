import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ria.core.file_io import (
    open_regular_file_checked,
    read_bounded_text,
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.json_toml import check_json_nesting_depth
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
    private_dir_mode,
    private_file_mode,
)
from ria.parse.network import has_control_chars
from ria.run.config import agent_preset
from ria.run.config_privacy import is_trusted_config_file_stat

agy_oauth_agent_import = "ria_agy:AntigravityOAuthCli"
agy_oauth_env_keys = frozenset({"AGY_OAUTH_TOKEN_PATH", "AGY_FORCE_OAUTH"})
agy_oauth_conflict_keys = frozenset(
    {
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AGY_ADC_AUTH",
        "AGY_LLM_GATEWAY_URL",
        "AGY_LLM_GATEWAY_API_KEY",
        "AGY_LLM_GATEWAY_KEY",
    }
)
agy_oauth_truthy_values = frozenset({"1", "true"})
agy_oauth_falsy_values = frozenset({"0", "false", ""})


def has_oauth_tokens(*, has_access: bool, has_refresh: bool) -> bool:
    return has_access or has_refresh


def has_group_or_world_perms(file_st: os.stat_result) -> bool:
    return bool(stat.S_IMODE(file_st.st_mode) & 0o077)


def is_invalid_token_path(candidate: Path) -> bool:
    return (
        ".." in candidate.parts or not candidate.name or candidate.name in {".", ".."}
    )


def validate_agy_oauth_token_file(candidate: Path) -> Path:
    if is_invalid_token_path(candidate):
        raise ValueError(f"invalid agy consumer OAuth token path: {candidate}")
    missing_hint = "on macOS run `AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 agy` to sign in and write a portable consumer OAuth token file"
    try:
        parent_fd, canonical_parent = open_dir_no_symlinks(
            candidate.parent,
            context="agy oauth token",
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=True,
        )
    except FileNotFoundError as err:
        raise ValueError(
            f"agy consumer OAuth token file not found at {candidate}; {missing_hint}"
        ) from err
    token_label = canonical_parent / candidate.name
    try:
        try:
            with open_regular_file_checked(
                candidate.name,
                max_bytes=max_metadata_file_bytes,
                label=str(token_label),
                context="agy oauth token",
                dir_fd=parent_fd,
            ) as (reader, file_st):
                if not is_trusted_config_file_stat(file_st, fd=reader.fileno()):
                    raise ValueError(
                        f"untrusted agy consumer OAuth token file refused: {token_label}"
                    )
                if has_group_or_world_perms(file_st):
                    raise ValueError(
                        f"agy consumer OAuth token file must not be group/world accessible (chmod 600): {token_label}"
                    )
                raw_text = read_bounded_text(
                    reader,
                    max_bytes=max_metadata_file_bytes,
                    label=str(token_label),
                    context="agy oauth token",
                )
        except FileNotFoundError as err:
            raise ValueError(
                f"agy consumer OAuth token file not found at {token_label}; {missing_hint}"
            ) from err
    finally:
        os.close(parent_fd)

    check_json_nesting_depth(raw_text, label=str(token_label))
    try:
        payload = cast(object, json.loads(raw_text))
    except json.JSONDecodeError, UnicodeDecodeError:
        raise ValueError(
            f"invalid agy consumer OAuth token file at {token_label}: expected valid JSON; {missing_hint}"
        ) from None
    match payload:
        case dict():
            data = cast(dict[str, object], payload)
        case _:
            raise ValueError(
                f"invalid agy consumer OAuth token file at {token_label}: expected JSON object; {missing_hint}"
            )
    auth_method = data.get("auth_method")
    if auth_method != "consumer":
        raise ValueError(
            f"invalid agy consumer OAuth token file at {token_label}: expected auth_method 'consumer'; {missing_hint}"
        )
    raw_token = data.get("token")
    match raw_token:
        case dict():
            token_obj = cast(dict[str, object], raw_token)
        case _:
            raise ValueError(
                f"invalid agy consumer OAuth token file at {token_label}: missing token object; {missing_hint}"
            )
    access_tok = token_obj.get("access_token")
    refresh_tok = token_obj.get("refresh_token")
    has_access = isinstance(access_tok, str) and bool(access_tok.strip())
    has_refresh = isinstance(refresh_tok, str) and bool(refresh_tok.strip())
    if not has_oauth_tokens(has_access=has_access, has_refresh=has_refresh):
        raise ValueError(
            f"invalid agy consumer OAuth token file at {token_label}: token missing access_token or refresh_token; {missing_hint}"
        )
    return token_label


def is_invalid_token_path_str(raw_path_val: str) -> bool:
    return has_control_chars(raw_path_val) or ".." in Path(raw_path_val).parts


def is_nonempty_str(val: str | None) -> bool:
    return val is not None and bool(val.strip())


def is_agy_oauth_requested(raw_path_val: str, *, force_enabled: bool) -> bool:
    return bool(raw_path_val) or force_enabled


def stage_agy_oauth_adapter(
    harbor_cwd: Path, *, adapter_path: Path | None = None
) -> Path:
    agent_dir = (
        adapter_path.parent
        if adapter_path is not None
        else Path(__file__).resolve().parents[1] / "agent"
    )
    agy_src_path = adapter_path if adapter_path is not None else agent_dir / "agy.py"
    shell_src_path = agent_dir / "agy_shell.py"
    adapter_src = read_regular_text(
        agy_src_path,
        max_bytes=max_metadata_file_bytes,
        context="agy oauth adapter",
        allow_hardlinks=True,
    )
    shell_src = read_regular_text(
        shell_src_path,
        max_bytes=max_metadata_file_bytes,
        context="agy oauth adapter",
        allow_hardlinks=True,
    )
    adapter_dir = harbor_cwd / "agy_adapter"
    dir_fd, canonical_dir = open_dir_no_symlinks(
        adapter_dir,
        context="agy oauth adapter",
        allow_create=True,
        create_mode=private_dir_mode,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        os.fchmod(dir_fd, private_dir_mode)
        pkg_fd = open_or_create_dir_checked(
            "ria_agy",
            label=str(canonical_dir / "ria_agy"),
            context="agy oauth adapter",
            dir_fd=dir_fd,
        )
        try:
            os.fchmod(pkg_fd, private_dir_mode)
            write_regular_text_pinned(
                pkg_fd,
                "__init__.py",
                "from .agy import __getattr__ as __getattr__\n",
                mode=private_file_mode,
                overwrite=False,
                label=str(canonical_dir / "ria_agy" / "__init__.py"),
                context="agy oauth adapter",
            )
            write_regular_text_pinned(
                pkg_fd,
                "agy_shell.py",
                shell_src,
                mode=private_file_mode,
                overwrite=False,
                label=str(canonical_dir / "ria_agy" / "agy_shell.py"),
                context="agy oauth adapter",
            )
            write_regular_text_pinned(
                pkg_fd,
                "agy.py",
                adapter_src,
                mode=private_file_mode,
                overwrite=False,
                label=str(canonical_dir / "ria_agy" / "agy.py"),
                context="agy oauth adapter",
            )
        finally:
            os.close(pkg_fd)
    finally:
        os.close(dir_fd)
    return canonical_dir


def resolve_agy_oauth_token_if_enabled(
    preset: agent_preset,
    *,
    expanded_shared: Mapping[str, str],
    expanded_preset: Mapping[str, str],
) -> Path | None:
    for shared_key in sorted(agy_oauth_env_keys):
        if shared_key in expanded_shared:
            raise ValueError(
                f"{shared_key!r} must be set under [agent.<preset>].env, not shared [env]"
            )
    if preset.agent != "antigravity-cli":
        return None
    raw_path_val = expanded_preset.get("AGY_OAUTH_TOKEN_PATH", "").strip()
    raw_force = expanded_preset.get("AGY_FORCE_OAUTH")
    force_enabled = False
    if raw_force is not None:
        lower_force = raw_force.strip().lower()
        if lower_force in agy_oauth_truthy_values:
            force_enabled = True
        elif lower_force in agy_oauth_falsy_values:
            force_enabled = False
        else:
            raise ValueError(
                "AGY_FORCE_OAUTH must be a boolean value (1/true or 0/false)"
            )
    if not is_agy_oauth_requested(raw_path_val, force_enabled=force_enabled):
        return None
    for env_map in (expanded_preset, expanded_shared):
        for key in sorted(agy_oauth_conflict_keys):
            val = env_map.get(key)
            if is_nonempty_str(val):
                raise ValueError(
                    f"antigravity-cli consumer OAuth conflicts with {key!r}; remove {key!r} or disable AGY_FORCE_OAUTH/AGY_OAUTH_TOKEN_PATH"
                )
    if raw_path_val:
        if is_invalid_token_path_str(raw_path_val):
            raise ValueError(f"invalid AGY_OAUTH_TOKEN_PATH: {raw_path_val!r}")
        candidate = Path(raw_path_val).expanduser()
    else:
        candidate = (
            Path.home() / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
        )
    return validate_agy_oauth_token_file(candidate)
