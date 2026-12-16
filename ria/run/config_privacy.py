import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path

from ria.core.file_io import (
    open_regular_file_checked,
    read_bounded_text,
)
from ria.core.trust import (
    has_posix_access_acl,
    has_unsafe_write_mode,
    max_metadata_file_bytes,
)

pure_env_ref_re = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
non_secret_env_keys = frozenset(
    {
        "AGY_FORCE_OAUTH",
        "AGY_OAUTH_TOKEN_PATH",
        "AGY_ADC_AUTH",
        "AGY_CLI_DISABLE_AUTO_UPDATE",
        "GOOGLE_APPLICATION_CREDENTIALS",
    }
)
non_secret_key_suffixes = (
    "_URL",
    "_HOST",
    "_ENDPOINT",
    "_MODEL",
    "_MODELS",
    "_DIR",
    "_PATH",
    "_FILE",
    "_REGION",
    "_LOCATION",
    "_PROJECT",
)
secret_key_fragments = (
    "TOKEN",
    "SECRET",
    "KEY",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
    "BEARER",
    "PRIVATE",
    "SIGNING",
)
secret_value_prefixes = (
    "sk-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "AKIA",
    "AIza",
    "xoxb-",
    "xoxp-",
    "Bearer ",
    "Basic ",
)
private_perm_mask = 0o077


def is_untrusted_private_config(*, require_private: bool, is_private: bool) -> bool:
    return require_private and not is_private


def is_private_file_stat(
    st: os.stat_result,
    *,
    fd: int | None = None,
) -> bool:
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_nlink == 1
        and st.st_uid == os.geteuid()
        and not has_unsafe_write_mode(st, fd=fd)
        and (stat.S_IMODE(st.st_mode) & private_perm_mask) == 0
        and not has_posix_access_acl(fd)
    )


def has_secret_value_prefix(value: str) -> bool:
    cleaned = value.strip()
    return cleaned.startswith(secret_value_prefixes)


def is_secret_bearing_key(key: str) -> bool:
    upper = key.upper()
    if upper in non_secret_env_keys:
        return False
    if upper.endswith(non_secret_key_suffixes):
        return False
    return any(frag in upper for frag in secret_key_fragments)


def is_pure_env_reference(value: str) -> bool:
    return pure_env_ref_re.fullmatch(value.strip()) is not None


def is_non_literal_env_value(cleaned: str) -> bool:
    return not cleaned or is_pure_env_reference(cleaned)


def is_literal_secret_entry(key: str, value: str) -> bool:
    cleaned = value.strip()
    if is_non_literal_env_value(cleaned):
        return False
    return is_secret_bearing_key(key) or has_secret_value_prefix(cleaned)


def is_trusted_config_file_stat(st: os.stat_result, *, fd: int | None = None) -> bool:
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_nlink == 1
        and not has_unsafe_write_mode(st, fd=fd)
        and st.st_uid == os.geteuid()
    )


def is_trusted_config_dir_stat(st: os.stat_result, *, fd: int | None = None) -> bool:
    return (
        stat.S_ISDIR(st.st_mode)
        and not has_unsafe_write_mode(st, fd=fd)
        and st.st_uid == os.geteuid()
    )


def read_trusted_config_with_privacy_at_fd(
    dir_fd: int,
    directory: Path,
    filename: str,
    *,
    context: str,
    require_private: bool = False,
) -> tuple[str, bool] | None:
    if not is_trusted_config_dir_stat(os.fstat(dir_fd), fd=dir_fd):
        raise ValueError(f"untrusted config directory refused: {directory}")
    label = str(directory / filename)
    try:
        with open_regular_file_checked(
            filename,
            max_bytes=max_metadata_file_bytes,
            label=label,
            context=context,
            dir_fd=dir_fd,
        ) as (reader, file_st):
            fileno = reader.fileno()
            if not is_trusted_config_file_stat(file_st, fd=fileno):
                raise ValueError(f"untrusted config file refused: {label}")
            is_private = is_private_file_stat(file_st, fd=fileno)
            if is_untrusted_private_config(
                require_private=require_private,
                is_private=is_private,
            ):
                raise ValueError(
                    f"{context} file must not be group/world accessible (chmod 600): {label}"
                )
            text = read_bounded_text(
                reader,
                max_bytes=max_metadata_file_bytes,
                label=label,
                context=context,
            )
            return text, is_private
    except FileNotFoundError:
        return None


def find_literal_secret_env_key(
    shared_env: Mapping[str, str],
    preset_envs: tuple[Mapping[str, str], ...],
) -> str | None:
    for env_map in (shared_env, *preset_envs):
        for key, value in env_map.items():
            if is_literal_secret_entry(key, value):
                return key
    return None
