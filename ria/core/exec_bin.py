import errno
import os
import shutil
import stat
from collections.abc import Mapping
from pathlib import Path

from ria.core.trust import (
    has_posix_access_acl,
    has_unsafe_write_mode,
    is_errno,
    is_trusted_ancestor_stat,
    open_dir_no_symlinks,
    safe_open_flags,
)

max_exec_symlink_hops = 16
exec_bit_mask = 0o111
ascii_space = 32
ascii_del = 127
minimal_tool_env_names = frozenset(
    {
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "COLORTERM",
        "NO_COLOR",
        "FORCE_COLOR",
        "LANG",
        "TZ",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
    }
)
minimal_tool_env_prefixes = ("LC_", "XDG_")


def is_trusted_exec_file_stat(
    st: os.stat_result,
    *,
    fd: int,
    euid: int,
) -> bool:
    return (
        stat.S_ISREG(st.st_mode)
        and bool(st.st_mode & exec_bit_mask)
        and st.st_uid in {0, euid}
        and not has_unsafe_write_mode(st, fd=fd)
        and not has_posix_access_acl(fd)
    )


def has_path_control_char(value: str) -> bool:
    return any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in value)


def is_trusted_symlink_stat(st: os.stat_result, *, euid: int) -> bool:
    return stat.S_ISLNK(st.st_mode) and st.st_uid in {0, euid}


def is_trusted_exec_parent(parent_fd: int) -> bool:
    return is_trusted_ancestor_stat(os.fstat(parent_fd), fd=parent_fd)


def is_invalid_exec_leaf(name: str) -> bool:
    return not name or name in {".", ".."} or "/" in name


def is_empty_or_control_path(raw_bin: str) -> bool:
    return not raw_bin or has_path_control_char(raw_bin)


def validate_trusted_executable_path(
    raw_bin: str,
    *,
    context: str = "executable",
) -> str:
    if is_empty_or_control_path(raw_bin):
        raise ValueError(f"invalid {context} path: {raw_bin!r}")
    candidate = Path(raw_bin)
    if not candidate.is_absolute():
        raise ValueError(f"{context} path must be absolute: {raw_bin!r}")
    if ".." in candidate.parts:
        raise ValueError(f"{context} path cannot contain '..': {raw_bin!r}")

    euid = os.geteuid()
    current = candidate
    for _ in range(max_exec_symlink_hops + 1):
        leaf = current.name
        if is_invalid_exec_leaf(leaf):
            raise ValueError(f"invalid {context} path: {current}")
        parent_fd, canonical_parent = open_dir_no_symlinks(
            current.parent,
            context=context,
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=False,
        )
        try:
            if not is_trusted_exec_parent(parent_fd):
                raise ValueError(
                    f"untrusted parent directory for {context}: {canonical_parent}"
                )
            full_label = canonical_parent / leaf
            try:
                entry_st = os.stat(
                    leaf,
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError as err:
                raise FileNotFoundError(f"{context} not found: {full_label}") from err
            if stat.S_ISLNK(entry_st.st_mode):
                if not is_trusted_symlink_stat(entry_st, euid=euid):
                    raise ValueError(f"untrusted symlink for {context}: {full_label}")
                target_raw = os.readlink(leaf, dir_fd=parent_fd)
                if has_path_control_char(target_raw):
                    raise ValueError(
                        f"invalid symlink target for {context}: {full_label}"
                    )
                target_path = Path(target_raw)
                joined = (
                    target_path
                    if target_path.is_absolute()
                    else (canonical_parent / target_path)
                )
                current = Path(os.path.normpath(str(joined)))
                continue
            try:
                fd = os.open(
                    leaf,
                    safe_open_flags,
                    dir_fd=parent_fd,
                )
            except OSError as err:
                if is_errno(err, errno.ELOOP):
                    raise ValueError(
                        f"symlink race detected for {context}: {full_label}"
                    ) from err
                raise
            try:
                st = os.fstat(fd)
                if not is_trusted_exec_file_stat(
                    st,
                    fd=fd,
                    euid=euid,
                ):
                    raise ValueError(
                        f"untrusted {context} binary refused: {full_label}"
                    )
                return str(full_label)
            finally:
                os.close(fd)
        finally:
            os.close(parent_fd)
    raise ValueError(f"too many symlink hops resolving {context}: {raw_bin!r}")


def is_safe_path_entry(entry: str) -> bool:
    return (
        bool(entry)
        and entry.startswith("/")
        and not has_path_control_char(entry)
        and ".." not in Path(entry).parts
    )


def sanitize_path_env(raw_path: str | None) -> str:
    if not raw_path:
        return ""
    clean = [entry for entry in raw_path.split(os.pathsep) if is_safe_path_entry(entry)]
    return os.pathsep.join(clean)


def is_minimal_tool_env_key(key: str) -> bool:
    return key in minimal_tool_env_names or key.startswith(minimal_tool_env_prefixes)


def resolve_trusted_executable(
    name: str,
    *,
    path_env: str | None = None,
    context: str = "executable",
) -> str | None:
    clean_path = sanitize_path_env(
        path_env if path_env is not None else os.environ.get("PATH")
    )
    if not clean_path:
        return None
    found = shutil.which(name, path=clean_path)
    if found is None:
        return None
    return validate_trusted_executable_path(found, context=context)


def build_minimal_tool_env(
    host_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    source = os.environ if host_env is None else host_env
    result = {
        key: value for key, value in source.items() if is_minimal_tool_env_key(key)
    }
    clean_path = sanitize_path_env(source.get("PATH"))
    if clean_path:
        result["PATH"] = clean_path
    return result
