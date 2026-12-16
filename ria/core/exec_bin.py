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
    open_dir_checked,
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


def open_trusted_exec_leaf(
    seg: str,
    *,
    dir_fd: int,
    hop_label: Path,
    euid: int,
    context: str,
) -> str:
    try:
        fd = os.open(
            seg,
            safe_open_flags,
            dir_fd=dir_fd,
        )
    except OSError as err:
        if is_errno(err, errno.ELOOP):
            raise ValueError(
                f"symlink race detected for {context}: {hop_label}"
            ) from err
        raise
    try:
        st = os.fstat(fd)
        if not is_trusted_exec_file_stat(
            st,
            fd=fd,
            euid=euid,
        ):
            raise ValueError(f"untrusted {context} binary refused: {hop_label}")
        return str(hop_label)
    finally:
        os.close(fd)


def is_dir_symlink_leaf(pending: list[str], target_raw: str) -> bool:
    return not pending and target_raw.endswith("/")


def has_path_control_char(value: str) -> bool:
    return any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in value)


def is_trusted_symlink_stat(st: os.stat_result, *, euid: int) -> bool:
    return stat.S_ISLNK(st.st_mode) and st.st_uid in {0, euid}


def is_trusted_exec_dir(dir_fd: int) -> bool:
    return is_trusted_ancestor_stat(os.fstat(dir_fd), fd=dir_fd)


def step_parent_dir(
    cur_fd: int,
    canonical_parts: list[str],
    *,
    context: str,
) -> int:
    if not canonical_parts:
        return cur_fd
    _ = canonical_parts.pop()
    parent_label = Path("/", *canonical_parts)
    next_fd = open_dir_checked(
        "..",
        label=str(parent_label),
        context=context,
        dir_fd=cur_fd,
    )
    if not is_trusted_exec_dir(next_fd):
        os.close(next_fd)
        raise ValueError(f"untrusted parent directory for {context}: {parent_label}")
    os.close(cur_fd)
    return next_fd


def split_raw_segments(raw_path: str) -> list[str]:
    return [part for part in raw_path.split("/") if part not in {"", "."}]


def is_empty_or_control_path(raw_bin: str) -> bool:
    return not raw_bin or has_path_control_char(raw_bin)


def validate_trusted_executable_path(
    raw_bin: str,
    *,
    context: str = "executable",
) -> str:
    if is_empty_or_control_path(raw_bin):
        raise ValueError(f"invalid {context} path: {raw_bin!r}")
    if raw_bin.endswith("/"):
        raise ValueError(f"{context} path must name a file: {raw_bin!r}")
    candidate = Path(raw_bin)
    if not candidate.is_absolute():
        raise ValueError(f"{context} path must be absolute: {raw_bin!r}")
    if ".." in candidate.parts:
        raise ValueError(f"{context} path cannot contain '..': {raw_bin!r}")

    euid = os.geteuid()
    pending = split_raw_segments(raw_bin)
    if not pending:
        raise ValueError(f"invalid {context} path: {raw_bin!r}")

    cur_fd = open_dir_checked(
        "/",
        label="/",
        context=context,
    )
    canonical_parts: list[str] = []
    hops = 0
    try:
        while pending:
            if not is_trusted_exec_dir(cur_fd):
                cur_label = Path("/", *canonical_parts)
                raise ValueError(f"untrusted directory for {context}: {cur_label}")
            seg = pending.pop(0)
            if seg == "..":
                cur_fd = step_parent_dir(
                    cur_fd,
                    canonical_parts,
                    context=context,
                )
                continue

            hop_label = Path(
                "/",
                *canonical_parts,
                seg,
            )
            try:
                entry_st = os.stat(
                    seg,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError as err:
                raise FileNotFoundError(f"{context} not found: {hop_label}") from err

            if stat.S_ISLNK(entry_st.st_mode):
                if not is_trusted_symlink_stat(entry_st, euid=euid):
                    raise ValueError(f"untrusted symlink for {context}: {hop_label}")
                hops += 1
                if hops > max_exec_symlink_hops:
                    raise ValueError(
                        f"too many symlink hops resolving {context}: {raw_bin!r}"
                    )
                target_raw = os.readlink(seg, dir_fd=cur_fd)
                if has_path_control_char(target_raw):
                    raise ValueError(
                        f"invalid symlink target for {context}: {hop_label}"
                    )
                if is_dir_symlink_leaf(pending, target_raw):
                    raise ValueError(
                        f"{context} symlink target must name a file: {hop_label}"
                    )
                pending = [*split_raw_segments(target_raw), *pending]
                if not pending:
                    raise ValueError(f"invalid {context} path: {raw_bin!r}")
                if target_raw.startswith("/"):
                    root_fd = open_dir_checked(
                        "/",
                        label="/",
                        context=context,
                    )
                    os.close(cur_fd)
                    cur_fd = root_fd
                    canonical_parts = []
                continue

            if pending:
                next_fd = open_dir_checked(
                    seg,
                    label=str(hop_label),
                    context=context,
                    dir_fd=cur_fd,
                )
                if not is_trusted_exec_dir(next_fd):
                    os.close(next_fd)
                    raise ValueError(
                        f"untrusted parent directory for {context}: {hop_label}"
                    )
                os.close(cur_fd)
                cur_fd = next_fd
                canonical_parts.append(seg)
                continue

            if not stat.S_ISREG(entry_st.st_mode):
                raise ValueError(f"untrusted {context} binary refused: {hop_label}")
            return open_trusted_exec_leaf(
                seg,
                dir_fd=cur_fd,
                hop_label=hop_label,
                euid=euid,
                context=context,
            )
    finally:
        os.close(cur_fd)
    raise ValueError(f"invalid {context} path: {raw_bin!r}")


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
