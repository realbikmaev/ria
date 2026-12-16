import errno
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from ria.core.trust import (
    has_posix_access_acl,
    is_trusted_file_stat,
    open_dir_no_symlinks,
    safe_write_flags,
)

stream_chunk_bytes = 65_536


max_agent_file_bytes = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class agent_release:
    version: str
    digests: dict[str, str]
    binary_digests: dict[str, str] = field(default_factory=dict)
    download_urls: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class pinned_agent_file:
    parent_fd: int
    file_fd: int
    leaf: str
    st_dev: int
    st_ino: int
    st_size: int
    st_mtime_ns: int
    st_ctime_ns: int
    mode: int
    text: str


def is_eloop_error(err: OSError) -> bool:
    return err.errno == errno.ELOOP


def is_invalid_leaf_name(leaf: str) -> bool:
    return not leaf or leaf in {".", ".."} or "/" in leaf


def matches_pinned_stat(
    cur_st: os.stat_result,
    fd_st: os.stat_result,
    active: pinned_agent_file,
) -> bool:
    return (
        stat.S_ISREG(cur_st.st_mode)
        and cur_st.st_dev == active.st_dev
        and cur_st.st_ino == active.st_ino
        and cur_st.st_nlink == 1
        and cur_st.st_uid == os.geteuid()
        and cur_st.st_size == active.st_size
        and cur_st.st_mtime_ns == active.st_mtime_ns
        and cur_st.st_ctime_ns == active.st_ctime_ns
        and fd_st.st_dev == active.st_dev
        and fd_st.st_ino == active.st_ino
        and fd_st.st_nlink == 1
        and fd_st.st_size == active.st_size
        and fd_st.st_mtime_ns == active.st_mtime_ns
        and fd_st.st_ctime_ns == active.st_ctime_ns
    )


def is_safe_replacement_fd(fd: int) -> bool:
    return is_trusted_file_stat(os.fstat(fd), fd=fd) and not has_posix_access_acl(fd)


def is_ascii_digits(token: str) -> bool:
    return token.isascii() and token.isdigit()


def open_pinned_agent_file(
    path: Path, *, max_bytes: int = max_agent_file_bytes
) -> pinned_agent_file:
    if ".." in path.parts:
        raise ValueError(f"agent lockfile path cannot contain '..': {path}")
    leaf = path.name
    if is_invalid_leaf_name(leaf):
        raise ValueError(f"invalid agent lockfile filename: {path}")
    candidate = path if path.is_absolute() else Path.cwd() / path
    parent_fd, _ = open_dir_no_symlinks(
        candidate.parent,
        context="agent lockfile directory",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    file_fd = -1
    try:
        flags = (
            os.O_RDONLY
            | getattr(
                os,
                "O_NOFOLLOW",
                0,
            )
            | getattr(
                os,
                "O_NONBLOCK",
                0,
            )
        )
        try:
            file_fd = os.open(
                leaf,
                flags,
                dir_fd=parent_fd,
            )
        except OSError as err:
            if is_eloop_error(err):
                raise ValueError(f"symlink refused for agent lockfile: {path}") from err
            raise
        st = os.fstat(file_fd)
        if not is_trusted_file_stat(st, fd=file_fd):
            raise ValueError(
                f"agent lockfile must be a trusted regular non-hardlinked file owned by current user: {path}"
            )
        if st.st_size > max_bytes:
            raise ValueError(
                f"agent lockfile exceeds byte cap ({st.st_size} > {max_bytes}): {path}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(file_fd, stream_chunk_bytes)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"agent lockfile exceeded byte cap ({max_bytes}): {path}"
                )
            chunks.append(chunk)
        return pinned_agent_file(
            parent_fd=parent_fd,
            file_fd=file_fd,
            leaf=leaf,
            st_dev=st.st_dev,
            st_ino=st.st_ino,
            st_size=st.st_size,
            st_mtime_ns=st.st_mtime_ns,
            st_ctime_ns=st.st_ctime_ns,
            mode=stat.S_IMODE(st.st_mode),
            text=b"".join(chunks).decode("utf-8"),
        )
    except BaseException:
        if file_fd >= 0:
            os.close(file_fd)
        os.close(parent_fd)
        raise


def close_pinned_agent_file(pinned: pinned_agent_file) -> None:
    try:
        os.close(pinned.file_fd)
    finally:
        os.close(pinned.parent_fd)


@dataclass(frozen=True, slots=True)
class bump_options:
    agent_file: Path
    check_only: bool
    allow_tofu: bool
    allow_downgrade: bool
    allow_repin: bool


def atomic_write_text(
    path: Path,
    text: str,
    *,
    pinned: pinned_agent_file | None = None,
) -> None:
    owned_pinned = pinned is None
    active = open_pinned_agent_file(path) if pinned is None else pinned
    tmp_name = f".bump-agents-{uuid4().hex}"
    tmp_fd = -1
    tmp_created = False
    try:
        safe_mode = active.mode & 0o666
        tmp_fd = os.open(
            tmp_name,
            safe_write_flags,
            0o600,
            dir_fd=active.parent_fd,
        )
        tmp_created = True
        with os.fdopen(
            tmp_fd,
            "w",
            encoding="utf-8",
        ) as handle:
            tmp_fd = -1
            _ = handle.write(text)
            handle.flush()
            tmp_fileno = handle.fileno()
            os.fsync(tmp_fileno)
            os.fchmod(tmp_fileno, safe_mode)
            if not is_safe_replacement_fd(tmp_fileno):
                os.fchmod(tmp_fileno, safe_mode & 0o644)
                if not is_safe_replacement_fd(tmp_fileno):
                    raise ValueError(
                        f"replacement agent lockfile failed custody check: {path}"
                    )
        cur_st = os.stat(
            active.leaf,
            dir_fd=active.parent_fd,
            follow_symlinks=False,
        )
        fd_st = os.fstat(active.file_fd)
        if not matches_pinned_stat(
            cur_st,
            fd_st,
            active,
        ):
            raise ValueError(
                f"agent lockfile changed concurrently before atomic replace: {path}"
            )
        os.replace(
            tmp_name,
            active.leaf,
            src_dir_fd=active.parent_fd,
            dst_dir_fd=active.parent_fd,
        )
        tmp_created = False
        os.fsync(active.parent_fd)
    finally:
        if tmp_fd >= 0:
            os.close(tmp_fd)
        if tmp_created:
            try:
                os.unlink(tmp_name, dir_fd=active.parent_fd)
            except FileNotFoundError:
                pass
        if owned_pinned:
            close_pinned_agent_file(active)
