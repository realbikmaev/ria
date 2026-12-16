import errno
import os
import secrets
import stat
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from ria.core.trust import (
    copy_chunk_bytes,
    exec_mode,
    file_mode,
    is_errno,
    is_symlink_stat,
    is_trusted_file_stat,
    max_metadata_file_bytes,
    open_dir_no_symlinks,
    safe_open_flags,
    safe_write_flags,
)


def read_bounded_text(
    reader: BinaryIO,
    *,
    max_bytes: int,
    label: str,
    context: str,
) -> str:
    chunks: list[bytes] = []
    total = 0
    while chunk := reader.read(copy_chunk_bytes):
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"{context} exceeds max_bytes limit at: {label}")
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8")


def is_untrusted_required_file(
    st: os.stat_result,
    *,
    fd: int,
    require_trusted: bool,
) -> bool:
    return require_trusted and not is_trusted_file_stat(st, fd=fd)


def is_disallowed_hardlink(st: os.stat_result, *, allow_hardlinks: bool) -> bool:
    return not allow_hardlinks and st.st_nlink > 1


def write_regular_bytes_pinned(
    parent_fd: int,
    leaf: str,
    data: bytes,
    *,
    mode: int = file_mode,
    overwrite: bool = False,
    label: str,
    context: str,
) -> None:
    if not overwrite:
        try:
            fd = os.open(
                leaf,
                safe_write_flags,
                mode,
                dir_fd=parent_fd,
            )
        except OSError as err:
            if is_errno(err, errno.ELOOP):
                raise ValueError(f"symlink refused in {context}: {label}") from err
            if is_errno(err, errno.EEXIST):
                try:
                    st = os.stat(
                        leaf,
                        dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                except OSError:
                    st = None
                if is_symlink_stat(st):
                    raise ValueError(f"symlink refused in {context}: {label}") from err
            raise
        try:
            os.fchmod(fd, mode)
            with os.fdopen(fd, "wb") as writer:
                fd = -1
                _ = writer.write(data)
        finally:
            if fd >= 0:
                os.close(fd)
        return

    try:
        existing_st = os.stat(
            leaf,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        existing_st = None
    if existing_st is not None:
        if stat.S_ISLNK(existing_st.st_mode):
            raise ValueError(f"symlink refused in {context}: {label}")
        if not stat.S_ISREG(existing_st.st_mode):
            raise ValueError(f"special file refused in {context}: {label}")

    tmp_name = f".ria-tmp-{secrets.token_hex(8)}"
    fd = os.open(
        tmp_name,
        safe_write_flags,
        mode,
        dir_fd=parent_fd,
    )
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as writer:
            fd = -1
            _ = writer.write(data)
        os.replace(
            tmp_name,
            leaf,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp_name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass
        raise


def write_regular_text_pinned(
    parent_fd: int,
    leaf: str,
    text: str,
    *,
    mode: int = file_mode,
    overwrite: bool = False,
    label: str,
    context: str,
) -> None:
    write_regular_bytes_pinned(
        parent_fd,
        leaf,
        text.encode("utf-8"),
        mode=mode,
        overwrite=overwrite,
        label=label,
        context=context,
    )


def read_regular_text(
    path: str | Path,
    *,
    max_bytes: int = max_metadata_file_bytes,
    label: str | None = None,
    context: str = "file",
    dir_fd: int | None = None,
    allow_hardlinks: bool = False,
    require_trusted: bool = False,
) -> str:
    display = label if label is not None else str(path)
    with open_regular_file_checked(
        path,
        max_bytes=max_bytes,
        label=display,
        context=context,
        dir_fd=dir_fd,
        allow_hardlinks=allow_hardlinks,
        require_trusted=require_trusted,
    ) as (reader, _):
        return read_bounded_text(
            reader,
            max_bytes=max_bytes,
            label=display,
            context=context,
        )


@contextmanager
def open_regular_file_checked(
    path: str | Path,
    *,
    max_bytes: int,
    label: str,
    context: str,
    dir_fd: int | None = None,
    allow_hardlinks: bool = False,
    require_trusted: bool = False,
) -> Generator[tuple[BinaryIO, os.stat_result]]:
    try:
        fd = os.open(
            path,
            safe_open_flags,
            dir_fd=dir_fd,
        )
    except OSError as err:
        if is_errno(err, errno.ELOOP):
            raise ValueError(f"symlink refused in {context}: {label}") from err
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"special file refused in {context}: {label}")
        if is_disallowed_hardlink(st, allow_hardlinks=allow_hardlinks):
            raise ValueError(f"hardlink refused in {context}: {label}")
        if is_untrusted_required_file(
            st,
            fd=fd,
            require_trusted=require_trusted,
        ):
            raise ValueError(f"untrusted {context} file: {label}")
        if st.st_size > max_bytes:
            raise ValueError(f"{context} exceeds max_bytes limit at: {label}")
        with os.fdopen(fd, "rb") as reader:
            fd = -1
            yield reader, st
    finally:
        if fd >= 0:
            os.close(fd)


def write_executable(
    path: Path,
    text: str,
    *,
    mode: int = exec_mode,
    dir_fd: int | None = None,
    overwrite: bool = False,
) -> None:
    if dir_fd is not None:
        write_regular_text_pinned(
            dir_fd,
            path.name,
            text,
            mode=mode,
            overwrite=overwrite,
            label=str(path),
            context="executable",
        )
        return
    parent_fd, _ = open_dir_no_symlinks(
        path.parent,
        context="executable",
        allow_create=True,
    )
    try:
        write_regular_text_pinned(
            parent_fd,
            path.name,
            text,
            mode=mode,
            overwrite=overwrite,
            label=str(path),
            context="executable",
        )
    finally:
        os.close(parent_fd)
