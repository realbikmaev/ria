import os
import stat
from dataclasses import dataclass
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import (
    Protocol,
    Self,
)

from ria.core.file_io import open_regular_file_checked
from ria.core.terminal import sanitize_terminal_text
from ria.core.trust import (
    copy_chunk_bytes,
    exec_mode,
    file_mode,
    is_trusted_dir_stat,
    open_dir_checked,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
    private_exec_mode,
    private_file_mode,
    safe_write_flags,
)

min_scan_entry_slack = 256


exec_bit_mask = 0o111


group_other_mask = 0o077


write_bit_mask = 0o222


class tree_copy_filter(Protocol):
    def should_skip_dir(self, rel: PurePosixPath) -> bool: ...

    def should_skip_file(
        self,
        name: str,
        rel: PurePosixPath,
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class tree_limits:
    """Resource caps enforced while copying an untrusted directory tree."""

    max_depth: int
    max_files: int
    max_bytes: int
    max_dirs: int


class dir_scanner(Protocol):
    def __iter__(self) -> Self: ...

    def __next__(self) -> os.DirEntry[str]: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class dir_walk_frame:
    fd: int
    dst_fd: int
    scanner: dir_scanner
    rel_prefix: PurePosixPath
    depth: int


def is_foreign_owner(st: os.stat_result, *, require_owner: bool) -> bool:
    return require_owner and st.st_uid != os.geteuid()


def choose_copy_mode(st: os.stat_result, *, preserve_exec: bool) -> int:
    is_private = (st.st_mode & group_other_mask) == 0
    is_exec = preserve_exec and bool(st.st_mode & exec_bit_mask)
    if is_private:
        return private_exec_mode if is_exec else private_file_mode
    return exec_mode if is_exec else file_mode


def copy_regular_file(
    src: str | Path,
    dst: str | Path,
    *,
    remaining_bytes: int,
    label: str,
    context: str,
    preserve_exec: bool = False,
    dir_fd: int | None = None,
    dst_dir_fd: int | None = None,
    allow_hardlinks: bool = False,
    require_trusted: bool = False,
) -> int:
    written = 0
    with open_regular_file_checked(
        src,
        max_bytes=remaining_bytes,
        label=label,
        context=context,
        dir_fd=dir_fd,
        allow_hardlinks=allow_hardlinks,
        require_trusted=require_trusted,
    ) as (reader, st):
        mode = choose_copy_mode(st, preserve_exec=preserve_exec)
        if dst_dir_fd is None:
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            out_fd = os.open(
                dst,
                safe_write_flags,
                mode,
            )
        else:
            out_fd = os.open(
                dst,
                safe_write_flags,
                mode,
                dir_fd=dst_dir_fd,
            )
        try:
            os.fchmod(out_fd, mode)
            with os.fdopen(out_fd, "wb") as writer:
                out_fd = -1
                while chunk := reader.read(copy_chunk_bytes):
                    written += len(chunk)
                    if written > remaining_bytes:
                        raise ValueError(
                            f"{context} exceeds max_bytes limit at: {label}"
                        )
                    _ = writer.write(chunk)
        finally:
            if out_fd >= 0:
                os.close(out_fd)
    return written


def is_skipped_tree_file(
    tree_filter: tree_copy_filter | None,
    name: str,
    entry_rel: PurePosixPath,
) -> bool:
    return tree_filter is not None and tree_filter.should_skip_file(name, entry_rel)


def is_skipped_tree_dir(
    tree_filter: tree_copy_filter | None,
    entry_rel: PurePosixPath,
) -> bool:
    return tree_filter is not None and tree_filter.should_skip_dir(entry_rel)


def open_walk_frame(
    fd: int,
    dst_fd: int,
    rel_prefix: PurePosixPath,
    depth: int,
) -> dir_walk_frame:
    scanner: dir_scanner = os.scandir(fd)
    return dir_walk_frame(
        fd=fd,
        dst_fd=dst_fd,
        scanner=scanner,
        rel_prefix=rel_prefix,
        depth=depth,
    )


def is_untrusted_dir_fd(fd: int, *, require_trusted: bool) -> bool:
    return require_trusted and not is_trusted_dir_stat(os.fstat(fd), fd=fd)


def copy_dir_fd_to_fd_checked(
    root_fd: int,
    dst_root_fd: int,
    *,
    limits: tree_limits,
    context: str,
    rel_root: PurePosixPath | None = None,
    tree_filter: tree_copy_filter | None = None,
    preserve_exec: bool = False,
    require_trusted: bool = False,
) -> None:
    if limits.max_depth < 0:
        raise ValueError(f"{context} exceeds max_depth ({limits.max_depth})")
    if limits.max_dirs < 0:
        raise ValueError(f"{context} exceeds max_dirs ({limits.max_dirs})")
    if is_untrusted_dir_fd(root_fd, require_trusted=require_trusted):
        raise ValueError(f"untrusted {context} directory")

    files_seen = 0
    dirs_seen = 0
    bytes_seen = 0
    entries_seen = 0
    max_entries = (limits.max_files + limits.max_dirs) * 2 + min_scan_entry_slack
    stack: list[dir_walk_frame] = []

    try:
        stack.append(
            open_walk_frame(
                root_fd,
                dst_root_fd,
                rel_root if rel_root is not None else PurePosixPath(),
                0,
            )
        )
        while stack:
            frame = stack[-1]
            entry = next(frame.scanner, None)
            if entry is None:
                finished = stack.pop()
                finished.scanner.close()
                if finished.fd != root_fd:
                    os.close(finished.fd)
                if finished.dst_fd != dst_root_fd:
                    os.close(finished.dst_fd)
                continue

            entries_seen += 1
            if entries_seen > max_entries:
                raise ValueError(
                    f"{context} exceeds directory entry scan cap ({max_entries})"
                )

            name = entry.name
            entry_rel = frame.rel_prefix / name
            rel = entry_rel.as_posix()
            safe_rel = sanitize_terminal_text(rel)
            entry_st = os.stat(
                name,
                dir_fd=frame.fd,
                follow_symlinks=False,
            )

            match stat.S_IFMT(entry_st.st_mode):
                case stat.S_IFLNK:
                    raise ValueError(f"symlink refused in {context}: {safe_rel}")
                case stat.S_IFDIR:
                    if is_skipped_tree_dir(tree_filter, entry_rel):
                        continue
                    next_depth = frame.depth + 1
                    if next_depth > limits.max_depth:
                        raise ValueError(
                            f"{context} exceeds max_depth ({limits.max_depth})"
                        )
                    dirs_seen += 1
                    if dirs_seen > limits.max_dirs:
                        raise ValueError(
                            f"{context} exceeds max_dirs ({limits.max_dirs})"
                        )
                    child_fd = open_dir_checked(
                        name,
                        label=safe_rel,
                        context=context,
                        dir_fd=frame.fd,
                    )
                    if is_untrusted_dir_fd(child_fd, require_trusted=require_trusted):
                        os.close(child_fd)
                        raise ValueError(f"untrusted {context} directory: {safe_rel}")
                    child_dst_fd = -1
                    try:
                        child_dst_fd = open_or_create_dir_checked(
                            name,
                            label=safe_rel,
                            context=context,
                            dir_fd=frame.dst_fd,
                        )
                        child_frame = open_walk_frame(
                            child_fd,
                            child_dst_fd,
                            entry_rel,
                            next_depth,
                        )
                    except BaseException:
                        if child_dst_fd >= 0:
                            os.close(child_dst_fd)
                        os.close(child_fd)
                        raise
                    stack.append(child_frame)
                case stat.S_IFREG:
                    if is_skipped_tree_file(
                        tree_filter,
                        name,
                        entry_rel,
                    ):
                        continue
                    files_seen += 1
                    if files_seen > limits.max_files:
                        raise ValueError(
                            f"{context} exceeds max_files ({limits.max_files})"
                        )
                    src_dir_fd = frame.fd
                    dst_dir_fd = frame.dst_fd
                    copied = copy_regular_file(
                        name,
                        name,
                        remaining_bytes=limits.max_bytes - bytes_seen,
                        label=safe_rel,
                        context=context,
                        preserve_exec=preserve_exec,
                        dir_fd=src_dir_fd,
                        dst_dir_fd=dst_dir_fd,
                        require_trusted=require_trusted,
                    )
                    bytes_seen += copied
                case _:
                    raise ValueError(f"special file refused in {context}: {safe_rel}")
    finally:
        for leftover in stack:
            leftover.scanner.close()
            if leftover.fd != root_fd:
                os.close(leftover.fd)
            if leftover.dst_fd != dst_root_fd:
                os.close(leftover.dst_fd)


def copy_dir_fd_checked(
    root_fd: int,
    dst: Path,
    *,
    limits: tree_limits,
    context: str,
    rel_root: PurePosixPath | None = None,
    tree_filter: tree_copy_filter | None = None,
    preserve_exec: bool = False,
) -> None:
    if limits.max_depth < 0:
        raise ValueError(f"{context} exceeds max_depth ({limits.max_depth})")
    if limits.max_dirs < 0:
        raise ValueError(f"{context} exceeds max_dirs ({limits.max_dirs})")
    dst_root_fd, _ = open_dir_no_symlinks(
        dst,
        context=context,
        allow_create=True,
        create_mode=exec_mode,
    )
    try:
        copy_dir_fd_to_fd_checked(
            root_fd,
            dst_root_fd,
            limits=limits,
            context=context,
            rel_root=rel_root,
            tree_filter=tree_filter,
            preserve_exec=preserve_exec,
        )
    finally:
        os.close(dst_root_fd)


def remove_tree_at_fd(
    parent_fd: int,
    leaf: str,
    *,
    label: str,
    context: str,
    require_owner: bool = True,
) -> None:
    try:
        st = os.stat(
            leaf,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"symlink refused in {context}: {label}")
    if is_foreign_owner(st, require_owner=require_owner):
        raise ValueError(f"foreign-owned entry refused in {context}: {label}")
    if not stat.S_ISDIR(st.st_mode):
        os.unlink(leaf, dir_fd=parent_fd)
        return

    root_fd = open_dir_checked(
        leaf,
        label=label,
        context=context,
        dir_fd=parent_fd,
    )
    root_st = os.fstat(root_fd)
    if is_foreign_owner(root_st, require_owner=require_owner):
        os.close(root_fd)
        raise ValueError(f"foreign-owned directory refused in {context}: {label}")

    stack: list[tuple[int, str, str, list[str] | None]] = [(root_fd, leaf, label, None)]
    try:
        while stack:
            cur_fd, cur_name, cur_label, pending = stack[-1]
            if pending is None:
                with os.scandir(cur_fd) as scanner:
                    pending = [entry.name for entry in scanner]
                stack[-1] = (cur_fd, cur_name, cur_label, pending)
            if not pending:
                _ = stack.pop()
                os.close(cur_fd)
                target_parent = stack[-1][0] if stack else parent_fd
                os.rmdir(cur_name, dir_fd=target_parent)
                continue
            child_name = pending.pop()
            child_label = f"{cur_label}/{child_name}"
            try:
                child_st = os.stat(
                    child_name,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(child_st.st_mode):
                raise ValueError(f"symlink refused in {context}: {child_label}")
            if is_foreign_owner(child_st, require_owner=require_owner):
                raise ValueError(
                    f"foreign-owned entry refused in {context}: {child_label}"
                )
            if stat.S_ISDIR(child_st.st_mode):
                child_fd = open_dir_checked(
                    child_name,
                    label=child_label,
                    context=context,
                    dir_fd=cur_fd,
                )
                child_fd_st = os.fstat(child_fd)
                if is_foreign_owner(child_fd_st, require_owner=require_owner):
                    os.close(child_fd)
                    raise ValueError(
                        f"foreign-owned directory refused in {context}: {child_label}"
                    )
                stack.append((child_fd, child_name, child_label, None))
            else:
                os.unlink(child_name, dir_fd=cur_fd)
    finally:
        for leftover_fd, _, _, _ in stack:
            os.close(leftover_fd)


def copy_tree_checked(
    src: Path,
    dst: Path,
    *,
    limits: tree_limits,
    context: str,
    label_root: Path | None = None,
    tree_filter: tree_copy_filter | None = None,
    preserve_exec: bool = False,
) -> None:
    rel_root = (
        PurePosixPath(src.relative_to(label_root).as_posix())
        if label_root is not None
        else PurePosixPath()
    )
    root_fd = open_dir_checked(
        src,
        label=str(src),
        context=context,
    )
    try:
        copy_dir_fd_checked(
            root_fd,
            dst,
            limits=limits,
            context=context,
            rel_root=rel_root,
            tree_filter=tree_filter,
            preserve_exec=preserve_exec,
        )
    finally:
        os.close(root_fd)
