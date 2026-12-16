import os
import stat
from dataclasses import dataclass
from pathlib import (
    Path,
    PurePosixPath,
)

from ria.core.dotenv import is_env_secret_filename
from ria.core.tree_io import (
    copy_dir_fd_checked,
    copy_tree_checked,
    tree_copy_filter,
    tree_limits,
)

max_task_tree_depth = 32

max_task_tree_files = 10_000

max_task_tree_dirs = 2_000

max_task_tree_bytes = 256 * 1024 * 1024

qa_mirror_rel_dir = PurePosixPath("environment") / "task"


@dataclass(frozen=True, slots=True)
class qa_tree_filter:
    skip_env_files: bool = False
    skip_qa_mirror_dirs: bool = False

    def should_skip_dir(self, rel: PurePosixPath) -> bool:
        return self.skip_qa_mirror_dirs and is_skipped_qa_mirror_dir(rel)

    def should_skip_file(
        self,
        name: str,
        rel: PurePosixPath,
    ) -> bool:
        _ = rel
        return self.skip_env_files and is_env_secret_filename(name)


def is_regular_dir_stat(st: os.stat_result) -> bool:
    return not stat.S_ISLNK(st.st_mode) and stat.S_ISDIR(st.st_mode)


def copy_task_tree_safe(
    src: Path,
    dst: Path,
    *,
    skip_env_files: bool = False,
    tree_filter: tree_copy_filter | None = None,
    max_depth: int = max_task_tree_depth,
    max_files: int = max_task_tree_files,
    max_dirs: int = max_task_tree_dirs,
    max_bytes: int = max_task_tree_bytes,
) -> None:
    """Copy a task directory without following symlinks, hardlinks, or special files."""
    src_st = os.lstat(src)
    if not is_regular_dir_stat(src_st):
        raise ValueError(f"task source must be a regular directory: {src}")
    active_filter = (
        tree_filter
        if tree_filter is not None
        else (qa_tree_filter(skip_env_files=True) if skip_env_files else None)
    )
    copy_tree_checked(
        src,
        dst,
        limits=tree_limits(
            max_depth=max_depth,
            max_files=max_files,
            max_dirs=max_dirs,
            max_bytes=max_bytes,
        ),
        context="task tree",
        tree_filter=active_filter,
        preserve_exec=True,
    )


def is_skipped_qa_mirror_dir(rel: PurePosixPath) -> bool:
    return rel == qa_mirror_rel_dir or any(
        is_env_secret_filename(part) for part in rel.parts
    )


def copy_task_tree_from_fd(
    src_fd: int,
    dst: Path,
    *,
    skip_env_files: bool = False,
    tree_filter: tree_copy_filter | None = None,
    max_depth: int = max_task_tree_depth,
    max_files: int = max_task_tree_files,
    max_dirs: int = max_task_tree_dirs,
    max_bytes: int = max_task_tree_bytes,
) -> None:
    """Copy a task directory from an already-pinned directory fd without following symlinks."""
    active_filter = (
        tree_filter
        if tree_filter is not None
        else (qa_tree_filter(skip_env_files=True) if skip_env_files else None)
    )
    copy_dir_fd_checked(
        src_fd,
        dst,
        limits=tree_limits(
            max_depth=max_depth,
            max_files=max_files,
            max_dirs=max_dirs,
            max_bytes=max_bytes,
        ),
        context="task tree",
        tree_filter=active_filter,
        preserve_exec=True,
    )
