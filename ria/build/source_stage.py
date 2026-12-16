import inspect
import os
from dataclasses import dataclass
from pathlib import (
    Path,
    PurePosixPath,
)

from ria.core.dotenv import is_env_secret_filename
from ria.core.file_io import (
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.tree_io import (
    copy_dir_fd_to_fd_checked,
    copy_regular_file,
)
from ria.core.trust import (
    exec_mode,
    is_trusted_dir_stat,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
)
from ria.model.task import task
from ria.policy.bundle import source_copy_limits
from ria.policy.loader import (
    is_invalid_leaf_path,
    read_verified_python_file,
    verified_package_root_for,
)

task_source_ignored_dirs = frozenset(
    {"__pycache__", ".git", ".venv", "test", "tests", "job", "tasks", "dist", "build"}
)

task_source_ignored_files = frozenset({".DS_Store", "solve.sh"})


@dataclass(frozen=True, slots=True)
class task_source:
    """Located task module or package source and its container `--task` spec."""

    path: Path
    is_package: bool
    container_spec: str


@dataclass(frozen=True, slots=True)
class task_source_tree_filter:
    excluded_solve_rel: PurePosixPath | None = None

    def should_skip_dir(self, rel: PurePosixPath) -> bool:
        return is_ignored_task_source_dir(rel)

    def should_skip_file(
        self,
        name: str,
        rel: PurePosixPath,
    ) -> bool:
        if is_ignored_task_source_file(name):
            return True
        return self.excluded_solve_rel is not None and rel == self.excluded_solve_rel


@dataclass(frozen=True, slots=True)
class env_secret_tree_filter:
    def should_skip_dir(self, rel: PurePosixPath) -> bool:
        return is_env_secret_dir(rel)

    def should_skip_file(
        self,
        name: str,
        rel: PurePosixPath,
    ) -> bool:
        _ = rel
        return is_env_secret_filename(name)


def should_skip_excluded_solve(
    solve_path: Path | None,
    source: task_source,
) -> bool:
    return solve_path is None or not source.is_package


def resolve_task_source(task_cls: type[task]) -> task_source:
    """Locate a task class's source file/package and its container `--task` spec."""
    source_file = inspect.getsourcefile(task_cls)
    if source_file is None:
        raise ValueError(f"cannot locate source file for {task_cls.__name__}")
    raw = Path(source_file)
    parent_fd, canonical_parent = open_dir_no_symlinks(
        raw.parent,
        context="task source",
        allow_create=False,
        require_trusted_ancestors=False,
        require_trusted_target=False,
    )
    try:
        canonical_file = canonical_parent / raw.name
        _, file_st = read_verified_python_file(
            parent_fd,
            raw.name,
            expected_uid=None,
            label=str(canonical_file),
        )
        euid = os.geteuid()
        expected_uid = file_st.st_uid if euid == 0 else euid
        if not is_trusted_dir_stat(
            os.fstat(parent_fd),
            expected_uid=expected_uid,
            fd=parent_fd,
        ):
            raise ValueError(f"untrusted task source directory: {canonical_parent}")
    finally:
        os.close(parent_fd)

    check_fd, _ = open_dir_no_symlinks(
        canonical_parent,
        context="task source",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
        expected_uid=expected_uid,
    )
    os.close(check_fd)

    pkg_root = verified_package_root_for(canonical_parent, expected_uid=expected_uid)
    if pkg_root is not None:
        rel_file = canonical_file.relative_to(pkg_root.parent).as_posix()
        return task_source(
            pkg_root,
            True,
            f"/ria/src/{rel_file}:{task_cls.__name__}",
        )
    return task_source(
        canonical_file,
        False,
        f"/ria/src/{canonical_file.name}:{task_cls.__name__}",
    )


def resolve_excluded_solve_rel_path(
    solve_path: Path | None, source: task_source
) -> PurePosixPath | None:
    if should_skip_excluded_solve(solve_path, source):
        return None
    assert solve_path is not None
    if is_invalid_leaf_path(solve_path):
        return None
    try:
        parent_fd, canonical_parent = open_dir_no_symlinks(
            solve_path.parent,
            context="solve script",
            allow_create=False,
        )
    except FileNotFoundError:
        return None
    os.close(parent_fd)
    canonical_solve = canonical_parent / solve_path.name
    if not canonical_solve.is_relative_to(source.path):
        return None
    return PurePosixPath(canonical_solve.relative_to(source.path).as_posix())


def copy_venv_files(
    venv_dir: Path,
    dst_dir: Path,
    *,
    dst_fd: int | None = None,
) -> None:
    venv_fd, canonical_venv = open_dir_no_symlinks(
        venv_dir,
        context="venv",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    owned_dst_fd = -1
    try:
        for req_name in ("pyproject.toml", "uv.lock"):
            try:
                _ = os.stat(
                    req_name,
                    dir_fd=venv_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError as err:
                raise FileNotFoundError(
                    f"venv {req_name} not found: {canonical_venv / req_name}"
                ) from err
        if dst_fd is None:
            owned_dst_fd, _ = open_dir_no_symlinks(
                dst_dir,
                context="venv",
                allow_create=True,
            )
            target_fd = owned_dst_fd
        else:
            target_fd = dst_fd
        for req_name in ("pyproject.toml", "uv.lock"):
            _ = copy_regular_file(
                req_name,
                req_name,
                remaining_bytes=source_copy_limits.max_bytes,
                label=str(canonical_venv / req_name),
                context=f"venv {req_name}",
                dir_fd=venv_fd,
                dst_dir_fd=target_fd,
                require_trusted=True,
            )
    finally:
        if owned_dst_fd >= 0:
            os.close(owned_dst_fd)
        os.close(venv_fd)


def copy_task_source(
    source: task_source,
    *,
    ria_src_dir: Path,
    ria_src_fd: int | None = None,
    excluded_solve_rel: PurePosixPath | None = None,
) -> None:
    owned_dst_fd = -1
    try:
        if ria_src_fd is None:
            owned_dst_fd, _ = open_dir_no_symlinks(
                ria_src_dir,
                context="task source",
                allow_create=True,
            )
            dst_fd = owned_dst_fd
        else:
            dst_fd = ria_src_fd
        if source.is_package:
            src_fd, _ = open_dir_no_symlinks(
                source.path,
                context="task source",
                allow_create=False,
                require_trusted_ancestors=True,
                require_trusted_target=True,
            )
            try:
                pkg_dst_fd = open_or_create_dir_checked(
                    source.path.name,
                    label=str(ria_src_dir / source.path.name),
                    context="task source",
                    dir_fd=dst_fd,
                )
                try:
                    copy_dir_fd_to_fd_checked(
                        src_fd,
                        pkg_dst_fd,
                        limits=source_copy_limits,
                        context="task source",
                        tree_filter=task_source_tree_filter(
                            excluded_solve_rel=excluded_solve_rel
                        ),
                        preserve_exec=True,
                        require_trusted=True,
                    )
                finally:
                    os.close(pkg_dst_fd)
            finally:
                os.close(src_fd)
        else:
            src_parent_fd, _ = open_dir_no_symlinks(
                source.path.parent,
                context="task source",
                allow_create=False,
                require_trusted_ancestors=True,
                require_trusted_target=True,
            )
            try:
                _ = copy_regular_file(
                    source.path.name,
                    source.path.name,
                    remaining_bytes=source_copy_limits.max_bytes,
                    label=source.path.name,
                    context="task source",
                    preserve_exec=True,
                    dir_fd=src_parent_fd,
                    dst_dir_fd=dst_fd,
                    require_trusted=True,
                )
            finally:
                os.close(src_parent_fd)
    finally:
        if owned_dst_fd >= 0:
            os.close(owned_dst_fd)


def copy_optional_solve_script(
    task_dir: Path,
    solve: Path | None,
    *,
    task_dir_fd: int | None = None,
) -> None:
    if solve is None:
        return
    if is_invalid_leaf_path(solve):
        raise ValueError(f"invalid solve script path: {solve}")
    try:
        solve_parent_fd, canonical_parent = open_dir_no_symlinks(
            solve.parent,
            context="solve script",
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=True,
        )
    except FileNotFoundError as err:
        raise FileNotFoundError(f"solve script not found: {solve}") from err
    try:
        canonical_solve = canonical_parent / solve.name
        try:
            content = read_regular_text(
                solve.name,
                max_bytes=source_copy_limits.max_bytes,
                label=str(canonical_solve),
                context="solve script",
                dir_fd=solve_parent_fd,
                require_trusted=True,
            )
        except FileNotFoundError as err:
            raise FileNotFoundError(f"solve script not found: {solve}") from err
    finally:
        os.close(solve_parent_fd)

    owned_task_fd = -1
    try:
        if task_dir_fd is None:
            owned_task_fd, _ = open_dir_no_symlinks(
                task_dir,
                context="solve script",
                allow_create=True,
            )
            base_fd = owned_task_fd
        else:
            base_fd = task_dir_fd
        sol_fd = open_or_create_dir_checked(
            "solution",
            label=str(task_dir / "solution"),
            context="solve script",
            dir_fd=base_fd,
        )
        try:
            write_regular_text_pinned(
                sol_fd,
                "solve.sh",
                content,
                mode=exec_mode,
                overwrite=False,
                label=str(task_dir / "solution" / "solve.sh"),
                context="solve script",
            )
        finally:
            os.close(sol_fd)
    finally:
        if owned_task_fd >= 0:
            os.close(owned_task_fd)


def is_ignored_task_source_file(name: str) -> bool:
    return (
        name in task_source_ignored_files
        or name.endswith(".pyc")
        or is_env_secret_filename(name)
    )


def is_ignored_task_source_dir(rel: PurePosixPath) -> bool:
    return any(
        part in task_source_ignored_dirs or is_env_secret_filename(part)
        for part in rel.parts
    )


def is_env_secret_dir(rel: PurePosixPath) -> bool:
    return any(is_env_secret_filename(part) for part in rel.parts)
