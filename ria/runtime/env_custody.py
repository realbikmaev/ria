import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

from ria.core.tree_io import group_other_mask
from ria.core.trust import (
    is_trusted_ancestor_stat,
    open_dir_checked,
    open_dir_no_symlinks,
    safe_dir_open_flags,
)
from ria.model.harbor import harbor
from ria.model.task import task
from ria.parse.env_policy import (
    dangerous_env_names,
    dangerous_env_prefixes,
)
from ria.policy.bundle import apply_harbor_overrides
from ria.policy.loader import resolve_task_class

default_marker_dir = Path("/ria")

default_safe_path = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

min_non_system_uid = 1000

nobody_uid = 65534

dot_path_parts = frozenset({"", "."})


def is_under_blocked_roots(canonical: Path, blocked: Sequence[Path]) -> bool:
    return any(canonical == root or canonical.is_relative_to(root) for root in blocked)


def has_group_or_world_write(st: os.stat_result) -> bool:
    return bool(st.st_mode & (stat.S_IWOTH | stat.S_IWGRP))


def is_owned_by_root_or(st: os.stat_result, euid: int) -> bool:
    return st.st_uid in {0, euid}


def is_noop_path_part(part: str) -> bool:
    return part in dot_path_parts


def is_invalid_absolute_path(raw_path: Path) -> bool:
    return not raw_path.is_absolute() or ".." in raw_path.parts


def resolve_trusted_dir_path(
    raw_path: Path,
    *,
    euid: int,
    context: str,
) -> Path | None:
    if is_invalid_absolute_path(raw_path):
        return None
    cur = Path("/")
    for part in raw_path.parts[1:]:
        if is_noop_path_part(part):
            continue
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError:
            return None
        if stat.S_ISLNK(st.st_mode):
            if not is_owned_by_root_or(st, euid):
                return None
            break
        if not stat.S_ISDIR(st.st_mode):
            return None
        try:
            step_fd = os.open(cur, safe_dir_open_flags)
        except OSError:
            return None
        try:
            if not is_trusted_ancestor_stat(
                os.fstat(step_fd),
                expected_uid=euid,
                fd=step_fd,
            ):
                return None
        finally:
            os.close(step_fd)
    try:
        resolved = raw_path.resolve(strict=True)
    except OSError, RuntimeError:
        return None
    try:
        dir_fd, canonical = open_dir_no_symlinks(
            resolved,
            context=context,
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=False,
            expected_uid=euid,
        )
    except ValueError, OSError:
        return None
    try:
        st = os.fstat(dir_fd)
        if not stat.S_ISDIR(st.st_mode):
            return None
        if has_group_or_world_write(st):
            return None
        if not is_owned_by_root_or(st, euid):
            return None
        return canonical
    finally:
        os.close(dir_fd)


def is_absolute_entry_str(entry: str) -> bool:
    return bool(entry) and entry.startswith("/")


def resolve_trusted_path_entry(
    entry: str,
    *,
    blocked: Sequence[Path],
    euid: int,
) -> str | None:
    if not is_absolute_entry_str(entry):
        return None
    canonical = resolve_trusted_dir_path(
        Path(entry),
        euid=euid,
        context="PATH entry",
    )
    if canonical is None:
        return None
    if is_under_blocked_roots(canonical, blocked):
        return None
    return canonical.as_posix()


def is_trusted_sys_path_entry(
    entry: str,
    *,
    blocked: Sequence[Path],
    euid: int,
) -> bool:
    if not is_absolute_entry_str(entry):
        return False
    raw_path = Path(entry)
    if ".." in raw_path.parts:
        return False
    if raw_path.is_dir():
        canonical = resolve_trusted_dir_path(
            raw_path,
            euid=euid,
            context="sys.path entry",
        )
        if canonical is None:
            return False
        return not is_under_blocked_roots(canonical, blocked)
    canonical_parent = resolve_trusted_dir_path(
        raw_path.parent,
        euid=euid,
        context="sys.path entry",
    )
    if canonical_parent is None:
        return False
    candidate = canonical_parent / raw_path.name
    return not is_under_blocked_roots(candidate, blocked)


def collect_trusted_sys_path(
    entries: Sequence[str],
    *,
    blocked: Sequence[Path],
    euid: int,
) -> list[str]:
    return [
        entry
        for entry in entries
        if is_trusted_sys_path_entry(
            entry,
            blocked=blocked,
            euid=euid,
        )
    ]


def is_dangerous_env_key(key: str) -> bool:
    return key.startswith(dangerous_env_prefixes) or key in dangerous_env_names


def path_exists_or_symlink(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def should_check_config_ria_parent(
    config_path: Path,
    checked_roots: list[Path],
) -> bool:
    return config_path.parent.name == "ria" and config_path.parent not in checked_roots


def should_check_default_ria_root(config_path: Path) -> bool:
    return (
        default_marker_dir.exists()
        or default_marker_dir.is_symlink()
        or config_path.is_relative_to(default_marker_dir)
    )


def is_invalid_absolute_spec_str(spec_str: str) -> bool:
    return not spec_str.startswith("/") or ".." in spec_str.split("/")


def is_unexpected_non_reg(st: os.stat_result, *, expect_dir: bool) -> bool:
    return not expect_dir and not stat.S_ISREG(st.st_mode)


def is_unexpected_non_dir(st: os.stat_result, *, expect_dir: bool) -> bool:
    return expect_dir and not stat.S_ISDIR(st.st_mode)


def assert_no_symlink_components(
    path: Path,
    *,
    label: str,
    must_exist: bool = False,
) -> None:
    if path.is_symlink():
        raise RuntimeError(f"{label} cannot be a symlink: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise RuntimeError(f"{label} cannot traverse symlink component: {parent}")
    try:
        fd = open_dir_checked(
            path,
            label=str(path),
            context=label,
        )
    except FileNotFoundError:
        if must_exist:
            raise
        return
    except ValueError as err:
        raise RuntimeError(str(err)) from err
    os.close(fd)


def sanitize_env(blocked_roots: Sequence[Path] = ()) -> None:
    for key in list(os.environ):
        if is_dangerous_env_key(key):
            _ = os.environ.pop(key, None)
    os.environ["PYTHONSAFEPATH"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"

    blocked = [root.resolve() for root in blocked_roots]
    euid = os.geteuid()
    sys.path[:] = collect_trusted_sys_path(
        sys.path,
        blocked=blocked,
        euid=euid,
    )

    raw_path = os.environ.get("PATH", "")
    clean_entries: list[str] = []
    if raw_path:
        for entry in raw_path.split(os.pathsep):
            resolved_entry = resolve_trusted_path_entry(
                entry,
                blocked=blocked,
                euid=euid,
            )
            if resolved_entry is not None:
                clean_entries.append(resolved_entry)
    os.environ["PATH"] = (
        os.pathsep.join(clean_entries) if clean_entries else default_safe_path
    )


def load_task_and_spec(task_spec: str, config_path: Path) -> tuple[task, harbor]:
    task_cls = resolve_task_class(task_spec)
    item, overrides = task_cls.load_config_with_overrides(config_path)
    spec = item.build()
    if overrides:
        spec = apply_harbor_overrides(spec, overrides)
    return item, spec


def is_running_as_root() -> bool:
    return os.geteuid() == 0


def assert_ria_runtime_custody(config_path: Path, task_spec: str) -> None:
    if not is_running_as_root():
        return
    assert_normalized_absolute_runtime_paths(config_path, task_spec)
    assert_private_root_owned(
        config_path,
        expect_dir=False,
        label="task config",
    )
    checked_roots: list[Path] = []
    if should_check_default_ria_root(config_path):
        checked_roots.append(default_marker_dir)
    if should_check_config_ria_parent(config_path, checked_roots):
        checked_roots.append(config_path.parent)
    for ria_root in checked_roots:
        assert_private_root_owned(
            ria_root,
            expect_dir=True,
            label="ria runtime dir",
        )
        ria_src = ria_root / "src"
        if path_exists_or_symlink(ria_src):
            assert_private_root_owned(
                ria_src,
                expect_dir=True,
                label="ria src dir",
            )
    raw_task_path, sep, _ = task_spec.rpartition(":")
    task_file = Path(raw_task_path if sep else task_spec)
    for ria_root in checked_roots:
        if task_file.is_relative_to(ria_root):
            assert_private_root_owned(
                task_file,
                expect_dir=False,
                label="task source",
            )
            cur = task_file.parent
            while cur != ria_root and cur.is_relative_to(ria_root):
                assert_private_root_owned(
                    cur,
                    expect_dir=True,
                    label="task source dir",
                )
                init_py = cur / "__init__.py"
                if path_exists_or_symlink(init_py):
                    assert_private_root_owned(
                        init_py,
                        expect_dir=False,
                        label="task package init",
                    )
                cur = cur.parent
            break


def assert_normalized_absolute_runtime_paths(config_path: Path, task_spec: str) -> None:
    if is_invalid_absolute_path(config_path):
        raise RuntimeError(
            f"task config path must be an absolute normalized path: {config_path}"
        )
    raw_task_path, sep, _ = task_spec.rpartition(":")
    spec_str = raw_task_path if sep else task_spec
    if is_invalid_absolute_spec_str(spec_str):
        raise RuntimeError(
            f"task spec path must be an absolute normalized path: {task_spec!r}"
        )


def is_expected_root_uid(uid: int) -> bool:
    return uid == 0


def assert_private_root_owned(
    path: Path,
    *,
    expect_dir: bool,
    label: str,
) -> None:
    if path.is_symlink():
        raise RuntimeError(f"{label} cannot be a symlink: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise RuntimeError(f"{label} cannot traverse symlink component: {parent}")
    try:
        st = os.lstat(path)
    except FileNotFoundError as err:
        raise RuntimeError(f"{label} not found: {path}") from err
    if is_unexpected_non_dir(st, expect_dir=expect_dir):
        raise RuntimeError(f"{label} must be a directory: {path}")
    if is_unexpected_non_reg(st, expect_dir=expect_dir):
        raise RuntimeError(f"{label} must be a regular file: {path}")
    if not is_expected_root_uid(st.st_uid):
        raise RuntimeError(f"{label} must be owned by root: {path}")
    if st.st_mode & group_other_mask:
        raise RuntimeError(
            f"{label} must not be group/world accessible (got {oct(stat.S_IMODE(st.st_mode))}): {path}"
        )
