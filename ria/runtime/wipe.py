import fcntl
import os
import stat
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import (
    Path,
    PurePosixPath,
)

from ria.core.json_toml import validate_task_id
from ria.core.tree_io import group_other_mask
from ria.core.trust import (
    open_dir_checked,
    private_file_mode,
)
from ria.model.task import phase
from ria.runtime.env_custody import (
    assert_normalized_absolute_runtime_paths,
    assert_private_root_owned,
    default_marker_dir,
    is_expected_root_uid,
    is_running_as_root,
)


def collect_unexpected_entries(remaining: list[str], marker_name: str) -> list[str]:
    return [entry for entry in remaining if entry != marker_name]


def is_removable_ria_tmp_file(tmp_st: os.stat_result) -> bool:
    return (
        not stat.S_ISLNK(tmp_st.st_mode)
        and stat.S_ISREG(tmp_st.st_mode)
        and is_expected_root_uid(tmp_st.st_uid)
        and stat.S_IMODE(tmp_st.st_mode) == private_file_mode
        and tmp_st.st_nlink == 1
    )


def is_invalid_marker_stat(marker_st: os.stat_result) -> bool:
    return (
        stat.S_ISLNK(marker_st.st_mode)
        or not stat.S_ISREG(marker_st.st_mode)
        or not is_expected_root_uid(marker_st.st_uid)
        or bool(marker_st.st_mode & group_other_mask)
    )


def has_wipe_custody_mismatch(sub_st: os.stat_result, expected_dev: int) -> bool:
    return sub_st.st_dev != expected_dev or not is_expected_root_uid(sub_st.st_uid)


def remove_root_entry_at(
    parent_fd: int,
    name: str,
    *,
    expected_dev: int,
    expect_dir: bool | None,
    label: str,
) -> None:
    try:
        st = os.stat(
            name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    if not is_expected_root_uid(st.st_uid):
        raise RuntimeError(f"non-root entry refused during /ria wipe: {label}")
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"symlink refused during /ria wipe: {label}")
    if stat.S_ISDIR(st.st_mode):
        if st.st_dev != expected_dev:
            raise RuntimeError(f"mount crossing refused during /ria wipe: {label}")
        if expect_dir is False:
            raise RuntimeError(f"expected regular file during /ria wipe: {label}")
        sub_fd = open_dir_checked(
            name,
            label=label,
            context="ria wipe",
            dir_fd=parent_fd,
        )
        try:
            sub_st = os.fstat(sub_fd)
            if has_wipe_custody_mismatch(sub_st, expected_dev):
                raise RuntimeError(f"custody mismatch inside /ria during wipe: {label}")
            with os.scandir(sub_fd) as scanner:
                child_names = sorted(entry.name for entry in scanner)
            for child_name in child_names:
                remove_root_entry_at(
                    sub_fd,
                    child_name,
                    expected_dev=expected_dev,
                    expect_dir=None,
                    label=f"{label}/{child_name}",
                )
        finally:
            os.close(sub_fd)
        os.rmdir(name, dir_fd=parent_fd)
        return
    if stat.S_ISREG(st.st_mode):
        if expect_dir is True:
            raise RuntimeError(f"expected directory during /ria wipe: {label}")
        os.unlink(name, dir_fd=parent_fd)
        return
    raise RuntimeError(f"special file refused during /ria wipe: {label}")


def is_untrusted_root_dir_stat(dir_st: os.stat_result) -> bool:
    return not stat.S_ISDIR(dir_st.st_mode) or not is_expected_root_uid(dir_st.st_uid)


def is_invalid_ria_src_spec_file(
    spec_file: PurePosixPath,
    src_root: PurePosixPath,
) -> bool:
    return (
        not spec_file.is_absolute()
        or ".." in spec_file.parts
        or spec_file == src_root
        or not spec_file.is_relative_to(src_root)
    )


def matches_expected_config_path(config_path: Path, safe_id: str) -> bool:
    return config_path == default_marker_dir / f"{safe_id}.json"


def is_non_canonical_config_path(config_path: Path) -> bool:
    return config_path.parent != default_marker_dir or not config_path.name.endswith(
        ".json"
    )


def should_skip_agent_wipe(
    run_phase: phase,
    *,
    marker_path: Path | None,
) -> bool:
    return (
        run_phase is not phase.agent
        or not is_running_as_root()
        or marker_path is not None
    )


def wipe_agent_bundle(
    ria_dir_fd: int,
    *,
    expected_dev: int,
    task_id: str,
    marker_name: str,
) -> None:
    remove_root_entry_at(
        ria_dir_fd,
        "src",
        expected_dev=expected_dev,
        expect_dir=True,
        label="/ria/src",
    )
    remove_root_entry_at(
        ria_dir_fd,
        f"{task_id}.json",
        expected_dev=expected_dev,
        expect_dir=False,
        label=f"/ria/{task_id}.json",
    )
    remove_root_entry_at(
        ria_dir_fd,
        "runtime",
        expected_dev=expected_dev,
        expect_dir=True,
        label="/ria/runtime",
    )
    try:
        marker_st = os.stat(
            marker_name,
            dir_fd=ria_dir_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError as err:
        raise RuntimeError(
            f"missing setup marker after agent setup wipe: /ria/{marker_name}"
        ) from err
    if is_invalid_marker_stat(marker_st):
        raise RuntimeError(f"invalid setup marker custody: /ria/{marker_name}")
    for entry in sorted(os.listdir(ria_dir_fd)):
        if not entry.startswith(".ria-tmp-"):
            continue
        tmp_st = os.stat(
            entry,
            dir_fd=ria_dir_fd,
            follow_symlinks=False,
        )
        if is_removable_ria_tmp_file(tmp_st):
            os.unlink(entry, dir_fd=ria_dir_fd)
    remaining = sorted(os.listdir(ria_dir_fd))
    unexpected = collect_unexpected_entries(remaining, marker_name)
    if unexpected:
        raise RuntimeError(
            f"unexpected entries remaining in /ria after agent setup wipe: {', '.join(repr(e) for e in unexpected)}"
        )


@contextmanager
def open_locked_ria_dir_fd(ria_dir: Path) -> Generator[tuple[int, int]]:
    assert_private_root_owned(
        ria_dir,
        expect_dir=True,
        label="ria runtime dir",
    )
    dir_fd = open_dir_checked(
        ria_dir,
        label=str(ria_dir),
        context="ria runtime dir",
    )
    locked = False
    try:
        dir_st = os.fstat(dir_fd)
        if is_untrusted_root_dir_stat(dir_st):
            raise RuntimeError(f"ria runtime dir custody failed: {ria_dir}")
        if dir_st.st_mode & group_other_mask:
            raise RuntimeError(f"ria runtime dir permissions unsafe: {ria_dir}")
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        locked = True
        yield dir_fd, dir_st.st_dev
    finally:
        try:
            if locked:
                fcntl.flock(dir_fd, fcntl.LOCK_UN)
        finally:
            os.close(dir_fd)


def default_marker_for(run_phase: phase) -> Path:
    return default_marker_dir / f".setup.{run_phase}"


def agent_wipe_task_id(
    run_phase: phase,
    config_path: Path,
    task_spec: str,
    *,
    marker_path: Path | None,
) -> str | None:
    if should_skip_agent_wipe(run_phase, marker_path=marker_path):
        return None
    assert_normalized_absolute_runtime_paths(config_path, task_spec)
    raw_task_path, sep, _ = task_spec.rpartition(":")
    spec_file = PurePosixPath(raw_task_path if sep else task_spec)
    ria_posix = PurePosixPath(default_marker_dir.as_posix())
    touches_ria = config_path.is_relative_to(
        default_marker_dir
    ) or spec_file.is_relative_to(ria_posix)
    if is_non_canonical_config_path(config_path):
        if touches_ria:
            raise RuntimeError(
                f"agent setup under {default_marker_dir} requires canonical config path: {config_path}"
            )
        return None
    raw_id = config_path.name.removesuffix(".json")
    try:
        safe_id = validate_task_id(raw_id)
    except ValueError as err:
        if touches_ria:
            raise RuntimeError(
                f"agent setup under {default_marker_dir} has invalid task config id: {config_path}"
            ) from err
        return None
    if not matches_expected_config_path(config_path, safe_id):
        raise RuntimeError(
            f"agent setup under {default_marker_dir} requires canonical config path: {config_path}"
        )
    src_root = ria_posix / "src"
    if is_invalid_ria_src_spec_file(spec_file, src_root):
        raise RuntimeError(
            f"agent setup under {default_marker_dir} requires task source under {src_root}: {task_spec!r}"
        )
    return safe_id
