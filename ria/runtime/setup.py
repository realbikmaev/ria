import grp
import math
import os
import pwd
import socket
import stat
import time
from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import cast

from ria.core.tree_io import write_bit_mask
from ria.core.trust import (
    open_dir_checked,
    private_file_mode,
)
from ria.model.container import sidecar
from ria.model.task import phase
from ria.parse.stage_rules import (
    paths_overlap,
    validate_agent_user,
    validate_stage_workdir,
)
from ria.runtime.env_custody import (
    assert_no_symlink_components,
    assert_normalized_absolute_runtime_paths,
    assert_ria_runtime_custody,
    default_marker_dir,
    is_running_as_root,
    load_task_and_spec,
    min_non_system_uid,
    nobody_uid,
    sanitize_env,
)
from ria.runtime.reward_io import (
    clear_verifier_reward_dir_if_present,
    default_reward,
    write_text_atomic,
)
from ria.runtime.wipe import (
    agent_wipe_task_id,
    default_marker_for,
    open_locked_ria_dir_fd,
    wipe_agent_bundle,
)

sidecar_probe_host = "127.0.0.1"

sidecar_probe_connect_sec = 0.5

sidecar_probe_poll_sec = 0.2


def is_skipped_inode(
    st: os.stat_result,
    skipped_ids: frozenset[tuple[int, int]],
) -> bool:
    return (st.st_dev, st.st_ino) in skipped_ids


def chown_dir_fd(
    dir_fd: int,
    uid: int,
    gid: int,
    *,
    skipped_ids: frozenset[tuple[int, int]],
    label: str,
) -> None:
    with os.scandir(dir_fd) as scanner:
        names = sorted(entry.name for entry in scanner)
    for name in names:
        entry_label = f"{label}/{name}"
        st = os.stat(
            name,
            dir_fd=dir_fd,
            follow_symlinks=False,
        )
        if is_skipped_inode(st, skipped_ids):
            continue
        if stat.S_ISLNK(st.st_mode):
            os.chown(
                name,
                uid,
                gid,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            continue
        if stat.S_ISDIR(st.st_mode):
            child_fd = open_dir_checked(
                name,
                label=entry_label,
                context="agent workdir chown",
                dir_fd=dir_fd,
            )
            try:
                child_st = os.fstat(child_fd)
                if is_skipped_inode(child_st, skipped_ids):
                    continue
                os.fchown(
                    child_fd,
                    uid,
                    gid,
                )
                chown_dir_fd(
                    child_fd,
                    uid,
                    gid,
                    skipped_ids=skipped_ids,
                    label=entry_label,
                )
            finally:
                os.close(child_fd)
            continue
        if stat.S_ISREG(st.st_mode):
            if st.st_nlink > 1:
                raise RuntimeError(
                    f"hardlinked regular file refused during chown: {entry_label}"
                )
            flags = (
                os.O_RDONLY
                | os.O_NOFOLLOW
                | getattr(
                    os,
                    "O_NONBLOCK",
                    0,
                )
            )
            file_fd = os.open(
                name,
                flags,
                dir_fd=dir_fd,
            )
            try:
                file_st = os.fstat(file_fd)
                if not stat.S_ISREG(file_st.st_mode):
                    raise RuntimeError(
                        f"non-regular file refused during chown: {entry_label}"
                    )
                if file_st.st_nlink > 1:
                    raise RuntimeError(
                        f"hardlinked regular file refused during chown: {entry_label}"
                    )
                if is_skipped_inode(file_st, skipped_ids):
                    continue
                os.fchown(
                    file_fd,
                    uid,
                    gid,
                )
            finally:
                os.close(file_fd)
            continue
        raise RuntimeError(f"special file refused during chown: {entry_label}")


def assert_no_supplementary_gid_zero(user_name: str, primary_gid: int) -> None:
    try:
        groups = os.getgrouplist(user_name, primary_gid)
    except OSError as err:
        raise RuntimeError(
            f"failed to resolve supplementary groups for agent user {user_name!r}"
        ) from err
    if 0 in groups:
        raise RuntimeError(
            f"agent user {user_name!r} cannot belong to supplementary gid 0"
        )
    try:
        root_group = grp.getgrgid(0)
    except KeyError:
        return
    if user_name in root_group.gr_mem:
        raise RuntimeError(f"agent user {user_name!r} cannot belong to root group")


def is_reserved_system_uid(uid: int) -> bool:
    return uid < min_non_system_uid or uid == nobody_uid


def resolve_non_root_uid_gid(user: str | int) -> tuple[int, int]:
    clean_user = validate_agent_user(user)
    pw = pwd.getpwnam(clean_user)
    uid, gid = pw.pw_uid, pw.pw_gid
    if uid <= 0:
        raise RuntimeError(f"agent user {user!r} resolved to non-positive uid {uid}")
    if is_reserved_system_uid(uid):
        raise RuntimeError(f"agent user {user!r} resolved to reserved system uid {uid}")
    if gid <= 0:
        raise RuntimeError(f"agent user {user!r} resolved to non-positive gid {gid}")
    account_name = cast(
        str,
        getattr(
            pw,
            "pw_name",
            clean_user,
        ),
    )
    assert_no_supplementary_gid_zero(account_name, gid)
    return uid, gid


def chown_tree(
    root: Path,
    user: str | int,
    *,
    skip: Sequence[Path] = (),
) -> None:
    _ = validate_agent_user(user)
    if not is_running_as_root():
        return
    uid, gid = resolve_non_root_uid_gid(user)
    skipped_set: set[tuple[int, int]] = set()
    for skip_path in skip:
        try:
            skip_st = os.lstat(skip_path)
        except FileNotFoundError:
            continue
        skipped_set.add((skip_st.st_dev, skip_st.st_ino))
    skipped_ids = frozenset(skipped_set)
    root_fd = open_dir_checked(
        root,
        label=str(root),
        context="agent workdir chown",
    )
    try:
        root_st = os.fstat(root_fd)
        if is_skipped_inode(root_st, skipped_ids):
            return
        os.fchown(
            root_fd,
            uid,
            gid,
        )
        chown_dir_fd(
            root_fd,
            uid,
            gid,
            skipped_ids=skipped_ids,
            label=root.as_posix(),
        )
    finally:
        os.close(root_fd)


def collect_sidecar_port_targets(
    sidecars: Mapping[str, sidecar],
) -> list[tuple[str, int]]:
    return [(name, port) for name, sc in sidecars.items() for port in sc.ports]


def is_invalid_timeout_sec(timeout_sec: float) -> bool:
    return (
        isinstance(timeout_sec, bool)
        or not math.isfinite(timeout_sec)
        or timeout_sec <= 0
    )


def wait_for_sidecar_ports(
    sidecars: Mapping[str, sidecar],
    *,
    run_phase: phase,
    timeout_sec: float,
) -> None:
    if is_invalid_timeout_sec(timeout_sec):
        raise ValueError(
            f"{run_phase} sidecar readiness timeout_sec must be finite and > 0, got {timeout_sec}"
        )
    targets = collect_sidecar_port_targets(sidecars)
    if not targets:
        return
    deadline = time.monotonic() + timeout_sec
    for name, port in targets:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"{run_phase} setup timed out waiting for sidecar {name!r} on {sidecar_probe_host}:{port} after {timeout_sec:g}s"
                )
            connect_timeout = min(sidecar_probe_connect_sec, remaining)
            try:
                with socket.create_connection(
                    (sidecar_probe_host, port), timeout=connect_timeout
                ):
                    break
            except OSError:
                sleep_for = min(sidecar_probe_poll_sec, deadline - time.monotonic())
                if sleep_for > 0:
                    time.sleep(sleep_for)


def is_non_readonly_root_dir(st: os.stat_result) -> bool:
    return (
        not stat.S_ISDIR(st.st_mode)
        or st.st_uid != 0
        or bool(st.st_mode & write_bit_mask)
    )


def is_readonly_qa_mirror(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if is_non_readonly_root_dir(st):
        return False
    try:
        toml_st = os.lstat(path / "task.toml")
    except OSError:
        return False
    return stat.S_ISREG(toml_st.st_mode)


def assert_safe_agent_workdir(workdir: Path) -> None:
    _ = validate_stage_workdir(workdir.as_posix(), allow_system=False)
    assert_no_symlink_components(workdir, label="agent workdir")
    resolved = workdir.resolve()
    _ = validate_stage_workdir(resolved.as_posix(), allow_system=False)


def has_unprivileged_gid_zero() -> bool:
    return not is_running_as_root() and (os.getegid() == 0 or 0 in os.getgroups())


def execute_phase_setup(
    run_phase: phase,
    task_spec: str,
    config_path: Path,
    marker: Path,
) -> None:
    assert_ria_runtime_custody(config_path, task_spec)
    item, spec = load_task_and_spec(task_spec, config_path)
    assert spec.agent.user is not None
    assert spec.agent.workdir is not None
    assert spec.verifier.workdir is not None
    sanitize_env(blocked_roots=(Path(spec.agent.workdir), Path(spec.verifier.workdir)))

    match run_phase:
        case phase.agent:
            if has_unprivileged_gid_zero():
                raise RuntimeError("agent setup cannot run with gid 0")
            try:
                _ = resolve_non_root_uid_gid(spec.agent.user)
            except KeyError:
                if is_running_as_root():
                    raise
            workdir = Path(spec.agent.workdir)
            assert_safe_agent_workdir(workdir)
            workdir.mkdir(parents=True, exist_ok=True)
            qa_mirror = workdir / "task"
            preserve_qa_mirror = is_readonly_qa_mirror(qa_mirror)
            wait_for_sidecar_ports(
                spec.agent.sidecars,
                run_phase=run_phase,
                timeout_sec=spec.setup.timeout_sec,
            )
            item.setup(run_phase, workdir)
            assert_safe_agent_workdir(workdir)
            skip_paths = (qa_mirror,) if preserve_qa_mirror else ()
            chown_tree(
                workdir,
                spec.agent.user,
                skip=skip_paths,
            )
        case phase.verifier:
            agent_wd = PurePosixPath(spec.agent.workdir)
            verifier_wd = PurePosixPath(spec.verifier.workdir)
            if paths_overlap(agent_wd, verifier_wd):
                raise RuntimeError(
                    f"verifier workdir {spec.verifier.workdir!r} cannot overlap agent workdir {spec.agent.workdir!r}"
                )
            workdir = Path(spec.verifier.workdir)
            assert_no_symlink_components(workdir, label="verifier workdir")
            workdir.mkdir(parents=True, exist_ok=True)
            assert_no_symlink_components(
                workdir,
                label="verifier workdir",
                must_exist=True,
            )
            wait_for_sidecar_ports(
                spec.verifier.sidecars,
                run_phase=run_phase,
                timeout_sec=spec.verifier.timeout_sec,
            )
            item.setup(run_phase, workdir)

    write_text_atomic(
        marker,
        "",
        mode=private_file_mode,
        prefix=".ria-tmp-",
    )


def is_relative_plain_spec(task_spec: str, *, sep: str) -> bool:
    return not sep and not Path(task_spec).is_absolute()


def is_relative_spec_prefix(raw_task_path: str, *, sep: str) -> bool:
    return bool(sep) and not Path(raw_task_path).is_absolute()


def is_relative_optional_path(
    provided: Path | None,
    effective: Path | None,
) -> bool:
    return (
        provided is not None and effective is not None and not effective.is_absolute()
    )


def run_setup(
    run_phase: phase,
    task_spec: str,
    config_path: Path,
    *,
    marker_path: Path | None = None,
    reward_dir: Path | None = None,
) -> bool:
    """Run idempotent phase setup; returns True if executed, False if already done."""
    sanitize_env()
    prev_cwd = Path.cwd()
    effective_reward_dir = (
        reward_dir if reward_dir is not None else default_reward.parent
    )
    if is_relative_optional_path(reward_dir, effective_reward_dir):
        effective_reward_dir = prev_cwd / effective_reward_dir
    if is_running_as_root():
        assert_normalized_absolute_runtime_paths(config_path, task_spec)
    else:
        if not config_path.is_absolute():
            config_path = (prev_cwd / config_path).resolve()
        if is_relative_optional_path(marker_path, marker_path):
            assert marker_path is not None
            marker_path = (prev_cwd / marker_path).resolve()
        raw_task_path, sep, cls_name = task_spec.rpartition(":")
        if is_relative_spec_prefix(raw_task_path, sep=sep):
            task_spec = f"{(prev_cwd / raw_task_path).resolve()}:{cls_name}"
        elif is_relative_plain_spec(task_spec, sep=sep):
            task_spec = str((prev_cwd / task_spec).resolve())

    os.chdir("/")
    try:
        if run_phase is phase.verifier:
            clear_verifier_reward_dir_if_present(effective_reward_dir)
        marker = (
            marker_path if marker_path is not None else default_marker_for(run_phase)
        )
        wipe_id = agent_wipe_task_id(
            run_phase,
            config_path,
            task_spec,
            marker_path=marker_path,
        )
        if wipe_id is not None:
            with open_locked_ria_dir_fd(default_marker_dir) as (ria_fd, ria_dev):
                try:
                    marker_st = os.stat(
                        marker.name,
                        dir_fd=ria_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    marker_st = None
                if marker_st is not None:
                    if stat.S_ISLNK(marker_st.st_mode):
                        raise RuntimeError(
                            f"setup marker cannot be a symlink: {marker}"
                        )
                    wipe_agent_bundle(
                        ria_fd,
                        expected_dev=ria_dev,
                        task_id=wipe_id,
                        marker_name=marker.name,
                    )
                    return False
                execute_phase_setup(
                    run_phase,
                    task_spec,
                    config_path,
                    marker,
                )
                wipe_agent_bundle(
                    ria_fd,
                    expected_dev=ria_dev,
                    task_id=wipe_id,
                    marker_name=marker.name,
                )
                return True

        if marker.is_symlink():
            raise RuntimeError(f"setup marker cannot be a symlink: {marker}")
        if marker.exists():
            return False

        execute_phase_setup(
            run_phase,
            task_spec,
            config_path,
            marker,
        )
        return True
    finally:
        if prev_cwd.is_dir():
            os.chdir(prev_cwd)
