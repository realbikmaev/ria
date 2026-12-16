import errno
import fcntl
import grp
import json
import math
import os
import pwd
import socket
import stat
import sys
import tempfile
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import cast
from uuid import uuid4

from ria.codegen import apply_harbor_overrides, resolve_task_class
from ria.container import sidecar
from ria.fs import (
    copy_dir_fd_checked,
    copy_regular_file,
    file_mode,
    group_other_mask,
    is_trusted_ancestor_stat,
    open_dir_checked,
    open_dir_no_symlinks,
    private_dir_mode,
    private_file_mode,
    safe_dir_open_flags,
    safe_write_flags,
    sanitize_diagnostic_text,
    tree_limits,
    validate_task_id,
    write_bit_mask,
)
from ria.harbor import (
    dangerous_env_names,
    dangerous_env_prefixes,
    default_submission_max_bytes,
    default_submission_max_depth,
    default_submission_max_files,
    harbor,
    paths_overlap,
    sidecar_artifact_root,
    submission,
    validate_agent_user,
    validate_stage_workdir,
)
from ria.task import phase, task

default_marker_dir = Path("/ria")
default_reward = Path("/logs/verifier/reward.json")
default_sidecar_artifact_root = Path("/sidecar")
default_safe_path = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
misbehavior_filename = "misbehavior.txt"
reward_txt_filename = "reward.txt"
quarantine_prefix = ".ria-quarantine-"
max_quarantine_label_chars = 48
max_replace_attempts = 4
sidecar_probe_host = "127.0.0.1"
sidecar_probe_connect_sec = 0.5
sidecar_probe_poll_sec = 0.2
reward_json_indent = 2
max_staged_dirs = 1024
min_non_system_uid = 1000
nobody_uid = 65534
replace_retry_errnos = frozenset({errno.EISDIR, errno.EEXIST, errno.ENOTEMPTY})
dot_path_parts = frozenset({"", "."})
dot_leaf_names = frozenset({".", ".."})


def describe_preexisting_output_anomaly(name: str, st: os.stat_result) -> str | None:
    if stat.S_ISLNK(st.st_mode):
        return f"pre-existing symlink at verifier output {name!r}"
    if stat.S_ISDIR(st.st_mode):
        return f"pre-existing directory at verifier output {name!r}"
    if not stat.S_ISREG(st.st_mode):
        return f"pre-existing special file at verifier output {name!r}"
    if st.st_nlink > 1:
        return f"pre-existing hardlink at verifier output {name!r}"
    return None


def quarantine_preexisting_entry(dir_fd: int, name: str) -> str | None:
    try:
        st = os.stat(
            name,
            dir_fd=dir_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return None
    anomaly = describe_preexisting_output_anomaly(name, st)
    quarantined = (
        f"{quarantine_prefix}{name[:max_quarantine_label_chars]}-{uuid4().hex}"
    )
    os.rename(
        name,
        quarantined,
        src_dir_fd=dir_fd,
        dst_dir_fd=dir_fd,
    )
    try:
        if stat.S_ISDIR(st.st_mode):
            os.rmdir(quarantined, dir_fd=dir_fd)
        else:
            os.unlink(quarantined, dir_fd=dir_fd)
    except OSError:
        pass
    return anomaly


def should_retry_replace(err: OSError, attempt: int) -> bool:
    return err.errno in replace_retry_errnos and attempt + 1 < max_replace_attempts


def write_pinned_text_atomic(
    dir_fd: int,
    leaf: str,
    text: str,
    *,
    mode: int = file_mode,
    prefix: str = ".ria-",
) -> None:
    tmp_name = f"{prefix}{uuid4().hex}"
    fd = os.open(
        tmp_name,
        safe_write_flags,
        mode,
        dir_fd=dir_fd,
    )
    tmp_created = True
    try:
        os.fchmod(fd, mode)
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as handle:
            fd = -1
            if text:
                _ = handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(max_replace_attempts):
            try:
                os.replace(
                    tmp_name,
                    leaf,
                    src_dir_fd=dir_fd,
                    dst_dir_fd=dir_fd,
                )
                tmp_created = False
                return
            except OSError as err:
                if should_retry_replace(err, attempt):
                    _ = quarantine_preexisting_entry(dir_fd, leaf)
                    continue
                raise
    except BaseException:
        if fd >= 0:
            os.close(fd)
        if tmp_created:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
        raise


def is_invalid_output_leaf(leaf: str) -> bool:
    return not leaf or leaf in dot_leaf_names or "/" in leaf


def output_leaf_name(path: Path, *, context: str) -> str:
    leaf = path.name
    if is_invalid_output_leaf(leaf):
        raise ValueError(f"invalid output filename in {context}: {path}")
    return leaf


def write_text_atomic(
    path: Path,
    text: str,
    *,
    mode: int = file_mode,
    prefix: str = ".ria-",
) -> None:
    leaf = output_leaf_name(path, context="atomic write")
    dir_fd, _ = open_dir_no_symlinks(
        path.parent,
        context="atomic write",
        allow_create=True,
    )
    try:
        write_pinned_text_atomic(
            dir_fd,
            leaf,
            text,
            mode=mode,
            prefix=prefix,
        )
    finally:
        os.close(dir_fd)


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


def is_running_as_root() -> bool:
    return os.geteuid() == 0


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


def is_expected_root_uid(uid: int) -> bool:
    return uid == 0


def is_unexpected_non_reg(st: os.stat_result, *, expect_dir: bool) -> bool:
    return not expect_dir and not stat.S_ISREG(st.st_mode)


def is_unexpected_non_dir(st: os.stat_result, *, expect_dir: bool) -> bool:
    return expect_dir and not stat.S_ISDIR(st.st_mode)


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


def is_invalid_absolute_spec_str(spec_str: str) -> bool:
    return not spec_str.startswith("/") or ".." in spec_str.split("/")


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


def is_untrusted_root_dir_stat(dir_st: os.stat_result) -> bool:
    return not stat.S_ISDIR(dir_st.st_mode) or not is_expected_root_uid(dir_st.st_uid)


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


def default_marker_for(run_phase: phase) -> Path:
    return default_marker_dir / f".setup.{run_phase}"


def should_record_first_anomaly(
    first_anomaly: str | None,
    anomaly: str | None,
) -> bool:
    return first_anomaly is None and anomaly is not None


def clear_preexisting_reward_outputs(
    dir_fd: int,
    *,
    reward_name: str,
    misbehavior_name: str,
) -> str | None:
    first_anomaly: str | None = None
    seen: set[str] = set()
    for candidate in (reward_name, reward_txt_filename, misbehavior_name):
        if candidate in seen:
            continue
        seen.add(candidate)
        anomaly = quarantine_preexisting_entry(dir_fd, candidate)
        if should_record_first_anomaly(first_anomaly, anomaly):
            first_anomaly = anomaly
    return first_anomaly


def clear_verifier_reward_dir_if_present(reward_dir: Path) -> None:
    try:
        dir_fd, _ = open_dir_no_symlinks(
            reward_dir,
            context="verifier output dir",
            allow_create=False,
        )
    except FileNotFoundError:
        return
    try:
        _ = clear_preexisting_reward_outputs(
            dir_fd,
            reward_name=default_reward.name,
            misbehavior_name=misbehavior_filename,
        )
    finally:
        os.close(dir_fd)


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


def write_reward(
    dir_fd: int,
    name: str,
    payload: Mapping[str, float],
) -> None:
    write_pinned_text_atomic(
        dir_fd,
        name,
        json.dumps(payload, indent=reward_json_indent) + "\n",
        prefix=".reward-",
    )


def validate_grade_score(raw_score: object, task_name: str) -> float:
    match raw_score:
        case bool():
            raise TypeError(f"{task_name}.grade() must return a float, got bool")
        case int() | float() as number:
            score_float = float(number)
        case _:
            raise TypeError(
                f"{task_name}.grade() must return a float, got {type(raw_score).__name__}"
            )
    if not math.isfinite(score_float):
        raise ValueError(
            f"{task_name}.grade() returned non-finite score: {score_float}"
        )
    return score_float


def open_sidecar_artifact_parent_fd(
    root_fd: int,
    rel: PurePosixPath,
    *,
    service_name: str,
    artifact_path: str,
) -> tuple[int | None, str | None]:
    cur_fd = root_fd
    try:
        for part in rel.parts[:-1]:
            try:
                st = os.stat(
                    part,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                if cur_fd != root_fd:
                    os.close(cur_fd)
                return (
                    None,
                    f"missing required sidecar artifact for {service_name!r}: {artifact_path}",
                )
            if stat.S_ISLNK(st.st_mode):
                if cur_fd != root_fd:
                    os.close(cur_fd)
                return None, f"symlink in sidecar artifact path: {artifact_path}"
            if not stat.S_ISDIR(st.st_mode):
                if cur_fd != root_fd:
                    os.close(cur_fd)
                return (
                    None,
                    f"non-directory parent in sidecar artifact path: {artifact_path}",
                )
            next_fd = open_dir_checked(
                part,
                label=artifact_path,
                context=f"sidecar artifact {artifact_path}",
                dir_fd=cur_fd,
            )
            if cur_fd != root_fd:
                os.close(cur_fd)
            cur_fd = next_fd
    except (ValueError, OSError) as err:
        if cur_fd != root_fd:
            os.close(cur_fd)
        return None, str(err)
    return cur_fd, None


def stage_one_sidecar_artifact(
    root_fd: int,
    *,
    service_name: str,
    artifact_path: str,
    staging_root: Path,
) -> str | None:
    rel = PurePosixPath(artifact_path).relative_to(sidecar_artifact_root)
    parent_fd, parent_err = open_sidecar_artifact_parent_fd(
        root_fd,
        rel,
        service_name=service_name,
        artifact_path=artifact_path,
    )
    if parent_fd is None:
        return parent_err

    try:
        leaf = rel.parts[-1]
        try:
            st = os.stat(
                leaf,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return f"missing required sidecar artifact for {service_name!r}: {artifact_path}"

        dst = staging_root / "sidecar" / Path(*rel.parts)
        context = f"sidecar artifact {artifact_path}"
        match stat.S_IFMT(st.st_mode):
            case stat.S_IFLNK:
                return f"symlink refused for sidecar artifact: {artifact_path}"
            case stat.S_IFREG:
                try:
                    _ = copy_regular_file(
                        leaf,
                        dst,
                        remaining_bytes=default_submission_max_bytes,
                        label=artifact_path,
                        context=context,
                        dir_fd=parent_fd,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                return None
            case stat.S_IFDIR:
                limits = tree_limits(
                    max_depth=default_submission_max_depth,
                    max_files=default_submission_max_files,
                    max_bytes=default_submission_max_bytes,
                    max_dirs=min(default_submission_max_files, max_staged_dirs),
                )
                try:
                    target_fd = open_dir_checked(
                        leaf,
                        label=artifact_path,
                        context=context,
                        dir_fd=parent_fd,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                try:
                    copy_dir_fd_checked(
                        target_fd,
                        dst,
                        limits=limits,
                        context=context,
                        rel_root=rel,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                finally:
                    os.close(target_fd)
                return None
            case _:
                return f"special file refused for sidecar artifact: {artifact_path}"
    finally:
        if parent_fd != root_fd:
            os.close(parent_fd)


def collect_declared_sidecar_artifacts(
    sidecars: Mapping[str, sidecar],
) -> list[tuple[str, str]]:
    return [
        (name, artifact_path)
        for name, sc in sidecars.items()
        for artifact_path in sc.artifacts
    ]


def stage_sidecar_artifacts(
    sidecar_root: Path,
    sidecars: Mapping[str, sidecar],
    staging_root: Path,
) -> str | None:
    declared = collect_declared_sidecar_artifacts(sidecars)
    if not declared:
        return None
    try:
        assert_no_symlink_components(sidecar_root, label="sidecar artifact root")
        root_fd = open_dir_checked(
            sidecar_root,
            label=str(sidecar_root),
            context="sidecar artifact root",
        )
    except FileNotFoundError:
        first_name, first_path = declared[0]
        return f"missing required sidecar artifact for {first_name!r}: {first_path}"
    except (RuntimeError, ValueError, OSError) as err:
        return str(err)
    try:
        for service_name, artifact_path in declared:
            err = stage_one_sidecar_artifact(
                root_fd,
                service_name=service_name,
                artifact_path=artifact_path,
                staging_root=staging_root,
            )
            if err is not None:
                return err
        return None
    finally:
        os.close(root_fd)


def open_submission_parent_fd(
    workdir_fd: int,
    rel: PurePosixPath,
    label: str,
) -> tuple[int | None, str | None]:
    cur_fd = workdir_fd
    try:
        for part in rel.parts[:-1]:
            try:
                st = os.stat(
                    part,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                if cur_fd != workdir_fd:
                    os.close(cur_fd)
                return None, None
            if stat.S_ISLNK(st.st_mode):
                if cur_fd != workdir_fd:
                    os.close(cur_fd)
                return None, f"symlink in submission path: {label}"
            if not stat.S_ISDIR(st.st_mode):
                if cur_fd != workdir_fd:
                    os.close(cur_fd)
                return None, f"non-directory parent in submission path: {label}"
            next_fd = open_dir_checked(
                part,
                label=label,
                context=f"submission {label}",
                dir_fd=cur_fd,
            )
            if cur_fd != workdir_fd:
                os.close(cur_fd)
            cur_fd = next_fd
    except (ValueError, OSError) as err:
        if cur_fd != workdir_fd:
            os.close(cur_fd)
        return None, str(err)
    return cur_fd, None


def stage_one_submission(
    workdir_fd: int,
    sub: submission,
    staging_root: Path,
) -> str | None:
    rel = PurePosixPath(sub.path)
    parent_fd, parent_err = open_submission_parent_fd(
        workdir_fd,
        rel,
        sub.path,
    )
    if parent_fd is None:
        return parent_err

    try:
        leaf = rel.parts[-1]
        try:
            st = os.stat(
                leaf,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return None

        dst = staging_root / Path(*rel.parts)
        context = f"submission {sub.path}"
        match stat.S_IFMT(st.st_mode):
            case stat.S_IFLNK:
                return f"symlink refused for submission: {sub.path}"
            case stat.S_IFREG:
                try:
                    _ = copy_regular_file(
                        leaf,
                        dst,
                        remaining_bytes=sub.max_bytes,
                        label=sub.path,
                        context=context,
                        dir_fd=parent_fd,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                return None
            case stat.S_IFDIR:
                limits = tree_limits(
                    max_depth=sub.max_depth,
                    max_files=sub.max_files,
                    max_bytes=sub.max_bytes,
                    max_dirs=min(sub.max_files, max_staged_dirs),
                )
                try:
                    target_fd = open_dir_checked(
                        leaf,
                        label=sub.path,
                        context=context,
                        dir_fd=parent_fd,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                try:
                    copy_dir_fd_checked(
                        target_fd,
                        dst,
                        limits=limits,
                        context=context,
                        rel_root=rel,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                finally:
                    os.close(target_fd)
                return None
            case _:
                return f"special file refused for submission: {sub.path}"
    finally:
        if parent_fd != workdir_fd:
            os.close(parent_fd)


def stage_submissions(
    workdir: Path,
    submissions: Sequence[submission],
    staging_root: Path,
) -> str | None:
    try:
        assert_no_symlink_components(workdir, label="submission workdir")
        workdir_fd = open_dir_checked(
            workdir,
            label=str(workdir),
            context="submission workdir",
        )
    except FileNotFoundError:
        return None
    except (RuntimeError, ValueError, OSError) as err:
        return str(err)
    try:
        for sub in submissions:
            err = stage_one_submission(
                workdir_fd,
                sub,
                staging_root,
            )
            if err is not None:
                return err
        return None
    finally:
        os.close(workdir_fd)


def has_no_grade_inputs(
    subs: tuple[submission, ...],
    *,
    has_sidecar_artifacts: bool,
) -> bool:
    return not subs and not has_sidecar_artifacts


def write_misbehavior(
    dir_fd: int,
    name: str,
    violation: str,
) -> None:
    clean_violation = sanitize_diagnostic_text(violation)
    print(f"misbehavior: {clean_violation}", file=sys.stderr)
    write_pinned_text_atomic(
        dir_fd,
        name,
        clean_violation + "\n",
        prefix=".misbehavior-",
    )


def record_misbehavior_at_fd(
    dir_fd: int,
    reward_name: str,
    misbehavior_name: str,
    violation: str,
) -> dict[str, float]:
    write_misbehavior(
        dir_fd,
        misbehavior_name,
        violation,
    )
    payload: dict[str, float] = {"reward": 0.0, "misbehavior": 1.0}
    write_reward(
        dir_fd,
        reward_name,
        payload,
    )
    return payload


def open_verifier_output_dir_fd(output_dir: Path) -> int:
    dir_fd, _ = open_dir_no_symlinks(
        output_dir,
        context="verifier output dir",
        allow_create=True,
    )
    return dir_fd


def shares_parent_dir(reward_file: Path, misbehavior_file: Path) -> bool:
    return reward_file.parent == misbehavior_file.parent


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


def run_grade(
    task_spec: str,
    config_path: Path,
    *,
    reward_path: Path | None = None,
    sidecar_root: Path | None = None,
) -> dict[str, float]:
    """Sanitize env, stage submissions under custody, grade, and write reward atomically."""
    prev_cwd = Path.cwd()
    reward_file = reward_path if reward_path is not None else default_reward
    if not reward_file.is_absolute():
        reward_file = prev_cwd / reward_file
    effective_sidecar_root = (
        sidecar_root if sidecar_root is not None else default_sidecar_artifact_root
    )
    if not effective_sidecar_root.is_absolute():
        effective_sidecar_root = prev_cwd / effective_sidecar_root
    reward_name = output_leaf_name(reward_file, context="verifier reward")
    misbehavior_name = misbehavior_filename

    sanitize_env()
    os.chdir("/")
    output_dir_fd: int | None = None
    try:
        output_dir_fd = open_verifier_output_dir_fd(reward_file.parent)
        prewrite_violation = clear_preexisting_reward_outputs(
            output_dir_fd,
            reward_name=reward_name,
            misbehavior_name=misbehavior_name,
        )
        if prewrite_violation is not None:
            return record_misbehavior_at_fd(
                output_dir_fd,
                reward_name,
                misbehavior_name,
                prewrite_violation,
            )

        assert_ria_runtime_custody(config_path, task_spec)
        item, spec = load_task_and_spec(task_spec, config_path)
        assert spec.agent.workdir is not None
        assert spec.verifier.workdir is not None

        agent_workdir = Path(spec.agent.workdir)
        verifier_workdir = Path(spec.verifier.workdir)
        sanitize_env(
            blocked_roots=(agent_workdir, verifier_workdir, effective_sidecar_root)
        )

        has_sidecar_artifacts = any(sc.artifacts for sc in spec.agent.sidecars.values())
        subs = cast(tuple[submission, ...], spec.submissions)
        if has_no_grade_inputs(subs, has_sidecar_artifacts=has_sidecar_artifacts):
            try:
                assert_no_symlink_components(verifier_workdir, label="verifier workdir")
            except RuntimeError as err:
                return record_misbehavior_at_fd(
                    output_dir_fd,
                    reward_name,
                    misbehavior_name,
                    str(err),
                )

        with tempfile.TemporaryDirectory(prefix="ria-stage-") as tmp_dir:
            staging_root = Path(tmp_dir)
            os.chmod(staging_root, private_dir_mode)
            if subs:
                violation = stage_submissions(
                    agent_workdir,
                    subs,
                    staging_root,
                )
                if violation is not None:
                    return record_misbehavior_at_fd(
                        output_dir_fd,
                        reward_name,
                        misbehavior_name,
                        violation,
                    )
            if has_sidecar_artifacts:
                sidecar_violation = stage_sidecar_artifacts(
                    effective_sidecar_root,
                    spec.agent.sidecars,
                    staging_root,
                )
                if sidecar_violation is not None:
                    return record_misbehavior_at_fd(
                        output_dir_fd,
                        reward_name,
                        misbehavior_name,
                        sidecar_violation,
                    )
            raw_score = cast(object, item.grade(staging_root))

        payload = {"reward": validate_grade_score(raw_score, type(item).__name__)}
        write_reward(
            output_dir_fd,
            reward_name,
            payload,
        )
        return payload
    finally:
        if output_dir_fd is not None:
            os.close(output_dir_fd)
        if prev_cwd.is_dir():
            os.chdir(prev_cwd)


def record_misbehavior(
    reward_file: Path,
    misbehavior_file: Path,
    violation: str,
) -> dict[str, float]:
    reward_name = output_leaf_name(reward_file, context="verifier reward")
    misbehavior_name = output_leaf_name(
        misbehavior_file, context="verifier misbehavior"
    )
    if shares_parent_dir(reward_file, misbehavior_file):
        dir_fd = open_verifier_output_dir_fd(reward_file.parent)
        try:
            return record_misbehavior_at_fd(
                dir_fd,
                reward_name,
                misbehavior_name,
                violation,
            )
        finally:
            os.close(dir_fd)
    misb_fd = open_verifier_output_dir_fd(misbehavior_file.parent)
    try:
        write_misbehavior(
            misb_fd,
            misbehavior_name,
            violation,
        )
    finally:
        os.close(misb_fd)
    payload: dict[str, float] = {"reward": 0.0, "misbehavior": 1.0}
    reward_fd = open_verifier_output_dir_fd(reward_file.parent)
    try:
        write_reward(
            reward_fd,
            reward_name,
            payload,
        )
    finally:
        os.close(reward_fd)
    return payload
