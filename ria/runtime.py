import fcntl
import grp
import json
import math
import os
import pwd
import shutil
import socket
import stat
import sys
import tempfile
import time
import unicodedata
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import cast

from ria.codegen import apply_harbor_overrides, resolve_task_class
from ria.container import sidecar
from ria.fs import (
    copy_dir_fd_checked,
    copy_regular_file,
    file_mode,
    group_other_mask,
    open_dir_checked,
    private_dir_mode,
    private_file_mode,
    tree_limits,
    validate_task_id,
    write_bit_mask,
)
from ria.harbor import (
    ascii_digits_re,
    default_submission_max_bytes,
    default_submission_max_depth,
    default_submission_max_files,
    harbor,
    sidecar_artifact_root,
    submission,
    validate_agent_user,
    validate_stage_workdir,
)
from ria.task import phase, task

default_marker_dir = Path("/ria")
default_reward = Path("/logs/verifier/reward.json")
default_sidecar_artifact_root = Path("/ria-sidecar")
sidecar_probe_host = "127.0.0.1"
sidecar_probe_connect_sec = 0.5
sidecar_probe_poll_sec = 0.2
reward_json_indent = 2
max_misbehavior_chars = 512
byte_escape_limit = 0x100
bmp_escape_limit = 0x10000
unsafe_diagnostic_categories = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
dangerous_env_prefixes = ("LD_", "PYTHON", "BASH_FUNC_")
dangerous_env_names = frozenset(
    {
        "BASH_ENV",
        "ENV",
        "CDPATH",
        "IFS",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SHELLOPTS",
        "BASHOPTS",
        "PS4",
    }
)


def default_marker_for(run_phase: phase) -> Path:
    return default_marker_dir / f".setup.{run_phase}"


def resolve_trusted_path_entry(
    entry: str,
    *,
    blocked: Sequence[Path],
    euid: int,
) -> str | None:
    if not entry or not entry.startswith("/"):
        return None
    resolved = Path(entry).resolve()
    if any(resolved == root or resolved.is_relative_to(root) for root in blocked):
        return None
    try:
        st = os.stat(resolved)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None
    if st.st_mode & (stat.S_IWOTH | stat.S_IWGRP):
        return None
    if st.st_uid not in {0, euid}:
        return None
    return resolved.as_posix()


def sanitize_env(blocked_roots: Sequence[Path] = ()) -> None:
    for key in list(os.environ):
        if key.startswith(dangerous_env_prefixes) or key in dangerous_env_names:
            _ = os.environ.pop(key, None)
    os.environ["PYTHONSAFEPATH"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"

    raw_path = os.environ.get("PATH", "")
    if not raw_path:
        return
    blocked = [root.resolve() for root in blocked_roots]
    euid = os.geteuid()
    clean_entries: list[str] = []
    for entry in raw_path.split(os.pathsep):
        resolved_entry = resolve_trusted_path_entry(entry, blocked=blocked, euid=euid)
        if resolved_entry is not None:
            clean_entries.append(resolved_entry)
    os.environ["PATH"] = os.pathsep.join(clean_entries)


def remove_path_force(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def write_text_atomic(
    path: Path,
    text: str,
    *,
    mode: int = file_mode,
    prefix: str = ".ria-",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, dir=path.parent)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            if text:
                _ = handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            if stat.S_ISDIR(os.lstat(path).st_mode):
                shutil.rmtree(path)
        except FileNotFoundError:
            pass
        os.replace(tmp_name, path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_reward_atomic(path: Path, payload: Mapping[str, float]) -> None:
    write_text_atomic(
        path,
        json.dumps(payload, indent=reward_json_indent) + "\n",
        prefix=".reward-",
    )


def lookup_uid_gid(uid: int) -> tuple[int, int]:
    try:
        pw = pwd.getpwuid(uid)
        return pw.pw_uid, pw.pw_gid
    except KeyError:
        return uid, uid


def resolve_group_gid(group_token: str) -> int:
    if ascii_digits_re.fullmatch(group_token):
        return int(group_token)
    return grp.getgrnam(group_token).gr_gid


def resolve_non_root_uid_gid(user: str | int) -> tuple[int, int]:
    _ = validate_agent_user(user)
    match user:
        case int():
            uid, gid = lookup_uid_gid(user)
        case str():
            user_part, sep, group_part = user.partition(":")
            if ascii_digits_re.fullmatch(user_part):
                uid, gid = lookup_uid_gid(int(user_part))
            else:
                pw = pwd.getpwnam(user_part)
                uid, gid = pw.pw_uid, pw.pw_gid
            if sep:
                gid = resolve_group_gid(group_part)
    if uid <= 0:
        raise RuntimeError(f"agent user {user!r} resolved to non-positive uid {uid}")
    if gid <= 0:
        raise RuntimeError(f"agent user {user!r} resolved to non-positive gid {gid}")
    return uid, gid


def is_readonly_qa_mirror(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != 0 or (st.st_mode & write_bit_mask):
        return False
    try:
        toml_st = os.lstat(path / "task.toml")
    except OSError:
        return False
    return stat.S_ISREG(toml_st.st_mode)


def assert_no_symlink_components(
    path: Path, *, label: str, must_exist: bool = False
) -> None:
    if path.is_symlink():
        raise RuntimeError(f"{label} cannot be a symlink: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise RuntimeError(f"{label} cannot traverse symlink component: {parent}")
    try:
        fd = open_dir_checked(path, label=str(path), context=label)
    except FileNotFoundError:
        if must_exist:
            raise
        return
    except ValueError as err:
        raise RuntimeError(str(err)) from err
    os.close(fd)


def assert_safe_agent_workdir(workdir: Path) -> None:
    _ = validate_stage_workdir(workdir.as_posix(), allow_system=False)
    assert_no_symlink_components(workdir, label="agent workdir")
    resolved = workdir.resolve()
    _ = validate_stage_workdir(resolved.as_posix(), allow_system=False)


def chown_tree(
    root: Path,
    user: str | int,
    *,
    skip: Sequence[Path] = (),
) -> None:
    _ = validate_agent_user(user)
    if os.geteuid() != 0:
        return
    uid, gid = resolve_non_root_uid_gid(user)
    skipped = {path.resolve() for path in skip}
    os.lchown(root, uid, gid)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        resolved_base = base.resolve()
        kept_dirs: list[str] = []
        for name in dirnames:
            if (resolved_base / name) in skipped:
                continue
            os.lchown(base / name, uid, gid)
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in filenames:
            if (resolved_base / name) in skipped:
                continue
            os.lchown(base / name, uid, gid)


def open_submission_parent_fd(
    workdir_fd: int,
    rel: PurePosixPath,
    label: str,
) -> tuple[int | None, str | None]:
    cur_fd = workdir_fd
    try:
        for part in rel.parts[:-1]:
            try:
                st = os.stat(part, dir_fd=cur_fd, follow_symlinks=False)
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
                part, label=label, context=f"submission {label}", dir_fd=cur_fd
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
    parent_fd, parent_err = open_submission_parent_fd(workdir_fd, rel, sub.path)
    if parent_fd is None:
        return parent_err

    try:
        leaf = rel.parts[-1]
        try:
            st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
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
                    max_dirs=sub.max_files * sub.max_depth,
                )
                try:
                    target_fd = open_dir_checked(
                        leaf, label=sub.path, context=context, dir_fd=parent_fd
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
            workdir, label=str(workdir), context="submission workdir"
        )
    except FileNotFoundError:
        return None
    except (RuntimeError, ValueError, OSError) as err:
        return str(err)
    try:
        for sub in submissions:
            err = stage_one_submission(workdir_fd, sub, staging_root)
            if err is not None:
                return err
        return None
    finally:
        os.close(workdir_fd)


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
                st = os.stat(part, dir_fd=cur_fd, follow_symlinks=False)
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
        root_fd, rel, service_name=service_name, artifact_path=artifact_path
    )
    if parent_fd is None:
        return parent_err

    try:
        leaf = rel.parts[-1]
        try:
            st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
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
                    max_dirs=default_submission_max_files
                    * default_submission_max_depth,
                )
                try:
                    target_fd = open_dir_checked(
                        leaf, label=artifact_path, context=context, dir_fd=parent_fd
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


def stage_sidecar_artifacts(
    sidecar_root: Path,
    sidecars: Mapping[str, sidecar],
    staging_root: Path,
) -> str | None:
    declared = [
        (name, artifact_path)
        for name, sc in sidecars.items()
        for artifact_path in sc.artifacts
    ]
    if not declared:
        return None
    try:
        assert_no_symlink_components(sidecar_root, label="sidecar artifact root")
        root_fd = open_dir_checked(
            sidecar_root, label=str(sidecar_root), context="sidecar artifact root"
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


def wait_for_sidecar_ports(
    sidecars: Mapping[str, sidecar],
    *,
    run_phase: phase,
    timeout_sec: float,
) -> None:
    targets = [(name, port) for name, sc in sidecars.items() for port in sc.ports]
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


def sanitize_utf8_text(text: str) -> str:
    return text.encode("utf-8", errors="surrogateescape").decode(
        "utf-8", errors="replace"
    )


def escape_diagnostic_char(ch: str) -> str:
    match ch:
        case "\n":
            return "\\n"
        case "\r":
            return "\\r"
        case "\t":
            return "\\t"
        case _:
            if unicodedata.category(ch) not in unsafe_diagnostic_categories:
                return ch
            code = ord(ch)
            if code < byte_escape_limit:
                return f"\\x{code:02x}"
            if code < bmp_escape_limit:
                return f"\\u{code:04x}"
            return f"\\U{code:08x}"


def sanitize_diagnostic_text(text: str) -> str:
    repaired = sanitize_utf8_text(text)
    escaped = "".join(escape_diagnostic_char(ch) for ch in repaired)
    if len(escaped) > max_misbehavior_chars:
        return f"{escaped[: max_misbehavior_chars - 3]}..."
    return escaped


def is_expected_root_uid(uid: int) -> bool:
    return uid == 0


def assert_private_root_owned(path: Path, *, expect_dir: bool, label: str) -> None:
    if path.is_symlink():
        raise RuntimeError(f"{label} cannot be a symlink: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise RuntimeError(f"{label} cannot traverse symlink component: {parent}")
    try:
        st = os.lstat(path)
    except FileNotFoundError as err:
        raise RuntimeError(f"{label} not found: {path}") from err
    if expect_dir and not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"{label} must be a directory: {path}")
    if not expect_dir and not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"{label} must be a regular file: {path}")
    if not is_expected_root_uid(st.st_uid):
        raise RuntimeError(f"{label} must be owned by root: {path}")
    if st.st_mode & group_other_mask:
        raise RuntimeError(
            f"{label} must not be group/world accessible (got {oct(stat.S_IMODE(st.st_mode))}): {path}"
        )


def agent_wipe_task_id(
    run_phase: phase,
    config_path: Path,
    task_spec: str,
    *,
    marker_path: Path | None,
) -> str | None:
    if run_phase is not phase.agent or os.geteuid() != 0 or marker_path is not None:
        return None
    if config_path.parent != default_marker_dir or not config_path.name.endswith(
        ".json"
    ):
        return None
    raw_id = config_path.name.removesuffix(".json")
    try:
        safe_id = validate_task_id(raw_id)
    except ValueError:
        return None
    if config_path != default_marker_dir / f"{safe_id}.json":
        return None
    raw_task_path, sep, _ = task_spec.rpartition(":")
    spec_file = PurePosixPath(raw_task_path if sep else task_spec)
    src_root = PurePosixPath(default_marker_dir.as_posix()) / "src"
    if (
        not spec_file.is_absolute()
        or ".." in spec_file.parts
        or spec_file == src_root
        or not spec_file.is_relative_to(src_root)
    ):
        return None
    return safe_id


@contextmanager
def open_locked_ria_dir_fd(ria_dir: Path) -> Generator[tuple[int, int]]:
    assert_private_root_owned(ria_dir, expect_dir=True, label="ria runtime dir")
    dir_fd = open_dir_checked(ria_dir, label=str(ria_dir), context="ria runtime dir")
    locked = False
    try:
        dir_st = os.fstat(dir_fd)
        if not stat.S_ISDIR(dir_st.st_mode) or not is_expected_root_uid(dir_st.st_uid):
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


def remove_root_entry_at(
    parent_fd: int,
    name: str,
    *,
    expected_dev: int,
    expect_dir: bool | None,
    label: str,
) -> None:
    try:
        st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if st.st_dev != expected_dev:
        raise RuntimeError(f"mount crossing refused during /ria wipe: {label}")
    if not is_expected_root_uid(st.st_uid):
        raise RuntimeError(f"non-root entry refused during /ria wipe: {label}")
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"symlink refused during /ria wipe: {label}")
    if stat.S_ISDIR(st.st_mode):
        if expect_dir is False:
            raise RuntimeError(f"expected regular file during /ria wipe: {label}")
        sub_fd = open_dir_checked(
            name, label=label, context="ria wipe", dir_fd=parent_fd
        )
        try:
            sub_st = os.fstat(sub_fd)
            if sub_st.st_dev != expected_dev or not is_expected_root_uid(sub_st.st_uid):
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
        marker_st = os.stat(marker_name, dir_fd=ria_dir_fd, follow_symlinks=False)
    except FileNotFoundError as err:
        raise RuntimeError(
            f"missing setup marker after agent setup wipe: /ria/{marker_name}"
        ) from err
    if (
        stat.S_ISLNK(marker_st.st_mode)
        or not stat.S_ISREG(marker_st.st_mode)
        or marker_st.st_dev != expected_dev
        or not is_expected_root_uid(marker_st.st_uid)
        or (marker_st.st_mode & group_other_mask)
    ):
        raise RuntimeError(f"invalid setup marker custody: /ria/{marker_name}")
    remaining = sorted(os.listdir(ria_dir_fd))
    unexpected = [entry for entry in remaining if entry != marker_name]
    if unexpected:
        raise RuntimeError(
            f"unexpected entries remaining in /ria after agent setup wipe: {', '.join(repr(e) for e in unexpected)}"
        )


def assert_ria_runtime_custody(config_path: Path, task_spec: str) -> None:
    if os.geteuid() != 0:
        return
    assert_private_root_owned(config_path, expect_dir=False, label="task config")
    checked_roots: list[Path] = []
    if (
        default_marker_dir.exists()
        or default_marker_dir.is_symlink()
        or config_path.is_relative_to(default_marker_dir)
    ):
        checked_roots.append(default_marker_dir)
    if config_path.parent.name == "ria" and config_path.parent not in checked_roots:
        checked_roots.append(config_path.parent)
    for ria_root in checked_roots:
        assert_private_root_owned(ria_root, expect_dir=True, label="ria runtime dir")
        ria_src = ria_root / "src"
        if ria_src.exists() or ria_src.is_symlink():
            assert_private_root_owned(ria_src, expect_dir=True, label="ria src dir")
    raw_task_path, sep, _ = task_spec.rpartition(":")
    task_file = Path(raw_task_path if sep else task_spec)
    for ria_root in checked_roots:
        if task_file.is_relative_to(ria_root):
            assert_private_root_owned(task_file, expect_dir=False, label="task source")
            break


def load_task_and_spec(task_spec: str, config_path: Path) -> tuple[task, harbor]:
    task_cls = resolve_task_class(task_spec)
    item, overrides = task_cls.load_config_with_overrides(config_path)
    spec = item.build()
    if overrides:
        spec = apply_harbor_overrides(spec, overrides)
    return item, spec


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

    match run_phase:
        case phase.agent:
            if os.geteuid() != 0 and os.getegid() == 0:
                raise RuntimeError("agent setup cannot run with gid 0")
            try:
                _ = resolve_non_root_uid_gid(spec.agent.user)
            except KeyError:
                if os.geteuid() == 0:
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
            chown_tree(workdir, spec.agent.user, skip=skip_paths)
        case phase.verifier:
            workdir = Path(spec.verifier.workdir)
            prev_cwd = Path.cwd()
            os.chdir("/")
            try:
                assert_no_symlink_components(workdir, label="verifier workdir")
                workdir.mkdir(parents=True, exist_ok=True)
                assert_no_symlink_components(
                    workdir, label="verifier workdir", must_exist=True
                )
                wait_for_sidecar_ports(
                    spec.verifier.sidecars,
                    run_phase=run_phase,
                    timeout_sec=spec.verifier.timeout_sec,
                )
                item.setup(run_phase, workdir)
            finally:
                if prev_cwd.is_dir():
                    os.chdir(prev_cwd)

    write_text_atomic(marker, "", mode=private_file_mode, prefix=".ria-tmp-")


def run_setup(
    run_phase: phase,
    task_spec: str,
    config_path: Path,
    *,
    marker_path: Path | None = None,
) -> bool:
    """Run idempotent phase setup; returns True if executed, False if already done."""
    marker = marker_path if marker_path is not None else default_marker_for(run_phase)
    wipe_id = agent_wipe_task_id(
        run_phase, config_path, task_spec, marker_path=marker_path
    )
    if wipe_id is not None:
        with open_locked_ria_dir_fd(default_marker_dir) as (ria_fd, ria_dev):
            try:
                marker_st = os.stat(marker.name, dir_fd=ria_fd, follow_symlinks=False)
            except FileNotFoundError:
                marker_st = None
            if marker_st is not None:
                if stat.S_ISLNK(marker_st.st_mode):
                    raise RuntimeError(f"setup marker cannot be a symlink: {marker}")
                wipe_agent_bundle(
                    ria_fd,
                    expected_dev=ria_dev,
                    task_id=wipe_id,
                    marker_name=marker.name,
                )
                return False
            execute_phase_setup(run_phase, task_spec, config_path, marker)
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

    execute_phase_setup(run_phase, task_spec, config_path, marker)
    return True


def record_misbehavior(
    reward_file: Path, misbehavior_file: Path, violation: str
) -> dict[str, float]:
    clean_violation = sanitize_diagnostic_text(violation)
    print(f"misbehavior: {clean_violation}", file=sys.stderr)
    write_text_atomic(misbehavior_file, clean_violation + "\n", prefix=".misbehavior-")
    payload: dict[str, float] = {"reward": 0.0, "misbehavior": 1.0}
    write_reward_atomic(reward_file, payload)
    return payload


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


def run_grade(
    task_spec: str,
    config_path: Path,
    *,
    reward_path: Path | None = None,
    sidecar_root: Path | None = None,
) -> dict[str, float]:
    """Sanitize env, stage submissions under custody, grade, and write reward atomically."""
    reward_file = reward_path if reward_path is not None else default_reward
    effective_sidecar_root = (
        sidecar_root if sidecar_root is not None else default_sidecar_artifact_root
    )
    misbehavior_file = reward_file.with_name("misbehavior.txt")
    remove_path_force(reward_file)
    remove_path_force(misbehavior_file)

    sanitize_env()
    prev_cwd = Path.cwd()
    os.chdir("/")
    try:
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
        if spec.submissions or has_sidecar_artifacts:
            subs = cast(tuple[submission, ...], spec.submissions)
            with tempfile.TemporaryDirectory(prefix="ria-stage-") as tmp_dir:
                staging_root = Path(tmp_dir)
                os.chmod(staging_root, private_dir_mode)
                if subs:
                    violation = stage_submissions(agent_workdir, subs, staging_root)
                    if violation is not None:
                        return record_misbehavior(
                            reward_file, misbehavior_file, violation
                        )
                if has_sidecar_artifacts:
                    sidecar_violation = stage_sidecar_artifacts(
                        effective_sidecar_root, spec.agent.sidecars, staging_root
                    )
                    if sidecar_violation is not None:
                        return record_misbehavior(
                            reward_file, misbehavior_file, sidecar_violation
                        )
                raw_score = cast(object, item.grade(staging_root))
        else:
            try:
                assert_no_symlink_components(verifier_workdir, label="verifier workdir")
            except RuntimeError as err:
                return record_misbehavior(reward_file, misbehavior_file, str(err))
            raw_score = cast(object, item.grade(verifier_workdir))

        payload = {"reward": validate_grade_score(raw_score, type(item).__name__)}
        write_reward_atomic(reward_file, payload)
        return payload
    finally:
        if prev_cwd.is_dir():
            os.chdir(prev_cwd)
