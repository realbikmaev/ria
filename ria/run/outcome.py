import errno
import json
import os
import stat
import subprocess
from collections.abc import (
    Mapping,
    Sequence,
)
from datetime import (
    UTC,
    datetime,
)
from pathlib import Path
from typing import cast

from ria.core.json_toml import load_json_object
from ria.core.terminal import sanitize_terminal_text
from ria.core.trust import (
    is_trusted_dir_stat,
    open_dir_checked,
    open_dir_no_symlinks,
    private_dir_mode,
    private_file_mode,
    safe_write_flags,
)
from ria.run.config import is_trusted_config_dir
from ria.run.config_privacy import is_trusted_config_dir_stat
from ria.run.preflight import is_regular_dir_stat

job_timestamp_format = "%Y%m%d-%H%M%S"


def validate_job_dir_path(job_dir: Path) -> Path:
    if ".." in job_dir.parts:
        raise ValueError(f"job output path cannot contain '..': {job_dir}")
    raw_abs = job_dir if job_dir.is_absolute() else (Path.cwd() / job_dir)
    existing = raw_abs
    missing_tail: list[str] = []
    while existing != existing.parent:
        try:
            _ = os.lstat(existing)
            break
        except FileNotFoundError:
            missing_tail.append(existing.name)
            existing = existing.parent
    existing_fd, canonical_existing = open_dir_no_symlinks(
        existing,
        context="job output",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        if not is_trusted_dir_stat(os.fstat(existing_fd), fd=existing_fd):
            raise ValueError(
                f"untrusted job output directory {canonical_existing}; pass --into in a trusted directory"
            )
    finally:
        os.close(existing_fd)
    return canonical_existing.joinpath(*reversed(missing_tail))


def is_regular_file_stat(st: os.stat_result) -> bool:
    return not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode)


def is_eloop_error(err: OSError) -> bool:
    return err.errno == errno.ELOOP


def resolve_job_dir(
    project_root: Path,
    task_id: str,
    *,
    tag: str,
    into: Path | None,
) -> Path:
    if into is not None:
        return validate_job_dir_path(into)
    if not is_trusted_config_dir(project_root):
        raise ValueError(
            f"untrusted job root directory {project_root}; pass --into in a trusted directory"
        )
    stamp = datetime.now(UTC).strftime(job_timestamp_format)
    name = f"{task_id}-{tag}-{stamp}" if tag else f"{task_id}-{stamp}"
    return validate_job_dir_path(project_root / "job" / name)


def read_trial_outcome(job_dir: Path) -> tuple[dict[str, object] | None, object]:
    try:
        job_fd, _ = open_dir_no_symlinks(
            job_dir,
            context="trial outcome",
            allow_create=False,
        )
    except FileNotFoundError:
        return None, None
    except (ValueError, OSError) as err:
        return (
            None,
            sanitize_terminal_text(f"invalid trial outcome: {err}", max_chars=512),
        )

    try:
        if not is_trusted_config_dir_stat(os.fstat(job_fd), fd=job_fd):
            return None, "invalid trial outcome: untrusted job directory"
        candidates: list[tuple[str, str]] = []
        with os.scandir(job_fd) as run_scanner:
            run_names = sorted(entry.name for entry in run_scanner)
        for run_name in run_names:
            safe_run = sanitize_terminal_text(run_name, max_chars=128)
            try:
                run_st = os.stat(
                    run_name,
                    dir_fd=job_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(run_st.st_mode):
                return (
                    None,
                    f"invalid trial outcome: symlink refused in job dir: {safe_run}",
                )
            if not stat.S_ISDIR(run_st.st_mode):
                continue
            run_fd = open_dir_checked(
                run_name,
                label=safe_run,
                context="trial outcome",
                dir_fd=job_fd,
            )
            try:
                if not is_trusted_config_dir_stat(os.fstat(run_fd), fd=run_fd):
                    return (
                        None,
                        f"invalid trial outcome: untrusted run directory: {safe_run}",
                    )
                with os.scandir(run_fd) as trial_scanner:
                    trial_names = sorted(entry.name for entry in trial_scanner)
                for trial_name in trial_names:
                    safe_trial = sanitize_terminal_text(trial_name, max_chars=128)
                    try:
                        trial_st = os.stat(
                            trial_name,
                            dir_fd=run_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        continue
                    if stat.S_ISLNK(trial_st.st_mode):
                        return (
                            None,
                            f"invalid trial outcome: symlink refused in run dir: {safe_run}/{safe_trial}",
                        )
                    if not stat.S_ISDIR(trial_st.st_mode):
                        continue
                    trial_fd = open_dir_checked(
                        trial_name,
                        label=f"{safe_run}/{safe_trial}",
                        context="trial outcome",
                        dir_fd=run_fd,
                    )
                    try:
                        if not is_trusted_config_dir_stat(
                            os.fstat(trial_fd), fd=trial_fd
                        ):
                            return (
                                None,
                                f"invalid trial outcome: untrusted trial directory: {safe_run}/{safe_trial}",
                            )
                        try:
                            res_st = os.stat(
                                "result.json",
                                dir_fd=trial_fd,
                                follow_symlinks=False,
                            )
                        except FileNotFoundError:
                            continue
                        if not is_regular_file_stat(res_st):
                            return (
                                None,
                                f"invalid trial outcome: unsafe result.json in {safe_run}/{safe_trial}",
                            )
                        candidates.append((run_name, trial_name))
                    finally:
                        os.close(trial_fd)
            finally:
                os.close(run_fd)

        if not candidates:
            return None, None
        run_name, trial_name = candidates[-1]
        safe_run = sanitize_terminal_text(run_name, max_chars=128)
        safe_trial = sanitize_terminal_text(trial_name, max_chars=128)
        run_fd = open_dir_checked(
            run_name,
            label=safe_run,
            context="trial outcome",
            dir_fd=job_fd,
        )
        try:
            trial_fd = open_dir_checked(
                trial_name,
                label=f"{safe_run}/{safe_trial}",
                context="trial outcome",
                dir_fd=run_fd,
            )
            try:
                trial = load_json_object(
                    "result.json",
                    label=f"{safe_run}/{safe_trial}/result.json",
                    context="trial result",
                    dir_fd=trial_fd,
                )
                exc = trial.get("exception_info")
                try:
                    ver_st = os.stat(
                        "verifier",
                        dir_fd=trial_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    return None, exc
                if not is_regular_dir_stat(ver_st):
                    return (
                        None,
                        f"invalid trial outcome: unsafe verifier dir in {safe_run}/{safe_trial}",
                    )
                ver_fd = open_dir_checked(
                    "verifier",
                    label=f"{safe_run}/{safe_trial}/verifier",
                    context="trial outcome",
                    dir_fd=trial_fd,
                )
                try:
                    if not is_trusted_config_dir_stat(os.fstat(ver_fd), fd=ver_fd):
                        return (
                            None,
                            f"invalid trial outcome: untrusted verifier dir in {safe_run}/{safe_trial}",
                        )
                    try:
                        _ = os.stat(
                            "reward.json",
                            dir_fd=ver_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        return None, exc
                    reward = load_json_object(
                        "reward.json",
                        label=f"{safe_run}/{safe_trial}/verifier/reward.json",
                        context="trial reward",
                        dir_fd=ver_fd,
                    )
                    return reward, exc
                finally:
                    os.close(ver_fd)
            finally:
                os.close(trial_fd)
        finally:
            os.close(run_fd)
    except (
        ValueError,
        TypeError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        OSError,
    ) as err:
        return (
            None,
            sanitize_terminal_text(f"invalid trial outcome: {err}", max_chars=512),
        )
    finally:
        os.close(job_fd)


def ensure_private_job_dir(job_dir: Path) -> Path:
    dir_fd, canonical = open_dir_no_symlinks(
        job_dir,
        context="job output",
        allow_create=True,
        create_mode=private_dir_mode,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        os.fchmod(dir_fd, private_dir_mode)
    finally:
        os.close(dir_fd)
    return canonical


def run_harbor_with_optional_log(
    cmd: Sequence[str],
    child_env: Mapping[str, str],
    *,
    cwd: Path,
    log_path: Path | None,
) -> int:
    if log_path is None:
        return subprocess.run(
            cmd,
            env=child_env,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            check=False,
        ).returncode
    case_fd, canonical_case = open_dir_no_symlinks(
        log_path.parent,
        context="harbor log",
        allow_create=True,
        create_mode=private_dir_mode,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    log_fd = -1
    try:
        os.fchmod(case_fd, private_dir_mode)
        try:
            log_fd = os.open(
                log_path.name,
                safe_write_flags,
                private_file_mode,
                dir_fd=case_fd,
            )
        except OSError as err:
            if is_eloop_error(err):
                raise ValueError(
                    f"symlink refused in harbor log: {canonical_case / log_path.name}"
                ) from err
            raise
        os.fchmod(log_fd, private_file_mode)
        with os.fdopen(
            log_fd,
            "w",
            encoding="utf-8",
        ) as log_file:
            log_fd = -1
            proc = subprocess.run(
                cmd,
                env=child_env,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return proc.returncode
    finally:
        if log_fd >= 0:
            os.close(log_fd)
        os.close(case_fd)


def format_exception(exc: object) -> str | None:
    match exc:
        case None:
            return None
        case dict():
            exc_dict = cast(dict[str, object], exc)
            exc_type = exc_dict.get("exception_type")
            exc_msg = exc_dict.get("exception_message")
            raw = (
                f"{exc_type}: {exc_msg}"
                if exc_type is not None and exc_msg
                else str(exc_type)
                if exc_type is not None
                else str(exc_dict)
            )
            return sanitize_terminal_text(raw, max_chars=512)
        case _:
            return sanitize_terminal_text(str(exc), max_chars=512)


def extract_reward_float(reward: dict[str, object] | None) -> float | None:
    if reward is None:
        return None
    match reward.get("reward"):
        case bool():
            return None
        case int() | float() as value:
            return float(value)
        case _:
            return None
