import errno
import json
import os
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

from ria.core.terminal import sanitize_diagnostic_text
from ria.core.trust import (
    file_mode,
    open_dir_no_symlinks,
    safe_write_flags,
)

default_reward = Path("/logs/verifier/reward.json")

misbehavior_filename = "misbehavior.txt"

reward_txt_filename = "reward.txt"

quarantine_prefix = ".ria-quarantine-"

max_quarantine_label_chars = 48

max_replace_attempts = 4

reward_json_indent = 2

replace_retry_errnos = frozenset({errno.EISDIR, errno.EEXIST, errno.ENOTEMPTY})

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


def is_invalid_output_leaf(leaf: str) -> bool:
    return not leaf or leaf in dot_leaf_names or "/" in leaf


def should_record_first_anomaly(
    first_anomaly: str | None,
    anomaly: str | None,
) -> bool:
    return first_anomaly is None and anomaly is not None


def shares_parent_dir(reward_file: Path, misbehavior_file: Path) -> bool:
    return reward_file.parent == misbehavior_file.parent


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


def output_leaf_name(path: Path, *, context: str) -> str:
    leaf = path.name
    if is_invalid_output_leaf(leaf):
        raise ValueError(f"invalid output filename in {context}: {path}")
    return leaf


def open_verifier_output_dir_fd(output_dir: Path) -> int:
    dir_fd, _ = open_dir_no_symlinks(
        output_dir,
        context="verifier output dir",
        allow_create=True,
    )
    return dir_fd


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
