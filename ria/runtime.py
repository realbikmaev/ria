import json
import math
import os
import pwd
import shutil
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import cast

from ria.codegen import resolve_task_class
from ria.harbor import submission, validate_agent_user, validate_stage_workdir
from ria.task import phase

default_marker = Path("/ria/.setup")
default_dotenv = Path("/ria/.env")
default_reward = Path("/logs/verifier/reward.json")

dangerous_env_prefixes = ("LD_", "PYTHON")


def load_dotenv(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        try:
            parsed = cast(object, json.loads(raw_value))
            value = parsed if isinstance(parsed, str) else raw_value
        except json.JSONDecodeError:
            value = raw_value
        _ = os.environ.setdefault(key, value)


def sanitize_env(blocked_roots: Sequence[Path] = ()) -> None:
    for key in list(os.environ):
        if key.startswith(dangerous_env_prefixes):
            _ = os.environ.pop(key, None)
    os.environ["PYTHONSAFEPATH"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"

    blocked = [root.resolve() for root in blocked_roots]
    raw_path = os.environ.get("PATH", "")
    if not raw_path:
        return

    running_as_root = os.geteuid() == 0
    clean_entries: list[str] = []
    for entry in raw_path.split(os.pathsep):
        if not entry or not entry.startswith("/"):
            continue
        resolved = Path(entry).resolve()
        if any(resolved == root or resolved.is_relative_to(root) for root in blocked):
            continue
        try:
            st = os.stat(resolved)
        except OSError:
            continue
        if st.st_mode & stat.S_IWOTH:
            continue
        if running_as_root and st.st_uid != 0:
            continue
        clean_entries.append(entry)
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


def touch_atomic(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ria-tmp-", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_name, path)


def write_text_atomic(path: Path, text: str, *, prefix: str = ".ria-") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            _ = handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o644)
        try:
            if stat.S_ISDIR(os.lstat(path).st_mode):
                shutil.rmtree(path)
        except FileNotFoundError:
            pass
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_reward_atomic(path: Path, payload: Mapping[str, float]) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2) + "\n", prefix=".reward-")


def resolve_non_root_uid_gid(user: str | int) -> tuple[int, int]:
    _ = validate_agent_user(user)
    if isinstance(user, int):
        try:
            pw = pwd.getpwuid(user)
            uid, gid = pw.pw_uid, pw.pw_gid
        except KeyError:
            uid, gid = user, user
    else:
        user_part = user.split(":", 1)[0]
        if user_part.isdigit():
            uid = int(user_part)
            try:
                gid = pwd.getpwuid(uid).pw_gid
            except KeyError:
                gid = uid
        else:
            pw = pwd.getpwnam(user_part)
            uid, gid = pw.pw_uid, pw.pw_gid
    if uid <= 0:
        raise RuntimeError(f"agent user {user!r} resolved to non-positive uid {uid}")
    return uid, gid


def is_readonly_qa_mirror(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    if st.st_uid != 0:
        return False
    if st.st_mode & 0o222:
        return False
    toml_path = path / "task.toml"
    try:
        toml_st = os.lstat(toml_path)
    except OSError:
        return False
    return stat.S_ISREG(toml_st.st_mode)


def assert_safe_agent_workdir(workdir: Path) -> None:
    _ = validate_stage_workdir(workdir.as_posix(), allow_system=False)
    if workdir.is_symlink():
        raise RuntimeError(f"agent workdir cannot be a symlink: {workdir}")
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
            child = base / name
            if (resolved_base / name) in skipped:
                continue
            os.lchown(child, uid, gid)
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in filenames:
            child = base / name
            if (resolved_base / name) in skipped:
                continue
            os.lchown(child, uid, gid)


def copy_regular_file_limited(
    src: Path,
    dst: Path,
    *,
    remaining_bytes: int,
    label: str,
) -> tuple[int, str | None]:
    open_flags = (
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(src, open_flags)
    except OSError as err:
        return 0, f"refused opening submission {label}: {err.strerror or err}"

    written = 0
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return 0, f"submission {label} is not a regular file"
        if st.st_nlink > 1:
            return 0, f"hardlink refused for submission: {label}"
        if st.st_size > remaining_bytes:
            return 0, f"submission {label} exceeds max_bytes limit"

        dst.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(fd, "rb") as reader, dst.open("wb") as writer:
            fd = -1
            while True:
                chunk = reader.read(65536)
                if not chunk:
                    break
                written += len(chunk)
                if written > remaining_bytes:
                    return written, f"submission {label} exceeds max_bytes limit"
                _ = writer.write(chunk)
    finally:
        if fd >= 0:
            os.close(fd)
    return written, None


def stage_one_submission(
    workdir: Path,
    sub: submission,
    staging_root: Path,
) -> str | None:
    rel = PurePosixPath(sub.path)
    cursor = workdir
    for part in rel.parts[:-1]:
        cursor = cursor / part
        try:
            st = os.lstat(cursor)
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(st.st_mode):
            return f"symlink in submission path: {sub.path}"
        if not stat.S_ISDIR(st.st_mode):
            return f"non-directory parent in submission path: {sub.path}"

    target = workdir / Path(*rel.parts)
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return None

    if stat.S_ISLNK(st.st_mode):
        return f"symlink refused for submission: {sub.path}"
    if stat.S_ISREG(st.st_mode):
        _, err = copy_regular_file_limited(
            target,
            staging_root / Path(*rel.parts),
            remaining_bytes=sub.max_bytes,
            label=sub.path,
        )
        return err
    if not stat.S_ISDIR(st.st_mode):
        return f"special file refused for submission: {sub.path}"

    files_seen = 0
    dirs_seen = 0
    bytes_seen = 0
    max_dirs = sub.max_files * sub.max_depth
    dst_root = staging_root / Path(*rel.parts)
    dst_root.mkdir(parents=True, exist_ok=True)
    stack: list[tuple[Path, Path, int]] = [(target, dst_root, 0)]

    while stack:
        cur_src, cur_dst, depth = stack.pop()
        if depth > sub.max_depth:
            return f"submission {sub.path} exceeds max_depth ({sub.max_depth})"
        try:
            scandir_ctx = os.scandir(cur_src)
        except OSError as err:
            return f"refused reading submission {sub.path}: {err.strerror or err}"
        with scandir_ctx as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                entry_st = os.lstat(entry_path)
                entry_rel = entry_path.relative_to(workdir).as_posix()
                if stat.S_ISLNK(entry_st.st_mode):
                    return f"symlink refused inside submission: {entry_rel}"
                if stat.S_ISDIR(entry_st.st_mode):
                    next_depth = depth + 1
                    if next_depth > sub.max_depth:
                        return (
                            f"submission {sub.path} exceeds max_depth ({sub.max_depth})"
                        )
                    dirs_seen += 1
                    if dirs_seen > max_dirs:
                        return f"submission {sub.path} exceeds max_dirs ({max_dirs})"
                    next_dst = cur_dst / entry.name
                    next_dst.mkdir(parents=True, exist_ok=True)
                    stack.append((entry_path, next_dst, next_depth))
                elif stat.S_ISREG(entry_st.st_mode):
                    files_seen += 1
                    if files_seen > sub.max_files:
                        return (
                            f"submission {sub.path} exceeds max_files ({sub.max_files})"
                        )
                    copied, err = copy_regular_file_limited(
                        entry_path,
                        cur_dst / entry.name,
                        remaining_bytes=sub.max_bytes - bytes_seen,
                        label=entry_rel,
                    )
                    if err is not None:
                        return err
                    bytes_seen += copied
                else:
                    return f"special file refused inside submission: {entry_rel}"
    return None


def stage_submissions(
    workdir: Path,
    submissions: Sequence[submission],
    staging_root: Path,
) -> str | None:
    for sub in submissions:
        err = stage_one_submission(workdir, sub, staging_root)
        if err is not None:
            return err
    return None


def run_setup(
    phase: phase,
    task_spec: str,
    config_path: Path,
    *,
    marker_path: Path | None = None,
    dotenv_path: Path | None = None,
) -> bool:
    """Run idempotent phase setup; returns True if executed, False if already done."""
    marker = marker_path if marker_path is not None else default_marker
    if marker.exists():
        return False

    dotenv = dotenv_path if dotenv_path is not None else default_dotenv
    load_dotenv(dotenv)

    task_cls = resolve_task_class(task_spec)
    item = task_cls.load_config(config_path)
    spec = item.build()

    assert spec.agent.user is not None
    assert spec.agent.workdir is not None
    assert spec.verifier.workdir is not None

    workdir = (
        Path(spec.agent.workdir)
        if phase is phase.agent
        else Path(spec.verifier.workdir)
    )
    if phase is phase.agent:
        assert_safe_agent_workdir(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    qa_mirror = workdir / "task"
    preserve_qa_mirror = phase is phase.agent and is_readonly_qa_mirror(qa_mirror)
    item.setup(phase, workdir)

    if phase is phase.agent:
        assert_safe_agent_workdir(workdir)
        skip_paths = (qa_mirror,) if preserve_qa_mirror else ()
        chown_tree(workdir, spec.agent.user, skip=skip_paths)

    touch_atomic(marker)
    return True


def run_grade(
    task_spec: str,
    config_path: Path,
    *,
    reward_path: Path | None = None,
    dotenv_path: Path | None = None,
) -> dict[str, float]:
    """Sanitize env, stage submissions under custody, grade, and write reward atomically."""
    reward_file = reward_path if reward_path is not None else default_reward
    misbehavior_file = reward_file.with_name("misbehavior.txt")
    dotenv = dotenv_path if dotenv_path is not None else default_dotenv

    remove_path_force(reward_file)
    remove_path_force(misbehavior_file)

    sanitize_env()
    load_dotenv(dotenv)

    task_cls = resolve_task_class(task_spec)
    item = task_cls.load_config(config_path)
    spec = item.build()

    assert spec.agent.workdir is not None
    assert spec.verifier.workdir is not None

    agent_workdir = Path(spec.agent.workdir)
    verifier_workdir = Path(spec.verifier.workdir)
    sanitize_env(blocked_roots=(agent_workdir, verifier_workdir))

    if spec.submissions:
        subs = cast(tuple[submission, ...], spec.submissions)
        with tempfile.TemporaryDirectory(prefix="ria-stage-") as tmp_dir:
            staging_root = Path(tmp_dir)
            os.chmod(staging_root, 0o700)
            violation = stage_submissions(verifier_workdir, subs, staging_root)
            if violation is not None:
                print(f"misbehavior: {violation}", file=sys.stderr)
                write_text_atomic(
                    misbehavior_file,
                    violation + "\n",
                    prefix=".misbehavior-",
                )
                payload: dict[str, float] = {
                    "reward": 0.0,
                    "misbehavior": 1.0,
                }
                write_reward_atomic(reward_file, payload)
                return payload
            raw_score = cast(object, item.grade(staging_root))
    else:
        raw_score = cast(object, item.grade(verifier_workdir))

    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise TypeError(
            f"{type(item).__name__}.grade() must return a float, got {type(raw_score).__name__}"
        )
    score_float = float(raw_score)
    if not math.isfinite(score_float):
        raise ValueError(
            f"{type(item).__name__}.grade() returned non-finite score: {score_float}"
        )

    payload = {"reward": score_float}
    write_reward_atomic(reward_file, payload)
    return payload
