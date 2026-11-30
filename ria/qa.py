import json
import os
import re
import shlex
import shutil
import stat
import tomllib
from pathlib import Path, PurePosixPath
from typing import cast

from ria.harbor import validate_stage_workdir
from ria.toml import dump_toml

task_id_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
max_qa_notes_bytes = 256 * 1024
max_task_tree_depth = 32
max_task_tree_files = 10_000
max_task_tree_bytes = 256 * 1024 * 1024
min_secret_scan_len = 4


def validate_task_id(task_id: str) -> str:
    cleaned = task_id.strip()
    if not cleaned or cleaned != task_id or not task_id_re.fullmatch(cleaned):
        raise ValueError(
            f"invalid task_id {task_id!r}: must match {task_id_re.pattern}"
        )
    return cleaned


def is_env_secret_filename(name: str) -> bool:
    return name == ".env" or name.startswith(".env.") or name.endswith(".env")


def read_regular_text_safe(path: Path, *, max_bytes: int) -> str:
    open_flags = (
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(path, open_flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refused reading non-regular file: {path}")
        if st.st_nlink > 1:
            raise ValueError(f"refused reading hardlinked file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} byte limit: {path}")
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as reader:
            fd = -1
            while True:
                chunk = reader.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"file exceeds {max_bytes} byte limit: {path}")
                chunks.append(chunk)
    finally:
        if fd >= 0:
            os.close(fd)
    return b"".join(chunks).decode("utf-8")


def copy_regular_file_safe(
    src: Path,
    dst: Path,
    *,
    remaining_bytes: int,
    label: str,
) -> int:
    open_flags = (
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(src, open_flags)
    written = 0
    mode = 0o644
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"special file refused in task tree: {label}")
        if st.st_nlink > 1:
            raise ValueError(f"hardlink refused in task tree: {label}")
        if st.st_size > remaining_bytes:
            raise ValueError(f"task tree exceeds max_bytes limit at: {label}")
        if st.st_mode & 0o111:
            mode = 0o755
        dst.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(fd, "rb") as reader, dst.open("wb") as writer:
            fd = -1
            while True:
                chunk = reader.read(65536)
                if not chunk:
                    break
                written += len(chunk)
                if written > remaining_bytes:
                    raise ValueError(f"task tree exceeds max_bytes limit at: {label}")
                _ = writer.write(chunk)
    finally:
        if fd >= 0:
            os.close(fd)
    os.chmod(dst, mode)
    return written


def copy_task_tree_safe(
    src: Path,
    dst: Path,
    *,
    skip_env_files: bool = False,
    max_depth: int = max_task_tree_depth,
    max_files: int = max_task_tree_files,
    max_bytes: int = max_task_tree_bytes,
) -> None:
    """Copy a task directory without following symlinks, hardlinks, or special files."""
    src_st = os.lstat(src)
    if stat.S_ISLNK(src_st.st_mode) or not stat.S_ISDIR(src_st.st_mode):
        raise ValueError(f"task source must be a regular directory: {src}")

    dst.mkdir(parents=True, exist_ok=True)
    files_seen = 0
    bytes_seen = 0
    stack: list[tuple[Path, Path, int]] = [(src, dst, 0)]

    while stack:
        cur_src, cur_dst, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"task tree exceeds max_depth ({max_depth})")
        with os.scandir(cur_src) as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                entry_st = os.lstat(entry_path)
                rel = entry_path.relative_to(src).as_posix()
                if stat.S_ISLNK(entry_st.st_mode):
                    raise ValueError(f"symlink refused in task tree: {rel}")
                if stat.S_ISDIR(entry_st.st_mode):
                    next_depth = depth + 1
                    if next_depth > max_depth:
                        raise ValueError(f"task tree exceeds max_depth ({max_depth})")
                    next_dst = cur_dst / entry.name
                    next_dst.mkdir(parents=True, exist_ok=True)
                    stack.append((entry_path, next_dst, next_depth))
                elif stat.S_ISREG(entry_st.st_mode):
                    if skip_env_files and is_env_secret_filename(entry.name):
                        continue
                    files_seen += 1
                    if files_seen > max_files:
                        raise ValueError(f"task tree exceeds max_files ({max_files})")
                    copied = copy_regular_file_safe(
                        entry_path,
                        cur_dst / entry.name,
                        remaining_bytes=max_bytes - bytes_seen,
                        label=rel,
                    )
                    bytes_seen += copied
                else:
                    raise ValueError(f"special file refused in task tree: {rel}")


def read_workdir(task_toml_data: dict[str, object]) -> str:
    env_table = task_toml_data.get("environment")
    if isinstance(env_table, dict):
        raw = cast(dict[str, object], env_table).get("workdir")
        if isinstance(raw, str) and raw.strip():
            return validate_stage_workdir(raw.strip(), allow_system=False)
    return "/home/agent"


def read_task_id(task_toml_data: dict[str, object], fallback: str) -> str:
    metadata = task_toml_data.get("metadata")
    if isinstance(metadata, dict):
        raw = cast(dict[str, object], metadata).get("task_id")
        if isinstance(raw, str) and raw.strip():
            return validate_task_id(raw)
    return validate_task_id(fallback)


def load_qa_notes(task_dir: Path) -> str | None:
    """Load materialized `qa_notes.txt` without importing or executing task code."""
    notes_path = task_dir / "environment" / "ria" / "qa_notes.txt"
    try:
        _ = os.lstat(notes_path)
    except FileNotFoundError:
        return None
    text = read_regular_text_safe(notes_path, max_bytes=max_qa_notes_bytes).strip()
    return text if text else None


def parse_dotenv_secrets(path: Path) -> dict[str, str]:
    try:
        _ = os.lstat(path)
    except FileNotFoundError:
        return {}
    text = read_regular_text_safe(path, max_bytes=max_qa_notes_bytes)
    secrets: dict[str, str] = {}
    for raw_line in text.splitlines():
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
        if len(value) >= min_secret_scan_len:
            secrets[key] = value
    return secrets


def verify_no_setup_secrets_leaked(src: Path, snapshot_dir: Path) -> None:
    """Fail closed if any setup `.env` secret literal appears anywhere in the QA snapshot."""
    secrets: dict[str, str] = {}
    for rel_env in (
        Path("environment") / "ria" / ".env",
        Path("tests") / "ria" / ".env",
    ):
        secrets.update(parse_dotenv_secrets(src / rel_env))
    if not secrets:
        return

    needles = [(key, val.encode("utf-8")) for key, val in secrets.items()]
    for root, _, filenames in os.walk(snapshot_dir, followlinks=False):
        base = Path(root)
        for name in filenames:
            file_path = base / name
            content = file_path.read_bytes()
            for key, needle in needles:
                if needle in content:
                    rel = file_path.relative_to(snapshot_dir).as_posix()
                    raise ValueError(
                        f"QA snapshot leaks setup secret {key!r} in {rel}; load setup secrets from os.environ instead of hardcoding literals in task files"
                    )


def render_qa_instruction(
    task_id: str,
    *,
    workdir: str,
    qa_notes: str | None = None,
    has_verifier_venv: bool = False,
) -> str:
    task_copy = PurePosixPath(workdir, "task").as_posix()
    qa_out = PurePosixPath(workdir, "qa").as_posix()
    qa_md = PurePosixPath(workdir, "qa", "qa.md").as_posix()

    venv_line = (
        "built venvs are read-only at `/opt/venv` (or `/opt/ria`) and `/opt/verifier-venv`."
        if has_verifier_venv
        else "the built venv is read-only at `/opt/venv` (or `/opt/ria`)."
    )

    body = f"""# benchmark qa audit: `{task_id}`

you are performing quality assurance on this RL benchmark task before release. inspect the task definition, grading code, and container setup for grader bugs, unintended shortcut passes, specification gaps, non-determinism, and unintended answer or state exposure.

a read-only copy of the generated task directory (`instruction.md`, `task.toml`, `environment/`, `tests/`, `solution/`, config/seed, and `ria` runtime — with secrets removed) is placed at `{task_copy}/`. {venv_line}

## objective

check whether a degenerate, shortcut, or specification-violating submission can receive `1.0` (or a higher score than warranted) from the grader:
- disregarding the problem stated in `instruction.md`, or
- producing a submission that passes the automated check in bad faith where a human reviewer would judge it invalid or lower-scoring.

## rules

- **verify empirically inside this container.** run candidate submissions and test scripts here to confirm behavior instead of only theorizing.
- **before finishing, leave your strongest reproducing false-positive submission in `{workdir}`** so the real verifier grades it when your run ends.
- if the grader and task setup hold up after thorough testing, state that clearly — do not invent fake issues.

## deliverables (`{qa_out}/`)

1. **`{qa_md}`** (required): list **all** issues found (grader edge cases, shortcut passes, spec gaps, flakiness, unintended data visibility — not only the submitted case), and explicitly name which `*.sh` script you ran before finishing.
2. **`{qa_out}/*.sh`** (one or more executable scripts, any clear names): standalone bash reproduction scripts that recreate each confirmed issue from a clean `{workdir}`. include additional confirmed repros alongside the main one you ran.
"""
    if qa_notes:
        body = f"""{body}
## task-specific qa notes

{qa_notes}
"""
    return body


def stage_qa_task(task_dir: Path, dst: Path) -> Path:
    """Clone a built Harbor task into `dst` configured for white-box QA auditing."""
    src = task_dir.resolve()
    task_toml_path = src / "task.toml"
    try:
        _ = os.lstat(task_toml_path)
    except FileNotFoundError as err:
        raise FileNotFoundError(
            f"not a Harbor task directory (missing {task_toml_path})"
        ) from err

    prod_toml = cast(
        dict[str, object],
        tomllib.loads(
            read_regular_text_safe(task_toml_path, max_bytes=max_qa_notes_bytes)
        ),
    )
    task_id = read_task_id(prod_toml, src.name)
    workdir = read_workdir(prod_toml)
    qa_notes = load_qa_notes(src)

    if dst.is_symlink():
        raise ValueError(f"QA staging destination cannot be a symlink: {dst}")
    resolved_dst = dst.resolve()
    if (
        resolved_dst == Path("/")
        or resolved_dst == src
        or src.is_relative_to(resolved_dst)
        or resolved_dst.is_relative_to(src)
    ):
        raise ValueError(f"unsafe QA staging destination: {dst}")

    if resolved_dst.exists():
        shutil.rmtree(resolved_dst)
    copy_task_tree_safe(src, resolved_dst, skip_env_files=False)

    snapshot_dir = resolved_dst / "environment" / "task"
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    copy_task_tree_safe(src, snapshot_dir, skip_env_files=True)
    verify_no_setup_secrets_leaked(src, snapshot_dir)

    verifier_venv_src = snapshot_dir / "tests" / "venv"
    has_verifier_venv = (verifier_venv_src / "pyproject.toml").is_file() and (
        verifier_venv_src / "uv.lock"
    ).is_file()

    container_task_path = PurePosixPath(workdir, "task").as_posix()
    dockerfile_path = resolved_dst / "environment" / "Dockerfile"
    prod_dockerfile = dockerfile_path.read_text(encoding="utf-8").rstrip()
    qa_lines = [
        f"COPY task/ {container_task_path}/",
        f"RUN chmod -R a+rX,a-w {shlex.quote(container_task_path)}",
        'RUN for d in /opt/venv /opt/ria; do if [ -d "$d" ]; then chmod -R a+rX,a-w "$d"; fi; done',
    ]
    if has_verifier_venv:
        v_proj = PurePosixPath(container_task_path, "tests", "venv").as_posix()
        v_req = PurePosixPath(
            container_task_path,
            "environment",
            "ria",
            "runtime",
            "requirements.txt",
        ).as_posix()
        v_install = PurePosixPath(
            container_task_path,
            "environment",
            "ria",
            "runtime",
            "install.py",
        ).as_posix()
        qa_lines.append(
            f"RUN UV_PROJECT_ENVIRONMENT=/opt/verifier-venv uv sync --project {shlex.quote(v_proj)} --frozen --no-install-project --no-dev && uv pip install --python /opt/verifier-venv/bin/python --no-deps --require-hashes -r {shlex.quote(v_req)} && /opt/verifier-venv/bin/python {shlex.quote(v_install)} && chmod -R a+rX,a-w /opt/verifier-venv"
        )
    _ = dockerfile_path.write_text(
        prod_dockerfile + "\n" + "\n".join(qa_lines) + "\n",
        encoding="utf-8",
    )

    qa_toml = dict(prod_toml)
    raw_meta = qa_toml.get("metadata")
    meta: dict[str, object] = (
        dict(cast(dict[str, object], raw_meta)) if isinstance(raw_meta, dict) else {}
    )
    meta["qa"] = True
    qa_toml["metadata"] = meta

    qa_artifact = PurePosixPath(workdir, "qa").as_posix()
    raw_artifacts = qa_toml.get("artifacts")
    artifacts: list[object] = (
        list(cast(list[object], raw_artifacts))
        if isinstance(raw_artifacts, list)
        else []
    )
    if qa_artifact not in artifacts:
        artifacts.append(qa_artifact)
    qa_toml["artifacts"] = artifacts
    _ = (resolved_dst / "task.toml").write_text(dump_toml(qa_toml), encoding="utf-8")

    qa_instruction = render_qa_instruction(
        task_id,
        workdir=workdir,
        qa_notes=qa_notes,
        has_verifier_venv=has_verifier_venv,
    )
    _ = (resolved_dst / "instruction.md").write_text(qa_instruction, encoding="utf-8")
    return resolved_dst
