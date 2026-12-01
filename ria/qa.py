import os
import shlex
import shutil
import stat
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import cast

from ria.codegen import qa_notes_rel_path, render_venv_sync_run
from ria.fs import (
    copy_tree_checked,
    load_task_toml,
    max_metadata_file_bytes,
    parse_dotenv,
    read_regular_text,
    task_id_from_toml,
    tree_limits,
    validate_task_id,
)
from ria.harbor import default_agent_workdir, validate_stage_workdir
from ria.toml import dump_toml

max_task_tree_depth = 32
max_task_tree_files = 10_000
max_task_tree_dirs = 2_000
max_task_tree_bytes = 256 * 1024 * 1024
min_secret_scan_len = 4
qa_mirror_rel_dir = PurePosixPath("environment") / "task"
setup_env_rel_paths = (
    Path("environment") / "ria" / ".env",
    Path("tests") / "ria" / ".env",
)
mirror_dockerfile_rel_paths = (
    Path("environment") / "Dockerfile",
    Path("tests") / "Dockerfile",
)
dotenv_copy_directive = "COPY ria/.env /ria/.env"


def is_env_secret_filename(name: str) -> bool:
    return name == ".env" or name.startswith(".env.") or name.endswith(".env")


def copy_task_tree_safe(
    src: Path,
    dst: Path,
    *,
    skip_env_files: bool = False,
    skip_dir: Callable[[PurePosixPath], bool] | None = None,
    max_depth: int = max_task_tree_depth,
    max_files: int = max_task_tree_files,
    max_dirs: int = max_task_tree_dirs,
    max_bytes: int = max_task_tree_bytes,
) -> None:
    """Copy a task directory without following symlinks, hardlinks, or special files."""
    src_st = os.lstat(src)
    if stat.S_ISLNK(src_st.st_mode) or not stat.S_ISDIR(src_st.st_mode):
        raise ValueError(f"task source must be a regular directory: {src}")
    copy_tree_checked(
        src,
        dst,
        limits=tree_limits(
            max_depth=max_depth,
            max_files=max_files,
            max_dirs=max_dirs,
            max_bytes=max_bytes,
        ),
        context="task tree",
        skip_file=is_env_secret_filename if skip_env_files else None,
        skip_dir=skip_dir,
        preserve_exec=True,
    )


def read_workdir(task_toml_data: Mapping[str, object]) -> str:
    env_table = task_toml_data.get("environment")
    if isinstance(env_table, Mapping):
        raw = cast(Mapping[str, object], env_table).get("workdir")
        if isinstance(raw, str) and raw.strip():
            return validate_stage_workdir(raw.strip(), allow_system=False)
    return default_agent_workdir


def load_qa_notes(task_dir: Path) -> str | None:
    """Load materialized `qa_notes.txt` without importing or executing task code."""
    notes_path = task_dir / qa_notes_rel_path
    try:
        _ = os.lstat(notes_path)
    except FileNotFoundError:
        return None
    text = read_regular_text(
        notes_path, max_bytes=max_metadata_file_bytes, context="qa notes"
    ).strip()
    return text if text else None


def parse_dotenv_secrets(path: Path) -> dict[str, str]:
    try:
        _ = os.lstat(path)
    except FileNotFoundError:
        return {}
    text = read_regular_text(path, max_bytes=max_metadata_file_bytes, context="dotenv")
    return {
        key: value
        for key, value in parse_dotenv(text).items()
        if len(value) >= min_secret_scan_len
    }


def verify_no_setup_secrets_leaked(src: Path, snapshot_dir: Path) -> None:
    """Fail closed if any setup `.env` secret literal appears anywhere in the QA snapshot."""
    secrets: dict[str, str] = {}
    for rel_env in setup_env_rel_paths:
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


def strip_dotenv_copy_directives(snapshot_dir: Path) -> None:
    for rel in mirror_dockerfile_rel_paths:
        dockerfile_path = snapshot_dir / rel
        if not dockerfile_path.is_file():
            continue
        kept = [
            line
            for line in dockerfile_path.read_text(encoding="utf-8").splitlines()
            if line.strip() != dotenv_copy_directive
        ]
        _ = dockerfile_path.write_text("\n".join(kept) + "\n", encoding="utf-8")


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


def prepare_clean_qa_destination(src: Path, dst: Path) -> Path:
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
    return resolved_dst


def is_qa_mirror_dir(rel: PurePosixPath) -> bool:
    return rel == qa_mirror_rel_dir


def mirror_task_without_secrets(resolved_dst: Path) -> Path:
    snapshot_dir = resolved_dst / "environment" / "task"
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    copy_task_tree_safe(
        resolved_dst,
        snapshot_dir,
        skip_env_files=True,
        skip_dir=is_qa_mirror_dir,
    )
    strip_dotenv_copy_directives(snapshot_dir)
    verify_no_setup_secrets_leaked(resolved_dst, snapshot_dir)
    return snapshot_dir


def has_verifier_venv_files(snapshot_dir: Path) -> bool:
    verifier_venv_src = snapshot_dir / "tests" / "venv"
    return (verifier_venv_src / "pyproject.toml").is_file() and (
        verifier_venv_src / "uv.lock"
    ).is_file()


def append_qa_layers_to_dockerfile(
    resolved_dst: Path, *, workdir: str, has_verifier_venv: bool
) -> None:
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
        v_rt = PurePosixPath(
            container_task_path, "environment", "ria", "runtime"
        ).as_posix()
        sync_cmd = render_venv_sync_run(
            "/opt/verifier-venv", project_dir=v_proj, runtime_dir=v_rt
        )
        qa_lines.append(f"RUN {sync_cmd} && chmod -R a+rX,a-w /opt/verifier-venv")
    _ = dockerfile_path.write_text(
        prod_dockerfile + "\n" + "\n".join(qa_lines) + "\n",
        encoding="utf-8",
    )


def write_qa_task_toml(
    resolved_dst: Path,
    prod_toml: Mapping[str, object],
    *,
    workdir: str,
) -> None:
    qa_toml = dict(prod_toml)
    raw_meta = qa_toml.get("metadata")
    meta = dict(cast(dict[str, object], raw_meta)) if isinstance(raw_meta, dict) else {}
    meta["qa"] = True
    qa_toml["metadata"] = meta

    qa_artifact = PurePosixPath(workdir, "qa").as_posix()
    raw_artifacts = qa_toml.get("artifacts")
    artifacts = (
        list(cast(list[object], raw_artifacts))
        if isinstance(raw_artifacts, list)
        else []
    )
    if qa_artifact not in artifacts:
        artifacts.append(qa_artifact)
    qa_toml["artifacts"] = artifacts
    _ = (resolved_dst / "task.toml").write_text(dump_toml(qa_toml), encoding="utf-8")


def write_qa_instruction(
    resolved_dst: Path,
    task_id: str,
    *,
    workdir: str,
    qa_notes: str | None,
    has_verifier_venv: bool,
) -> None:
    qa_instruction = render_qa_instruction(
        task_id,
        workdir=workdir,
        qa_notes=qa_notes,
        has_verifier_venv=has_verifier_venv,
    )
    _ = (resolved_dst / "instruction.md").write_text(qa_instruction, encoding="utf-8")


def stage_qa_task(task_dir: Path, dst: Path) -> Path:
    """Clone a built Harbor task into `dst` configured for white-box QA auditing."""
    src = task_dir.resolve()
    resolved_dst = prepare_clean_qa_destination(src, dst)
    copy_task_tree_safe(src, resolved_dst, skip_env_files=False)

    prod_toml = load_task_toml(resolved_dst)
    task_id = task_id_from_toml(prod_toml, fallback=src.name)
    workdir = read_workdir(prod_toml)
    qa_notes = load_qa_notes(resolved_dst)

    snapshot_dir = mirror_task_without_secrets(resolved_dst)
    has_verifier_venv = has_verifier_venv_files(snapshot_dir)

    append_qa_layers_to_dockerfile(
        resolved_dst, workdir=workdir, has_verifier_venv=has_verifier_venv
    )
    write_qa_task_toml(resolved_dst, prod_toml, workdir=workdir)
    write_qa_instruction(
        resolved_dst,
        task_id,
        workdir=workdir,
        qa_notes=qa_notes,
        has_verifier_venv=has_verifier_venv,
    )
    return resolved_dst


def stage_qa_task_in_tempdir(task_dir: Path, task_id: str, tmp_root: str) -> Path:
    root_path = Path(tmp_root).resolve()
    safe_id = validate_task_id(task_id)
    dst = (root_path / safe_id).resolve()
    if dst.parent != root_path:
        raise ValueError(f"QA staging path escaped temporary directory: {dst}")
    return stage_qa_task(task_dir, dst)
