import shlex
import shutil
import tomllib
from pathlib import Path, PurePosixPath
from typing import cast

from ria.codegen import resolve_task_class
from ria.toml import dump_toml


def read_workdir(task_toml_data: dict[str, object]) -> str:
    env_table = task_toml_data.get("environment")
    if isinstance(env_table, dict):
        raw = cast(dict[str, object], env_table).get("workdir")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return "/home/agent"


def read_task_id(task_toml_data: dict[str, object], fallback: str) -> str:
    metadata = task_toml_data.get("metadata")
    if isinstance(metadata, dict):
        raw = cast(dict[str, object], metadata).get("task_id")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return fallback


def parse_task_spec_from_healthcheck(task_toml_data: dict[str, object]) -> str | None:
    env_table = task_toml_data.get("environment")
    if not isinstance(env_table, dict):
        return None
    hc = cast(dict[str, object], env_table).get("healthcheck")
    if not isinstance(hc, dict):
        return None
    cmd = cast(dict[str, object], hc).get("command")
    if not isinstance(cmd, str):
        return None
    parts = shlex.split(cmd)
    for idx, token in enumerate(parts):
        if token == "--task" and idx + 1 < len(parts):
            return parts[idx + 1]
    return None


def load_qa_notes(
    task_dir: Path,
    task_toml_data: dict[str, object],
    task_id: str,
) -> str | None:
    """Load optional `task.qa()` notes from a built task directory."""
    spec = parse_task_spec_from_healthcheck(task_toml_data)
    if spec is None or not spec.startswith("/ria/src/"):
        return None
    rel_spec = spec.removeprefix("/ria/src/")
    if ":" in rel_spec:
        rel_path, cls_name = rel_spec.rsplit(":", 1)
        local_path = task_dir / "environment" / "ria" / "src" / rel_path
        local_spec = f"{local_path}:{cls_name}"
    else:
        local_spec = str(task_dir / "environment" / "ria" / "src" / rel_spec)

    config_path = task_dir / "environment" / "ria" / f"{task_id}.json"
    if not config_path.is_file():
        return None

    task_cls = resolve_task_class(local_spec)
    item = task_cls.load_config(config_path)
    notes = item.qa()
    if notes is None or not notes.strip():
        return None
    return notes.strip()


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


def strip_env_secrets(root: Path) -> None:
    for env_file in list(root.rglob(".env")):
        if env_file.is_file() or env_file.is_symlink():
            env_file.unlink()


def stage_qa_task(task_dir: Path, dst: Path) -> Path:
    """Clone a built Harbor task into `dst` configured for white-box QA auditing."""
    src = task_dir.resolve()
    task_toml_path = src / "task.toml"
    if not task_toml_path.is_file():
        raise FileNotFoundError(
            f"not a Harbor task directory (missing {task_toml_path})"
        )

    prod_toml = cast(
        dict[str, object],
        tomllib.loads(task_toml_path.read_text(encoding="utf-8")),
    )
    task_id = read_task_id(prod_toml, src.name)
    workdir = read_workdir(prod_toml)
    qa_notes = load_qa_notes(src, prod_toml, task_id)

    if dst.exists():
        shutil.rmtree(dst)
    _ = shutil.copytree(src, dst)

    snapshot_dir = dst / "environment" / "task"
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    _ = shutil.copytree(src, snapshot_dir)
    strip_env_secrets(snapshot_dir)

    verifier_venv_src = snapshot_dir / "tests" / "venv"
    has_verifier_venv = (verifier_venv_src / "pyproject.toml").is_file() and (
        verifier_venv_src / "uv.lock"
    ).is_file()

    container_task_path = PurePosixPath(workdir, "task").as_posix()
    dockerfile_path = dst / "environment" / "Dockerfile"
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
    _ = (dst / "task.toml").write_text(dump_toml(qa_toml), encoding="utf-8")

    qa_instruction = render_qa_instruction(
        task_id,
        workdir=workdir,
        qa_notes=qa_notes,
        has_verifier_venv=has_verifier_venv,
    )
    _ = (dst / "instruction.md").write_text(qa_instruction, encoding="utf-8")
    return dst
