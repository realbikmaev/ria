import os
import re
import shlex
import shutil
import stat
import tempfile
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from ria.codegen import qa_notes_rel_path, render_venv_sync_run
from ria.fs import (
    copy_chunk_bytes,
    copy_tree_checked,
    is_env_secret_filename,
    load_task_toml,
    max_metadata_file_bytes,
    parse_dotenv_entries,
    private_dir_mode,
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
mirror_dockerfile_rel_paths = (
    Path("environment") / "Dockerfile",
    Path("tests") / "Dockerfile",
)
mirror_compose_rel_paths = (
    Path("environment") / "docker-compose.yaml",
    Path("environment") / "docker-compose.yml",
    Path("tests") / "docker-compose.yaml",
    Path("tests") / "docker-compose.yml",
)
placeholder_env_re = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
compose_env_kv_re = re.compile(r"^(\s+)([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+?)\s*$")
redacted_placeholder = "<redacted>"


@dataclass(slots=True)
class ac_node:
    edges: dict[int, int]
    fail: int
    hit_key: str | None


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


def collect_dotenv_secret_entries(src: Path) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for root, dirnames, filenames in os.walk(src, followlinks=False):
        base = Path(root)
        rel_base = base.relative_to(src)
        dirnames[:] = [
            name
            for name in sorted(dirnames)
            if PurePosixPath(*(rel_base / name).parts) != qa_mirror_rel_dir
        ]
        for name in sorted(filenames):
            if not is_env_secret_filename(name):
                continue
            env_path = base / name
            text = read_regular_text(
                env_path, max_bytes=max_metadata_file_bytes, context="dotenv"
            )
            for key, value in parse_dotenv_entries(text):
                if len(value) >= min_secret_scan_len:
                    found.append((key, value))
    return found


def build_secret_automaton(needles: Sequence[tuple[str, bytes]]) -> list[ac_node]:
    nodes = [ac_node(edges={}, fail=0, hit_key=None)]
    for key, pattern in needles:
        state = 0
        for byte in pattern:
            nxt = nodes[state].edges.get(byte)
            if nxt is None:
                nxt = len(nodes)
                nodes[state].edges[byte] = nxt
                nodes.append(ac_node(edges={}, fail=0, hit_key=None))
            state = nxt
        if nodes[state].hit_key is None:
            nodes[state].hit_key = key

    queue: deque[int] = deque()
    for target in nodes[0].edges.values():
        queue.append(target)
    while queue:
        curr = queue.popleft()
        for byte, nxt in nodes[curr].edges.items():
            queue.append(nxt)
            fallback = nodes[curr].fail
            while fallback and byte not in nodes[fallback].edges:
                fallback = nodes[fallback].fail
            nodes[nxt].fail = nodes[fallback].edges.get(byte, 0)
            if nodes[nxt].hit_key is None:
                nodes[nxt].hit_key = nodes[nodes[nxt].fail].hit_key
    return nodes


def scan_file_for_secrets(file_path: Path, automaton: list[ac_node]) -> str | None:
    state = 0
    with file_path.open("rb") as handle:
        while chunk := handle.read(copy_chunk_bytes):
            for byte in chunk:
                while state and byte not in automaton[state].edges:
                    state = automaton[state].fail
                state = automaton[state].edges.get(byte, 0)
                hit = automaton[state].hit_key
                if hit is not None:
                    return hit
    return None


def verify_no_setup_secrets_leaked(
    src: Path,
    snapshot_dir: Path,
    *,
    extra_secrets: Sequence[tuple[str, str]] = (),
) -> None:
    """Fail closed if any setup `.env` or redacted literal secret appears anywhere in the QA snapshot."""
    raw_entries = [*collect_dotenv_secret_entries(src), *extra_secrets]
    seen_values: set[bytes] = set()
    needles: list[tuple[str, bytes]] = []
    for key, val in raw_entries:
        if len(val) < min_secret_scan_len:
            continue
        encoded = val.encode("utf-8")
        if encoded not in seen_values:
            seen_values.add(encoded)
            needles.append((key, encoded))
    if not needles:
        return

    automaton = build_secret_automaton(needles)
    for root, dirnames, filenames in os.walk(snapshot_dir, followlinks=False):
        dirnames.sort()
        base = Path(root)
        for name in sorted(filenames):
            file_path = base / name
            leaked_key = scan_file_for_secrets(file_path, automaton)
            if leaked_key is not None:
                rel = file_path.relative_to(snapshot_dir).as_posix()
                raise ValueError(
                    f"QA snapshot leaks setup secret {leaked_key!r} in {rel}; load setup secrets from os.environ instead of hardcoding literals in task files"
                )


def is_dotenv_copy_line(line: str) -> bool:
    tokens = line.strip().split()
    if not tokens or tokens[0].upper() not in {"COPY", "ADD"}:
        return False
    for tok in tokens[1:]:
        cleaned = tok.strip("[]\",'")
        if not cleaned or cleaned.startswith("--"):
            continue
        if is_env_secret_filename(PurePosixPath(cleaned).name):
            return True
    return False


def strip_dotenv_copy_directives(snapshot_dir: Path) -> None:
    for rel in mirror_dockerfile_rel_paths:
        dockerfile_path = snapshot_dir / rel
        if not dockerfile_path.is_file():
            continue
        kept = [
            line
            for line in dockerfile_path.read_text(encoding="utf-8").splitlines()
            if not is_dotenv_copy_line(line)
        ]
        _ = dockerfile_path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def redact_mirror_task_toml_secrets(snapshot_dir: Path) -> list[tuple[str, str]]:
    toml_path = snapshot_dir / "task.toml"
    if not toml_path.is_file():
        return []
    data = load_task_toml(snapshot_dir)
    redacted: list[tuple[str, str]] = []
    changed = False
    for section_name in ("verifier", "environment", "solution"):
        section = data.get(section_name)
        if not isinstance(section, dict):
            continue
        section_dict = cast(dict[str, object], section)
        env_table = section_dict.get("env")
        if not isinstance(env_table, dict):
            continue
        env_dict = cast(dict[str, object], env_table)
        updated_env: dict[str, object] = {}
        for key, raw_val in env_dict.items():
            if isinstance(raw_val, str) and not placeholder_env_re.fullmatch(
                raw_val.strip()
            ):
                if len(raw_val) >= min_secret_scan_len:
                    redacted.append((f"{section_name}.env.{key}", raw_val))
                updated_env[key] = redacted_placeholder
                changed = True
            else:
                updated_env[key] = raw_val
        section_dict["env"] = updated_env
    if changed:
        _ = toml_path.write_text(dump_toml(data), encoding="utf-8")
    return redacted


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


def is_skipped_qa_mirror_dir(rel: PurePosixPath) -> bool:
    return rel == qa_mirror_rel_dir or any(
        is_env_secret_filename(part) for part in rel.parts
    )


def redact_mirror_compose_secrets(snapshot_dir: Path) -> list[tuple[str, str]]:
    redacted: list[tuple[str, str]] = []
    for rel in mirror_compose_rel_paths:
        compose_path = snapshot_dir / rel
        if not compose_path.is_file():
            continue
        raw_lines = compose_path.read_text(encoding="utf-8").splitlines()
        out_lines: list[str] = []
        changed = False
        env_indent: int | None = None
        for line in raw_lines:
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            if env_indent is not None and stripped and indent <= env_indent:
                env_indent = None
            if stripped == "environment:":
                env_indent = indent
                out_lines.append(line)
                continue
            if env_indent is not None:
                match = compose_env_kv_re.match(line)
                if match is not None:
                    pad, key, raw_val = match.groups()
                    unquoted = (
                        raw_val[1:-1]
                        if len(raw_val) >= 2
                        and raw_val[0] == raw_val[-1]
                        and raw_val[0] in {'"', "'"}
                        else raw_val
                    )
                    if unquoted and not placeholder_env_re.fullmatch(unquoted):
                        if len(unquoted) >= min_secret_scan_len:
                            redacted.append((f"{rel.as_posix()}.{key}", unquoted))
                        out_lines.append(f'{pad}{key}: "{redacted_placeholder}"')
                        changed = True
                        continue
            out_lines.append(line)
        if changed:
            _ = compose_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return redacted


def mirror_task_without_secrets(resolved_dst: Path) -> Path:
    snapshot_dir = resolved_dst / "environment" / "task"
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    copy_task_tree_safe(
        resolved_dst,
        snapshot_dir,
        skip_env_files=True,
        skip_dir=is_skipped_qa_mirror_dir,
    )
    strip_dotenv_copy_directives(snapshot_dir)
    redacted_secrets = [
        *redact_mirror_task_toml_secrets(snapshot_dir),
        *redact_mirror_compose_secrets(snapshot_dir),
    ]
    verify_no_setup_secrets_leaked(
        resolved_dst, snapshot_dir, extra_secrets=redacted_secrets
    )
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
        "USER root",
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
    resolved_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_stage = Path(tempfile.mkdtemp(prefix=".ria-qa-stage-", dir=resolved_dst.parent))
    os.chmod(tmp_stage, private_dir_mode)
    try:
        copy_task_tree_safe(src, tmp_stage, skip_env_files=False)

        prod_toml = load_task_toml(tmp_stage)
        task_id = task_id_from_toml(prod_toml, fallback=src.name)
        workdir = read_workdir(prod_toml)
        qa_notes = load_qa_notes(tmp_stage)

        snapshot_dir = mirror_task_without_secrets(tmp_stage)
        has_verifier_venv = has_verifier_venv_files(snapshot_dir)

        append_qa_layers_to_dockerfile(
            tmp_stage, workdir=workdir, has_verifier_venv=has_verifier_venv
        )
        write_qa_task_toml(tmp_stage, prod_toml, workdir=workdir)
        write_qa_instruction(
            tmp_stage,
            task_id,
            workdir=workdir,
            qa_notes=qa_notes,
            has_verifier_venv=has_verifier_venv,
        )
        if dst.is_symlink():
            raise ValueError(f"QA staging destination cannot be a symlink: {dst}")
        if resolved_dst.exists():
            shutil.rmtree(resolved_dst)
        os.rename(tmp_stage, resolved_dst)
    except BaseException:
        if tmp_stage.exists():
            shutil.rmtree(tmp_stage)
        raise
    return resolved_dst


def stage_qa_task_in_tempdir(task_dir: Path, task_id: str, tmp_root: str) -> Path:
    root_path = Path(tmp_root).resolve()
    safe_id = validate_task_id(task_id)
    dst = (root_path / safe_id).resolve()
    if dst.parent != root_path:
        raise ValueError(f"QA staging path escaped temporary directory: {dst}")
    return stage_qa_task(task_dir, dst)
