import math
import os
import shlex
from collections.abc import Mapping
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import cast

from ria.core.file_io import read_regular_text
from ria.core.toml_yaml import dump_toml
from ria.core.trust import max_metadata_file_bytes
from ria.parse.dockerfile_lex import (
    parse_dockerfile,
    parsed_dockerfile,
)
from ria.policy.bundle import render_venv_sync_run
from ria.qa.leak_scan import verify_no_setup_secrets_leaked
from ria.qa.redact_compose import redact_mirror_compose_secrets
from ria.qa.redact_config import (
    redact_mirror_config_json_secrets,
    redact_mirror_task_toml_secrets,
)
from ria.qa.redact_docker import sanitize_mirror_dockerfiles
from ria.qa.tree_copy import (
    copy_task_tree_safe,
    qa_tree_filter,
)

min_qa_agent_timeout_sec = 1200.0

main_service_values = frozenset({None, "main"})


def is_relative_to_qa_root(
    src_path: PurePosixPath | None,
    qa_artifact_path: PurePosixPath,
) -> bool:
    return src_path is not None and src_path.is_relative_to(qa_artifact_path)


def has_parent_traversal_parts(src_path: PurePosixPath | None) -> bool:
    return src_path is not None and ".." in src_path.parts


def is_main_artifact_mapping(
    raw_src: object,
    entry_map: Mapping[object, object],
) -> bool:
    return isinstance(raw_src, str) and entry_map.get("service") in main_service_values


def main_artifact_source(entry: object) -> PurePosixPath | None:
    match entry:
        case str():
            return PurePosixPath(entry)
        case Mapping():
            entry_map = cast(Mapping[object, object], entry)
            raw_src = entry_map.get("source")
            if is_main_artifact_mapping(raw_src, entry_map):
                return PurePosixPath(cast(str, raw_src))
            return None
        case _:
            return None


def is_positive_finite_timeout(raw_timeout: object) -> bool:
    return (
        isinstance(raw_timeout, (int, float))
        and not isinstance(raw_timeout, bool)
        and math.isfinite(raw_timeout)
        and raw_timeout > 0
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
    qa_md = PurePosixPath(
        workdir,
        "qa",
        "qa.md",
    ).as_posix()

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


def has_unclosed_dockerfile_parse(parsed_prod: parsed_dockerfile) -> bool:
    return parsed_prod.trailing_continuation or any(
        entry.heredoc_unclosed for entry in parsed_prod.entries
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

    raw_agent = qa_toml.get("agent")
    if isinstance(raw_agent, dict):
        agent_map = dict(cast(dict[str, object], raw_agent))
        raw_timeout = agent_map.get("timeout_sec")
        if is_positive_finite_timeout(raw_timeout):
            agent_map["timeout_sec"] = max(
                float(cast(int | float, raw_timeout)), min_qa_agent_timeout_sec
            )
        qa_toml["agent"] = agent_map

    qa_artifact = PurePosixPath(workdir, "qa").as_posix()
    qa_artifact_path = PurePosixPath(qa_artifact)
    raw_artifacts = qa_toml.get("artifacts")
    match raw_artifacts:
        case None:
            artifacts: list[object] = []
        case list():
            artifacts = list(cast(list[object], raw_artifacts))
        case _:
            raise ValueError("task.toml artifacts must be a list")
    use_mapping_entries = any(isinstance(entry, Mapping) for entry in artifacts)
    filtered: list[object] = []
    has_qa_root = False
    for entry in artifacts:
        src_path = main_artifact_source(entry)
        if has_parent_traversal_parts(src_path):
            assert src_path is not None
            raise ValueError(
                f"task.toml artifact path cannot contain '..': {src_path.as_posix()!r}"
            )
        if is_relative_to_qa_root(src_path, qa_artifact_path):
            if src_path == qa_artifact_path:
                has_qa_root = True
                filtered.append(entry)
            continue
        filtered.append(entry)
    if not has_qa_root:
        if use_mapping_entries:
            filtered.append({"source": qa_artifact})
        else:
            filtered.append(qa_artifact)
    qa_toml["artifacts"] = filtered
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


def mirror_task_without_secrets(resolved_dst: Path) -> Path:
    snapshot_dir = resolved_dst / "environment" / "task"
    try:
        _ = os.lstat(snapshot_dir)
    except FileNotFoundError:
        pass
    else:
        raise ValueError(
            "task source cannot contain pre-existing environment/task during QA staging"
        )
    copy_task_tree_safe(
        resolved_dst,
        snapshot_dir,
        tree_filter=qa_tree_filter(
            skip_env_files=True,
            skip_qa_mirror_dirs=True,
        ),
    )
    toml_secrets = redact_mirror_task_toml_secrets(snapshot_dir)
    config_secrets = redact_mirror_config_json_secrets(snapshot_dir)
    compose_secrets, custom_dockerfiles = redact_mirror_compose_secrets(snapshot_dir)
    dockerfile_secrets = sanitize_mirror_dockerfiles(snapshot_dir, custom_dockerfiles)
    redacted_secrets = [
        *toml_secrets,
        *config_secrets,
        *compose_secrets,
        *dockerfile_secrets,
    ]
    verify_no_setup_secrets_leaked(
        resolved_dst,
        snapshot_dir,
        extra_secrets=redacted_secrets,
    )
    return snapshot_dir


def append_qa_layers_to_dockerfile(
    resolved_dst: Path,
    *,
    workdir: str,
    has_verifier_venv: bool,
) -> None:
    container_task_path = PurePosixPath(workdir, "task").as_posix()
    dockerfile_path = resolved_dst / "environment" / "Dockerfile"
    prod_dockerfile = read_regular_text(
        dockerfile_path,
        max_bytes=max_metadata_file_bytes,
        context="Dockerfile",
    ).rstrip()
    parsed_prod = parse_dockerfile(prod_dockerfile)
    if has_unclosed_dockerfile_parse(parsed_prod):
        raise ValueError(
            "environment/Dockerfile cannot end with an active line continuation or unclosed heredoc during QA staging"
        )
    qa_lines = [
        "USER root",
        f"COPY task/ {container_task_path}/",
        f"RUN chmod -R a+rX,a-w {shlex.quote(container_task_path)}",
        'RUN for d in /opt/venv /opt/ria; do if [ -d "$d" ]; then chmod -R a+rX,a-w "$d"; fi; done',
    ]
    if has_verifier_venv:
        v_proj = PurePosixPath(
            container_task_path,
            "tests",
            "venv",
        ).as_posix()
        v_rt = PurePosixPath(
            container_task_path,
            "environment",
            "ria",
            "runtime",
        ).as_posix()
        sync_cmd = render_venv_sync_run(
            "/opt/verifier-venv",
            project_dir=v_proj,
            runtime_dir=v_rt,
        )
        qa_lines.append(f"RUN {sync_cmd} && chmod -R a+rX,a-w /opt/verifier-venv")
    _ = dockerfile_path.write_text(
        prod_dockerfile + "\n" + "\n".join(qa_lines) + "\n",
        encoding="utf-8",
    )
