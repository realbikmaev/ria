import os
import sys
from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import cast

from ria.core.file_io import write_regular_text_pinned
from ria.core.json_toml import validate_task_id
from ria.core.toml_yaml import dump_toml
from ria.core.trust import (
    file_mode,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
)
from ria.model.container import (
    container,
    sidecar,
)
from ria.model.harbor import (
    harbor,
    submission,
)
from ria.model.task import task
from ria.parse.agent_lock import format_baked_agent_spec
from ria.parse.stage_rules import (
    validate_extra_toml,
    validate_harbor_metadata,
)
from ria.policy.bundle import (
    harbor_schema_version,
    qa_notes_rel_path,
    render_agent_setup_command,
    ria_bin_path,
)


def is_blank_optional_text(text: str | None) -> bool:
    return text is None or not text.strip()


def are_nested_mappings(existing: object, value: object) -> bool:
    return isinstance(existing, dict) and isinstance(value, Mapping)


def deep_merge(
    base: dict[str, object],
    extra: Mapping[str, object],
) -> dict[str, object]:
    merged: dict[str, object] = dict(base)
    for key, value in extra.items():
        existing = merged.get(key)
        if are_nested_mappings(existing, value):
            merged[key] = deep_merge(
                cast(dict[str, object], existing),
                cast(Mapping[str, object], value),
            )
        else:
            merged[key] = value
    return merged


def container_resource_fields(box: container) -> dict[str, object]:
    fields: dict[str, object] = {}
    box_cpus = box.cpus
    if box_cpus is not None:
        fields["cpus"] = box_cpus
    box_gpus = box.gpus
    if box_gpus is not None:
        fields["gpus"] = box_gpus
    if box.gpu_types:
        fields["gpu_types"] = list(box.gpu_types)
    box_mem = box.memory_mb
    if box_mem is not None:
        fields["memory_mb"] = box_mem
    box_storage = box.storage_mb
    if box_storage is not None:
        fields["storage_mb"] = box_storage
    return fields


def network_fields(
    hosts: Sequence[str], *, default: str = "no-network"
) -> dict[str, object]:
    if hosts:
        return {"network_mode": "allowlist", "allowed_hosts": list(hosts)}
    return {"network_mode": default}


def render_verifier_table(spec: harbor) -> dict[str, object]:
    assert spec.verifier.user is not None
    assert spec.verifier.workdir is not None
    table: dict[str, object] = {
        "environment_mode": "separate",
        "user": spec.verifier.user,
        "timeout_sec": spec.verifier.timeout_sec,
        **network_fields(spec.verifier.hosts),
    }
    verifier_env = {**spec.verifier.container.env, **spec.verifier.env}
    if verifier_env:
        table["env"] = verifier_env
    verifier_env_table: dict[str, object] = {
        **network_fields(spec.verifier.hosts),
        **container_resource_fields(spec.verifier.container),
        "workdir": spec.verifier.workdir,
    }
    table["environment"] = verifier_env_table
    return table


def render_environment_table(
    item: task,
    spec: harbor,
    *,
    task_spec: str,
) -> dict[str, object]:
    assert spec.agent.workdir is not None
    setup_cmd = render_agent_setup_command(
        ria_bin=ria_bin_path(spec.agent.container),
        task_spec=task_spec,
        task_id=item.id,
    )
    table: dict[str, object] = {
        **network_fields(spec.setup.hosts),
        **container_resource_fields(spec.agent.container),
        "workdir": spec.agent.workdir,
    }
    agent_env = {**spec.agent.container.env, **spec.agent.env}
    if agent_env:
        table["env"] = agent_env
    table["healthcheck"] = {
        "command": setup_cmd,
        "timeout_sec": spec.setup.timeout_sec,
        "retries": 1,
    }
    return table


def collect_sidecar_artifact_specs(
    sidecars: Mapping[str, sidecar],
) -> list[dict[str, str]]:
    return [
        {"source": artifact_path, "service": name}
        for name, sc in sidecars.items()
        for artifact_path in sc.artifacts
    ]


def write_optional_qa_notes(
    task_dir: Path,
    item: task,
    *,
    env_fd: int | None = None,
) -> None:
    qa_text = item.qa()
    if is_blank_optional_text(qa_text):
        return
    assert qa_text is not None
    notes = qa_text.strip() + "\n"
    if env_fd is not None:
        ria_fd = open_or_create_dir_checked(
            "ria",
            label=str(task_dir / "environment" / "ria"),
            context="qa notes",
            dir_fd=env_fd,
        )
        try:
            write_regular_text_pinned(
                ria_fd,
                "qa_notes.txt",
                notes,
                mode=file_mode,
                overwrite=False,
                label=str(task_dir / qa_notes_rel_path),
                context="qa notes",
            )
        finally:
            os.close(ria_fd)
        return
    notes_dir_fd, _ = open_dir_no_symlinks(
        (task_dir / qa_notes_rel_path).parent,
        context="qa notes",
        allow_create=True,
    )
    try:
        write_regular_text_pinned(
            notes_dir_fd,
            "qa_notes.txt",
            notes,
            mode=file_mode,
            overwrite=True,
            label=str(task_dir / qa_notes_rel_path),
            context="qa notes",
        )
    finally:
        os.close(notes_dir_fd)


def write_instruction(
    task_dir: Path,
    item: task,
    *,
    with_hints: bool,
    task_dir_fd: int | None = None,
) -> None:
    text = item.instruction().rstrip() + "\n"
    if with_hints:
        hint_text = item.hints()
        if hint_text:
            text = f"{text}\n## Hints\n\n{hint_text.rstrip()}\n"
    if task_dir_fd is not None:
        write_regular_text_pinned(
            task_dir_fd,
            "instruction.md",
            text,
            mode=file_mode,
            overwrite=False,
            label=str(task_dir / "instruction.md"),
            context="instruction",
        )
        return
    parent_fd, _ = open_dir_no_symlinks(
        task_dir,
        context="instruction",
        allow_create=True,
    )
    try:
        write_regular_text_pinned(
            parent_fd,
            "instruction.md",
            text,
            mode=file_mode,
            overwrite=True,
            label=str(task_dir / "instruction.md"),
            context="instruction",
        )
    finally:
        os.close(parent_fd)


def render_task_toml(
    item: task,
    spec: harbor,
    *,
    task_spec: str,
    dangerously_allow_extra_toml: bool = False,
) -> str:
    assert spec.agent.user is not None
    assert spec.agent.workdir is not None
    validate_harbor_metadata(spec.metadata)
    safe_id = validate_task_id(item.id)
    metadata: dict[str, object] = {**spec.metadata, "task_id": safe_id}
    agent_base = spec.agent.container.image.base
    if agent_base is not None:
        metadata["ria"] = {
            "agents": [
                format_baked_agent_spec(name)
                for name in spec.agent.container.image.agents
            ]
        }
    root: dict[str, object] = {
        "schema_version": harbor_schema_version,
        "metadata": metadata,
    }
    sidecar_artifacts = collect_sidecar_artifact_specs(spec.agent.sidecars)
    if sidecar_artifacts:
        subs = cast(tuple[submission, ...], spec.submissions)
        root["artifacts"] = [
            *(
                {"source": PurePosixPath(spec.agent.workdir, sub.path).as_posix()}
                for sub in subs
            ),
            *sidecar_artifacts,
        ]
    elif spec.submissions:
        subs = cast(tuple[submission, ...], spec.submissions)
        root["artifacts"] = [
            PurePosixPath(spec.agent.workdir, sub.path).as_posix() for sub in subs
        ]
    root["environment"] = render_environment_table(
        item,
        spec,
        task_spec=task_spec,
    )
    root["agent"] = {
        "user": spec.agent.user,
        "timeout_sec": spec.agent.timeout_sec,
        **network_fields(spec.agent.hosts),
    }
    root["verifier"] = render_verifier_table(spec)
    if spec.extra_toml:
        if not dangerously_allow_extra_toml:
            raise ValueError(
                "harbor.extra_toml is forbidden by default; remove extra_toml or pass --dangerously-allow-extra-toml"
            )
        validate_extra_toml(spec.extra_toml)
        keys_text = ", ".join(sorted(spec.extra_toml))
        print(
            f"WARNING: --dangerously-allow-extra-toml enabled for {safe_id}; merging custom extra_toml keys: {keys_text}",
            file=sys.stderr,
        )
        root = deep_merge(root, spec.extra_toml)
    return dump_toml(root)
