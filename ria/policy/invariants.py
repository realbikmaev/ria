import os
import shlex
import sys
from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import Path
from typing import cast

from ria.core.file_io import read_regular_text
from ria.core.terminal import sanitize_terminal_text
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
)
from ria.parse.dockerfile_check import (
    dockerfile_remote_add_sources_text,
    dockerfile_unpinned_refs_text,
    ensure_no_disallowed_directives,
    ensure_no_remote_add_sources,
    ensure_refs_pinned,
)
from ria.parse.dockerfile_env import validate_agent_dockerfile_env_keys
from ria.parse.dockerfile_ref import is_digest_pinned_ref
from ria.parse.env_policy import (
    validate_agent_env_key,
    validate_stage_env_key,
)
from ria.parse.network import (
    resolve_allowed_hosts_dns,
    validate_allowed_hosts,
)
from ria.parse.stage_rules import validate_agent_user
from ria.policy.bundle import (
    allowed_ria_bins,
    render_agent_setup_command,
)

allowed_empty_mcp_paths = frozenset({("environment",), ("verifier", "environment")})

setup_cmd_prefix_end = 5

setup_cmd_tokens_len = 8


def has_canonical_setup_flags(tokens: list[str]) -> bool:
    return (
        tokens[1:setup_cmd_prefix_end] == ["setup", "--phase", "agent", "--task"]
        and tokens[6] == "--config"
    )


def has_expected_setup_token_count(tokens: list[str]) -> bool:
    return len(tokens) == setup_cmd_tokens_len


def is_dockerfile_basename(name: str) -> bool:
    return name.lower() == "dockerfile"


def validate_modal_verifier_user(
    verifier_map: Mapping[str, object], *, label: str
) -> None:
    raw_user = verifier_map.get("user")
    match raw_user:
        case None:
            return
        case str() if raw_user == "root":
            return
        case bool() | int() | str():
            try:
                _ = validate_agent_user(raw_user)
            except (TypeError, ValueError) as err:
                raise ValueError(
                    f"task.toml {label}.user invalid on -e modal: {err}"
                ) from err
        case _:
            raise ValueError(
                f"task.toml {label}.user must be 'root' or a named non-root POSIX username on -e modal: {raw_user!r}"
            )


def is_nonempty_mapping(value: object) -> bool:
    return isinstance(value, Mapping) and bool(cast(Mapping[object, object], value))


def reject_non_separate_verifier_env(
    verifier_map: Mapping[str, object],
    *,
    label: str,
    effective_mode: str,
) -> None:
    if effective_mode == "separate":
        return
    raw_env = verifier_map.get("env")
    if is_nonempty_mapping(raw_env):
        raise ValueError(
            f"task.toml {label}.env cannot inject verifier secrets when effective {label}.environment_mode is not 'separate'"
        )
    v_env_table = verifier_map.get("environment")
    if isinstance(v_env_table, Mapping):
        nested_env = cast(Mapping[str, object], v_env_table).get("env")
        if is_nonempty_mapping(nested_env):
            raise ValueError(
                f"task.toml {label}.environment.env cannot inject verifier secrets when effective {label}.environment_mode is not 'separate'"
            )


def validate_docker_image_pin(
    table: Mapping[str, object],
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool,
) -> None:
    docker_img = table.get("docker_image")
    if is_nonempty_stripped_str(docker_img):
        cleaned = cast(str, docker_img).strip()
        if not is_digest_pinned_ref(cleaned):
            ensure_refs_pinned(
                (cleaned,),
                label=f"task.toml {label}.docker_image",
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )


def validate_stage_env_keys(
    table: Mapping[str, object],
    *,
    label: str,
    is_agent_env: bool = False,
) -> None:
    raw_env = table.get("env")
    if not isinstance(raw_env, Mapping):
        return
    for key in cast(Mapping[object, object], raw_env):
        match key:
            case str():
                if is_agent_env:
                    _ = validate_agent_env_key(key, label=f"task.toml {label}.env")
                else:
                    _ = validate_stage_env_key(key, label=f"task.toml {label}.env")
            case _:
                raise ValueError(f"task.toml {label}.env key must be a string: {key!r}")


def validate_modal_agent_user(
    agent_map: Mapping[str, object],
    *,
    label: str,
    require_explicit: bool = False,
) -> None:
    raw_user = agent_map.get("user")
    match raw_user:
        case None:
            if require_explicit:
                raise ValueError(
                    f"task.toml {label}.user is required on -e modal and must be a named non-root POSIX username"
                )
            return
        case bool() | int() | str():
            try:
                _ = validate_agent_user(raw_user)
            except (TypeError, ValueError) as err:
                raise ValueError(
                    f"task.toml {label}.user invalid on -e modal: {err}"
                ) from err
        case _:
            raise ValueError(
                f"task.toml {label}.user must be a named non-root POSIX username on -e modal: {raw_user!r}"
            )


def validate_allowed_hosts_field(
    table: Mapping[str, object],
    *,
    label: str,
    resolve_hosts: bool = False,
) -> None:
    allowed_hosts = table.get("allowed_hosts")
    if allowed_hosts is None:
        return
    if not is_string_list(allowed_hosts):
        raise ValueError(
            f"task.toml {label}.allowed_hosts must be a list of host strings"
        )
    normalized = validate_allowed_hosts(cast(list[str], allowed_hosts))
    if resolve_hosts:
        resolve_allowed_hosts_dns(normalized, label=f"task.toml {label}.allowed_hosts")


def validate_stage_hard_invariants(
    container_map: Mapping[str, object],
    *,
    prefix: str,
    dangerously_allow_unpinned_containers: bool,
    env_backend: str = "docker",
    is_root: bool = False,
    effective_verifier_mode: str = "shared",
    resolve_hosts: bool = False,
) -> None:
    agent_table = container_map.get("agent")
    if isinstance(agent_table, Mapping):
        agent_map = cast(Mapping[str, object], agent_table)
        validate_allowed_hosts_field(
            agent_map,
            label=f"{prefix}agent",
            resolve_hosts=resolve_hosts,
        )
        if env_backend == "modal":
            validate_modal_agent_user(
                agent_map,
                label=f"{prefix}agent",
                require_explicit=is_root,
            )
    elif env_backend == "modal" and is_root:
        raise ValueError(
            "task.toml missing required [agent] table with explicit non-root 'user' on -e modal"
        )
    solution_table = container_map.get("solution")
    if isinstance(solution_table, Mapping):
        sol_map = cast(Mapping[str, object], solution_table)
        validate_stage_env_keys(sol_map, label=f"{prefix}solution")
    env_table = container_map.get("environment")
    if isinstance(env_table, Mapping):
        env_map = cast(Mapping[str, object], env_table)
        validate_allowed_hosts_field(
            env_map,
            label=f"{prefix}environment",
            resolve_hosts=resolve_hosts,
        )
        validate_stage_env_keys(
            env_map,
            label=f"{prefix}environment",
            is_agent_env=True,
        )
        validate_docker_image_pin(
            env_map,
            label=f"{prefix}environment",
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
    verifier_table = container_map.get("verifier")
    if isinstance(verifier_table, Mapping):
        v_map = cast(Mapping[str, object], verifier_table)
        reject_non_separate_verifier_env(
            v_map,
            label=f"{prefix}verifier",
            effective_mode=effective_verifier_mode,
        )
        validate_allowed_hosts_field(
            v_map,
            label=f"{prefix}verifier",
            resolve_hosts=resolve_hosts,
        )
        validate_stage_env_keys(v_map, label=f"{prefix}verifier")
        if env_backend == "modal":
            validate_modal_verifier_user(v_map, label=f"{prefix}verifier")
        v_env_table = v_map.get("environment")
        if isinstance(v_env_table, Mapping):
            ve_map = cast(Mapping[str, object], v_env_table)
            validate_allowed_hosts_field(
                ve_map,
                label=f"{prefix}verifier.environment",
                resolve_hosts=resolve_hosts,
            )
            validate_stage_env_keys(ve_map, label=f"{prefix}verifier.environment")
            validate_docker_image_pin(
                ve_map,
                label=f"{prefix}verifier.environment",
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )


def is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def resolve_step_verifier_mode(
    step_map: Mapping[str, object], *, root_mode: str
) -> str:
    verifier_table = step_map.get("verifier")
    if isinstance(verifier_table, Mapping):
        v_map = cast(Mapping[str, object], verifier_table)
        raw_mode = v_map.get("environment_mode")
        if is_nonempty_str(raw_mode):
            return cast(str, raw_mode)
        if isinstance(v_map.get("environment"), Mapping):
            return "separate"
    return root_mode


def resolve_root_verifier_mode(task_toml: Mapping[str, object]) -> str:
    verifier_table = task_toml.get("verifier")
    if isinstance(verifier_table, Mapping):
        v_map = cast(Mapping[str, object], verifier_table)
        raw_mode = v_map.get("environment_mode")
        if is_nonempty_str(raw_mode):
            return cast(str, raw_mode)
        if isinstance(v_map.get("environment"), Mapping):
            return "separate"
    return "shared"


def is_allowed_empty_mcp_servers(path: tuple[str, ...], val: object) -> bool:
    return path in allowed_empty_mcp_paths and val == []


def validate_no_mcp_servers(node: object, path: tuple[str, ...] = ()) -> None:
    match node:
        case Mapping():
            mapping = cast(Mapping[object, object], node)
            for key, val in mapping.items():
                key_str = str(key)
                if key_str == "mcp_servers":
                    if is_allowed_empty_mcp_servers(path, val):
                        continue
                    prefix = sanitize_terminal_text(".".join((*path, key_str)))
                    raise ValueError(f"task.toml {prefix} is forbidden")
                validate_no_mcp_servers(val, (*path, key_str))
        case list() | tuple():
            for idx, item in enumerate(cast(Sequence[object], node)):
                validate_no_mcp_servers(item, (*path, f"[{idx}]"))
        case _:
            pass


def parse_canonical_healthcheck_command(
    command: str, *, task_id: str
) -> tuple[str, str] | None:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    if not has_expected_setup_token_count(tokens):
        return None
    ria_bin = tokens[0]
    if ria_bin not in allowed_ria_bins:
        return None
    if not has_canonical_setup_flags(tokens):
        return None
    task_spec = tokens[5]
    expected = render_agent_setup_command(
        ria_bin=ria_bin,
        task_spec=task_spec,
        task_id=task_id,
    )
    if command != expected:
        return None
    return ria_bin, task_spec


def is_string_list(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, str) for item in cast(list[object], value)
    )


def is_nonempty_stripped_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_task_hard_invariants(
    task_toml: Mapping[str, object],
    *,
    stage_dirs: Sequence[tuple[str, Path]],
    dangerously_allow_unpinned_containers: bool,
    env_backend: str = "docker",
    resolve_hosts: bool = False,
) -> None:
    """Validate security invariants that remain hard-forbidden even in vanilla mode."""
    validate_no_mcp_servers(task_toml)
    root_verifier_mode = resolve_root_verifier_mode(task_toml)
    raw_steps = task_toml.get("steps")
    step_maps: list[tuple[int, Mapping[str, object], str]] = []
    if isinstance(raw_steps, list):
        for idx, step_obj in enumerate(cast(list[object], raw_steps)):
            if isinstance(step_obj, Mapping):
                step_map = cast(Mapping[str, object], step_obj)
                step_mode = resolve_step_verifier_mode(
                    step_map, root_mode=root_verifier_mode
                )
                step_maps.append((idx, step_map, step_mode))
    effective_root_verifier_mode = (
        "shared"
        if root_verifier_mode != "separate"
        or any(step_mode != "separate" for _, _, step_mode in step_maps)
        else "separate"
    )
    validate_stage_hard_invariants(
        task_toml,
        prefix="",
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        env_backend=env_backend,
        is_root=True,
        effective_verifier_mode=effective_root_verifier_mode,
        resolve_hosts=resolve_hosts,
    )
    for idx, step_map, step_mode in step_maps:
        validate_stage_hard_invariants(
            step_map,
            prefix=f"steps[{idx}].",
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            env_backend=env_backend,
            is_root=False,
            effective_verifier_mode=step_mode,
            resolve_hosts=resolve_hosts,
        )
    raw_agent_table = task_toml.get("agent")
    raw_agent_workdir = (
        cast(Mapping[str, object], raw_agent_table).get("workdir")
        if isinstance(raw_agent_table, Mapping)
        else None
    )
    extra_path_prefixes = (
        (raw_agent_workdir.strip(),)
        if isinstance(raw_agent_workdir, str) and raw_agent_workdir.strip()
        else ()
    )
    for subdir_label, sub_dir in stage_dirs:
        is_agent_env_dir = subdir_label == "environment" or subdir_label.endswith(
            "/environment"
        )
        stage_fd = open_dir_checked(
            sub_dir,
            label=subdir_label,
            context=f"task {subdir_label}",
        )
        try:
            with os.scandir(stage_fd) as scanner:
                names = sorted(entry.name for entry in scanner)
            for name in names:
                if not is_dockerfile_basename(name):
                    continue
                rel_label = f"{subdir_label}/{name}"
                df_text = read_regular_text(
                    name,
                    max_bytes=max_metadata_file_bytes,
                    label=rel_label,
                    context="Dockerfile",
                    dir_fd=stage_fd,
                )
                ensure_no_disallowed_directives(
                    df_text,
                    label=rel_label,
                )
                if is_agent_env_dir:
                    validate_agent_dockerfile_env_keys(
                        df_text,
                        label=rel_label,
                        extra_unsafe_path_prefixes=extra_path_prefixes,
                    )
                ensure_no_remote_add_sources(
                    dockerfile_remote_add_sources_text(df_text),
                    label=rel_label,
                )
                ensure_refs_pinned(
                    dockerfile_unpinned_refs_text(df_text),
                    label=rel_label,
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                )
        finally:
            os.close(stage_fd)


def emit_vanilla_warning_banner(task_dir: Path, violations: Sequence[str]) -> None:
    if not violations:
        return
    safe_dir = sanitize_terminal_text(str(task_dir))
    lines = [
        f"WARNING: --dangerously-allow-vanilla-tasks enabled for {safe_dir}; strict ria invariants bypassed:",
        *(f"  - {sanitize_terminal_text(item)}" for item in violations),
    ]
    print("\n".join(lines), file=sys.stderr)
