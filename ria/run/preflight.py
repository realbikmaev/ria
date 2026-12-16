import json
import os
import re
import stat
import sys
import tempfile
from collections.abc import (
    Mapping,
    Sequence,
)
from contextlib import ExitStack
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import cast

from ria.core.dotenv import (
    ensure_no_dotenv_entries_in_tree,
    is_env_secret_filename,
)
from ria.core.file_io import (
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.json_toml import load_task_toml
from ria.core.terminal import sanitize_terminal_text
from ria.core.trust import (
    open_dir_checked,
    private_dir_mode,
)
from ria.parse.compose_paths import read_compose_relative_text
from ria.parse.compose_policy import validate_compose_manifest
from ria.parse.compose_yaml import (
    canonical_compose_filename,
    compose_filenames,
    parse_compose_manifest,
)
from ria.parse.dockerfile_check import (
    dockerfile_remote_add_sources_text,
    dockerfile_unpinned_refs_text,
    ensure_no_remote_add_sources,
    ensure_refs_pinned,
)
from ria.policy.invariants import (
    emit_vanilla_warning_banner,
    validate_task_hard_invariants,
)
from ria.policy.strict_bundle import collect_strict_task_violations
from ria.qa.stage import stage_qa_task_in_tempdir
from ria.qa.tree_copy import copy_task_tree_safe
from ria.run.config import agent_preset
from ria.run.env_expand import (
    env_ident_re,
    env_var_re,
)
from ria.run.strict_preset import validate_agent_preset_against_task

toml_braced_env_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}${}]*)?\}")

compose_dirs = ("environment", "tests")


def write_canonical_compose_pinned(
    dir_fd: int,
    filename: str,
    canonical_doc: Mapping[str, object],
    *,
    label: str,
) -> None:
    rendered = (
        json.dumps(
            canonical_doc,
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
        )
        + "\n"
    )
    write_regular_text_pinned(
        dir_fd,
        filename,
        rendered,
        overwrite=True,
        label=label,
        context="canonical Compose",
    )


def check_custom_compose_dockerfile_pinned(
    base_dir_fd: int,
    *,
    subdir_label: str,
    context_rel: str,
    dockerfile_rel: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    df_text = read_compose_relative_text(
        base_dir_fd,
        subdir_label=subdir_label,
        context_rel=context_rel,
        dockerfile_rel=dockerfile_rel,
    )
    rel_path = PurePosixPath(context_rel) / PurePosixPath(dockerfile_rel)
    df_label = f"{subdir_label}/{rel_path.as_posix()}"
    ensure_no_remote_add_sources(
        dockerfile_remote_add_sources_text(df_text),
        label=df_label,
    )
    ensure_refs_pinned(
        dockerfile_unpinned_refs_text(df_text),
        label=df_label,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )


def discover_compose_dirs(task_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for subdir_name in compose_dirs:
        sub_dir = task_dir / subdir_name
        try:
            sub_st = os.lstat(sub_dir)
        except FileNotFoundError:
            continue
        if not is_regular_dir_stat(sub_st):
            raise ValueError(
                f"task {subdir_name}/ must be a regular directory: {sub_dir}"
            )
        found.append((subdir_name, sub_dir))

    steps_dir = task_dir / "steps"
    try:
        steps_st = os.lstat(steps_dir)
    except FileNotFoundError:
        return found
    if not is_regular_dir_stat(steps_st):
        raise ValueError(
            f"task steps/ must be a regular directory: {sanitize_terminal_text(str(steps_dir))}"
        )
    steps_fd = open_dir_checked(
        steps_dir,
        label="steps",
        context="task steps",
    )
    try:
        with os.scandir(steps_fd) as scanner:
            step_names = sorted(entry.name for entry in scanner)
        for step_name in step_names:
            step_path = steps_dir / step_name
            step_st = os.stat(
                step_name,
                dir_fd=steps_fd,
                follow_symlinks=False,
            )
            if stat.S_ISLNK(step_st.st_mode):
                raise ValueError(
                    f"symlink refused in task steps/: {sanitize_terminal_text(str(step_path))}"
                )
            if not stat.S_ISDIR(step_st.st_mode):
                continue
            step_fd = open_dir_checked(
                step_name,
                label=sanitize_terminal_text(f"steps/{step_name}"),
                context="task steps",
                dir_fd=steps_fd,
            )
            try:
                for sub_name in ("tests", "environment"):
                    try:
                        sub_st = os.stat(
                            sub_name,
                            dir_fd=step_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        continue
                    rel_label = f"steps/{step_name}/{sub_name}"
                    if not is_regular_dir_stat(sub_st):
                        raise ValueError(
                            f"task {sanitize_terminal_text(rel_label)}/ must be a regular directory: {sanitize_terminal_text(str(step_path / sub_name))}"
                        )
                    found.append((rel_label, step_path / sub_name))
            finally:
                os.close(step_fd)
    finally:
        os.close(steps_fd)
    return found


def validate_and_stage_canonical_compose_manifests(
    task_dir: Path,
    *,
    allowed_vars: frozenset[str],
    env_backend: str = "docker",
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    dangerously_allow_modal_compose: bool = False,
) -> None:
    if not dangerously_allow_vanilla_tasks:
        ensure_no_dotenv_entries_in_tree(task_dir, context="task bundle")
    warned_modal_compose = False
    for subdir_label, sub_dir in discover_compose_dirs(task_dir):
        dir_fd = open_dir_checked(
            sub_dir,
            label=subdir_label,
            context=f"task {subdir_label}",
        )
        try:
            for name in os.listdir(dir_fd):
                if is_env_secret_filename(name):
                    safe_rel = sanitize_terminal_text(f"{subdir_label}/{name}")
                    raise ValueError(
                        f"unexpected dotenv file in {safe_rel}; remove task-level Compose .env files"
                    )
            for filename in compose_filenames:
                try:
                    _ = os.stat(
                        filename,
                        dir_fd=dir_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                safe_compose_label = sanitize_terminal_text(
                    f"{subdir_label}/{filename}"
                )
                if env_backend == "modal":
                    if not dangerously_allow_modal_compose:
                        raise ValueError(
                            f"Compose sidecars ({safe_compose_label}) are not supported on -e modal; use -e docker, external stage(hosts=..., env=...), or pass --dangerously-allow-modal-compose"
                        )
                    if not warned_modal_compose:
                        print(
                            f"WARNING: --dangerously-allow-modal-compose enabled for {safe_compose_label}; Harbor 0.27.0 _ModalDinD applies [environment].network_mode before docker compose build/pull (breaking no-network pulls) and uses separate bridge netns on CPU VMs (breaking 127.0.0.1 sidecar probes).",
                            file=sys.stderr,
                        )
                        warned_modal_compose = True
                rel_label = safe_compose_label
                compose_text = read_regular_text(
                    filename,
                    label=rel_label,
                    context=rel_label,
                    dir_fd=dir_fd,
                )
                canonical_doc, custom_dfs = validate_compose_manifest(
                    compose_text,
                    filename=rel_label,
                    allowed_vars=allowed_vars,
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
                )
                for ctx_rel, df_rel in custom_dfs:
                    check_custom_compose_dockerfile_pinned(
                        dir_fd,
                        subdir_label=subdir_label,
                        context_rel=ctx_rel,
                        dockerfile_rel=df_rel,
                        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    )
                write_canonical_compose_pinned(
                    dir_fd,
                    filename,
                    canonical_doc,
                    label=rel_label,
                )
        finally:
            os.close(dir_fd)


def starts_braced_env_ref(text: str, idx: int) -> bool:
    return idx + 1 < len(text) and text[idx + 1] == "{"


def extract_toml_interpolated_vars(text: str) -> set[str]:
    found: set[str] = set()
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if ch != "$":
            idx += 1
            continue
        if starts_braced_env_ref(text, idx):
            matched = toml_braced_env_re.match(text, idx)
            if matched is None:
                raise ValueError(
                    f"unsupported template interpolation syntax in task.toml env/headers: {text!r}"
                )
            found.add(matched.group(1))
            idx = matched.end()
            continue
        ident = env_ident_re.match(text, idx + 1)
        if ident is not None:
            found.add(ident.group(0))
            idx = ident.end()
            continue
        idx += 1
    return found


def collect_mapping_env_vars(node: object, found: set[str]) -> None:
    if not isinstance(node, Mapping):
        return
    for val in cast(Mapping[object, object], node).values():
        if isinstance(val, str):
            found.update(extract_toml_interpolated_vars(val))


def collect_mcp_header_env_vars(node: object, found: set[str]) -> None:
    if not isinstance(node, (list, tuple)):
        return
    for entry in cast(Sequence[object], node):
        if isinstance(entry, Mapping):
            collect_mapping_env_vars(
                cast(Mapping[object, object], entry).get("headers"), found
            )


def collect_stage_toml_env_vars(
    stage_container: Mapping[object, object], found: set[str]
) -> None:
    for table_key in ("environment", "verifier", "solution", "agent"):
        sub = stage_container.get(table_key)
        if not isinstance(sub, Mapping):
            continue
        sub_map = cast(Mapping[object, object], sub)
        collect_mapping_env_vars(sub_map.get("env"), found)
        if table_key == "environment":
            collect_mcp_header_env_vars(sub_map.get("mcp_servers"), found)
        if table_key == "verifier":
            v_env = sub_map.get("environment")
            if isinstance(v_env, Mapping):
                v_env_map = cast(Mapping[object, object], v_env)
                collect_mapping_env_vars(v_env_map.get("env"), found)
                collect_mcp_header_env_vars(v_env_map.get("mcp_servers"), found)


def collect_task_toml_env_vars(node: object) -> set[str]:
    found: set[str] = set()
    if not isinstance(node, Mapping):
        return found
    root_map = cast(Mapping[object, object], node)
    collect_stage_toml_env_vars(root_map, found)
    raw_steps = root_map.get("steps")
    if isinstance(raw_steps, (list, tuple)):
        for step_obj in cast(Sequence[object], raw_steps):
            if isinstance(step_obj, Mapping):
                collect_stage_toml_env_vars(
                    cast(Mapping[object, object], step_obj), found
                )
    return found


def validate_task_toml_and_dockerfiles(
    task_dir: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    env_backend: str = "docker",
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    warn_vanilla: bool = True,
    display_task_dir: Path | None = None,
    resolve_hosts: bool = False,
) -> dict[str, object]:
    task_toml = load_task_toml(task_dir)
    referenced = collect_task_toml_env_vars(task_toml)
    exposed = sorted(
        name for name in referenced if name in child_env and name not in allowed_vars
    )
    if exposed:
        joined = ", ".join(exposed)
        raise ValueError(
            f"task.toml interpolates unapproved host env var(s): {joined}; declare shared vars under [env] in ria.toml"
        )

    stage_dirs = discover_compose_dirs(task_dir)
    validate_task_hard_invariants(
        task_toml,
        stage_dirs=stage_dirs,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        env_backend=env_backend,
        resolve_hosts=resolve_hosts,
    )
    strict_violations = collect_strict_task_violations(task_dir, task_toml)
    if strict_violations:
        if not dangerously_allow_vanilla_tasks:
            joined = "; ".join(
                sanitize_terminal_text(item) for item in strict_violations
            )
            raise ValueError(
                f"task failed strict ria validation ({len(strict_violations)} violation(s)): {joined}; pass --dangerously-allow-vanilla-tasks for external Harbor tasks"
            )
        if warn_vanilla:
            emit_vanilla_warning_banner(
                display_task_dir if display_task_dir is not None else task_dir,
                strict_violations,
            )
    return task_toml


def is_strict_step_dir(subdir_label: str, *, strict: bool) -> bool:
    return strict and subdir_label.startswith("steps/")


def validate_task_before_harbor(
    target: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    env_backend: str = "docker",
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    dangerously_allow_modal_compose: bool = False,
    preset: agent_preset | None = None,
    resolved_model: str | None = None,
    shared_env_templates: Mapping[str, str] | None = None,
    warn_vanilla: bool = True,
    display_task_dir: Path | None = None,
    resolve_hosts: bool = False,
) -> None:
    task_toml = validate_task_toml_and_dockerfiles(
        target,
        child_env=child_env,
        allowed_vars=allowed_vars,
        env_backend=env_backend,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
        warn_vanilla=warn_vanilla,
        display_task_dir=display_task_dir,
        resolve_hosts=resolve_hosts,
    )
    if preset is not None:
        validate_agent_preset_against_task(
            task_toml,
            preset=preset,
            dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            resolved_model=resolved_model,
            shared_env_templates=shared_env_templates,
        )
    validate_and_stage_canonical_compose_manifests(
        target,
        allowed_vars=allowed_vars,
        env_backend=env_backend,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
        dangerously_allow_modal_compose=dangerously_allow_modal_compose,
    )


def collect_task_referenced_env_vars(
    task_dir: Path,
    task_toml: Mapping[str, object],
    *,
    strict: bool = False,
) -> frozenset[str]:
    referenced = set(collect_task_toml_env_vars(task_toml))
    target_filenames = (canonical_compose_filename,) if strict else compose_filenames
    for subdir_label, sub_dir in discover_compose_dirs(task_dir):
        if is_strict_step_dir(subdir_label, strict=strict):
            continue
        dir_fd = open_dir_checked(
            sub_dir,
            label=subdir_label,
            context=f"task {subdir_label}",
        )
        try:
            for filename in target_filenames:
                try:
                    _ = os.stat(
                        filename,
                        dir_fd=dir_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                rel_label = sanitize_terminal_text(f"{subdir_label}/{filename}")
                text = read_regular_text(
                    filename,
                    label=rel_label,
                    context=rel_label,
                    dir_fd=dir_fd,
                )
                parsed = parse_compose_manifest(text, filename=rel_label)
                services = parsed.get("services")
                if not isinstance(services, Mapping):
                    continue
                for svc in cast(Mapping[object, object], services).values():
                    if not isinstance(svc, Mapping):
                        continue
                    svc_env = cast(Mapping[object, object], svc).get("environment")
                    if isinstance(svc_env, Mapping):
                        for val in cast(Mapping[object, object], svc_env).values():
                            if isinstance(val, str):
                                referenced.update(env_var_re.findall(val))
        finally:
            os.close(dir_fd)
    return frozenset(referenced)


def is_regular_dir_stat(st: os.stat_result) -> bool:
    return not stat.S_ISLNK(st.st_mode) and stat.S_ISDIR(st.st_mode)


def stage_task_for_run(
    stack: ExitStack,
    resolved_task: Path,
    task_id: str,
    *,
    qa: bool,
    allowed_vars: frozenset[str] | None = None,
    dangerously_allow_unpinned_containers: bool = False,
) -> Path:
    if qa:
        tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-qa-"))
        return stage_qa_task_in_tempdir(
            resolved_task,
            task_id,
            tmp_root,
            allowed_vars=allowed_vars if allowed_vars is not None else frozenset(),
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
    tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-run-"))
    os.chmod(tmp_root, private_dir_mode)
    staged = Path(tmp_root) / task_id
    copy_task_tree_safe(resolved_task, staged)
    return staged
