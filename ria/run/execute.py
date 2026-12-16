import os
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from ria.core.json_toml import load_task_toml
from ria.core.trust import private_dir_mode
from ria.qa.stage import stage_qa_task_in_tempdir
from ria.qa.tree_copy import copy_task_tree_from_fd
from ria.run.config import (
    load_config_from_fd,
    load_env_lookup_from_fd,
    open_config_context,
    open_task_dir_fd,
    read_task_id,
    resolve_preset,
    ria_config,
    run_result,
    validate_backend_identifier,
)
from ria.run.harbor_cmd import (
    append_agent_attestation_to_dockerfile,
    build_harbor_command,
    enter_isolated_harbor_cwd,
    require_harbor_cli,
)
from ria.run.outcome import (
    ensure_private_job_dir,
    read_trial_outcome,
    resolve_job_dir,
)
from ria.run.preflight import (
    collect_task_referenced_env_vars,
    validate_task_before_harbor,
)
from ria.run.strict_preset import validate_strict_agent_preset


def run_task(
    task_dir: Path,
    *,
    agent: str = "oracle",
    env: str = "docker",
    model: str | None = None,
    effort: str | None = None,
    into: Path | None = None,
    qa: bool = False,
    dry_run: bool = False,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    dangerously_allow_modal_compose: bool = False,
    root: Path | None = None,
) -> run_result:
    """Run a built Harbor task via `harbor run` using a `ria.toml` preset."""
    if qa and dangerously_allow_vanilla_tasks:
        raise ValueError(
            "--qa cannot be combined with --dangerously-allow-vanilla-tasks"
        )
    _ = validate_backend_identifier(env)
    with ExitStack() as stack:
        task_fd, canonical_task = open_task_dir_fd(task_dir)
        task_fd_open = True

        def close_task_fd() -> None:
            nonlocal task_fd_open
            if task_fd_open:
                task_fd_open = False
                os.close(task_fd)

        _ = stack.callback(close_task_fd)
        config_fd, config_root, job_base = open_config_context(
            stack,
            canonical_task,
            root=root,
        )
        cfg = (
            load_config_from_fd(config_fd, config_root)
            if config_fd is not None and config_root is not None
            else ria_config()
        )
        preset = resolve_preset(
            agent,
            cfg,
            searched_cwd=job_base if config_root is None else None,
        )
        if not dangerously_allow_vanilla_tasks:
            validate_strict_agent_preset(
                preset,
                resolved_model=model,
                shared_env_templates=cfg.env,
            )
        lookup_env = load_env_lookup_from_fd(config_fd, config_root)

        tmp_raw_root = stack.enter_context(
            tempfile.TemporaryDirectory(prefix="ria-run-")
        )
        os.chmod(tmp_raw_root, private_dir_mode)
        raw_snapshot = Path(tmp_raw_root) / "staged-src"
        copy_task_tree_from_fd(task_fd, raw_snapshot)
        close_task_fd()

        task_id = read_task_id(raw_snapshot)
        job_dir = resolve_job_dir(
            job_base,
            task_id,
            tag="qa" if qa else "",
            into=into,
        )
        harbor_bin = "harbor"
        if not dry_run:
            harbor_bin = require_harbor_cli()
            job_dir = ensure_private_job_dir(job_dir)

        if qa:
            tmp_qa_root = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="ria-qa-")
            )
            target = stage_qa_task_in_tempdir(
                raw_snapshot,
                task_id,
                tmp_qa_root,
                allowed_vars=frozenset(cfg.env.keys()),
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )
        else:
            target = Path(tmp_raw_root) / task_id
            if target != raw_snapshot:
                _ = raw_snapshot.rename(target)

        harbor_cwd = None if dry_run else enter_isolated_harbor_cwd(stack)
        task_toml = load_task_toml(target)
        referenced_shared = collect_task_referenced_env_vars(
            target,
            task_toml,
            strict=not dangerously_allow_vanilla_tasks,
        )
        cmd, child_env, env_keys = build_harbor_command(
            canonical_task if dry_run else target,
            job_dir,
            preset,
            env_backend=env,
            model=model,
            effort=effort,
            lookup_env=lookup_env,
            shared_env=cfg.env,
            resolve_endpoints=not dry_run,
            adapter_parent_dir=harbor_cwd,
            referenced_shared_keys=referenced_shared,
            strict_agy_attest=not dangerously_allow_vanilla_tasks,
            harbor_bin=harbor_bin,
        )
        allowed_compose_vars = frozenset(cfg.env.keys())
        validate_task_before_harbor(
            target,
            child_env=child_env,
            allowed_vars=allowed_compose_vars,
            env_backend=env,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            dangerously_allow_modal_compose=dangerously_allow_modal_compose,
            preset=preset,
            resolved_model=model,
            shared_env_templates=cfg.env,
            display_task_dir=canonical_task,
            resolve_hosts=not dry_run,
        )
        if not dangerously_allow_vanilla_tasks:
            append_agent_attestation_to_dockerfile(
                target,
                task_toml=task_toml,
                preset=preset,
            )
        if dry_run:
            return run_result(
                tuple(cmd),
                job_dir,
                env_keys,
                0,
                None,
                None,
            )
        assert harbor_cwd is not None
        proc = subprocess.run(
            cmd,
            env=child_env,
            cwd=harbor_cwd,
            stdin=subprocess.DEVNULL,
            check=False,
        )

    reward, exc = read_trial_outcome(job_dir)
    return run_result(
        tuple(cmd),
        job_dir,
        env_keys,
        proc.returncode,
        reward,
        exc,
    )
