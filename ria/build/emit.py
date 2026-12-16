import os
import shutil
import stat
import subprocess
import tempfile
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from pathlib import Path

from ria.build.render_docker import prepare_context_and_dockerfile
from ria.build.render_sidecar import render_compose
from ria.build.render_toml import (
    render_task_toml,
    write_instruction,
    write_optional_qa_notes,
)
from ria.build.source_stage import (
    copy_optional_solve_script,
    resolve_excluded_solve_rel_path,
    resolve_task_source,
)
from ria.core.exec_bin import (
    build_minimal_tool_env,
    sanitize_path_env,
    validate_trusted_executable_path,
)
from ria.core.file_io import write_regular_text_pinned
from ria.core.json_toml import validate_task_id
from ria.core.tree_io import (
    copy_dir_fd_to_fd_checked,
    remove_tree_at_fd,
)
from ria.core.trust import (
    file_mode,
    open_dir_checked,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
    private_dir_mode,
    private_exec_mode,
    private_file_mode,
)
from ria.model.generator import generator
from ria.model.task import task
from ria.policy.bundle import (
    apply_harbor_overrides,
    parse_set_args,
    render_test_sh,
    source_copy_limits,
)
from ria.policy.loader import resolve_task_class


@dataclass(frozen=True, slots=True)
class build_result:
    """Summary returned by `build_tasks`."""

    gen: generator[task]
    written: list[Path]


def should_skip_harbor_lint(
    harbor_bin: str | None,
    task_dirs: Sequence[Path],
) -> bool:
    return harbor_bin is None or not task_dirs


def run_harbor_lint(task_dirs: Sequence[Path]) -> None:
    raw_bin = shutil.which("harbor", path=sanitize_path_env(os.environ.get("PATH")))
    if should_skip_harbor_lint(raw_bin, task_dirs):
        return
    assert raw_bin is not None
    harbor_bin = validate_trusted_executable_path(raw_bin, context="harbor CLI")
    with tempfile.TemporaryDirectory(prefix="ria-lint-") as lint_root_str:
        lint_root = Path(lint_root_str)
        os.chmod(lint_root, private_dir_mode)
        lint_fd = open_dir_checked(
            lint_root,
            label=lint_root_str,
            context="harbor lint",
        )
        staged_paths: list[str] = []
        try:
            write_regular_text_pinned(
                lint_fd,
                "dataset.toml",
                "",
                mode=private_file_mode,
                overwrite=False,
                label=str(lint_root / "dataset.toml"),
                context="harbor lint",
            )
            for idx, task_dir in enumerate(task_dirs):
                src_fd, src_canonical = open_dir_no_symlinks(
                    task_dir,
                    context="harbor lint",
                    allow_create=False,
                )
                try:
                    slot_name = str(idx)
                    slot_fd = open_or_create_dir_checked(
                        slot_name,
                        label=str(lint_root / slot_name),
                        context="harbor lint",
                        dir_fd=lint_fd,
                    )
                    try:
                        dst_name = validate_task_id(src_canonical.name)
                        dst_fd = open_or_create_dir_checked(
                            dst_name,
                            label=str(lint_root / slot_name / dst_name),
                            context="harbor lint",
                            dir_fd=slot_fd,
                        )
                        try:
                            copy_dir_fd_to_fd_checked(
                                src_fd,
                                dst_fd,
                                limits=source_copy_limits,
                                context="harbor lint",
                                preserve_exec=True,
                            )
                        finally:
                            os.close(dst_fd)
                        staged_paths.append(str(lint_root / slot_name / dst_name))
                    finally:
                        os.close(slot_fd)
                finally:
                    os.close(src_fd)
        finally:
            os.close(lint_fd)
        cmd = [harbor_bin, "lint", "--", *staged_paths]
        proc = subprocess.run(
            cmd,
            cwd=lint_root_str,
            env=build_minimal_tool_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        output = (proc.stdout + "\n" + proc.stderr).strip()
        raise RuntimeError(f"harbor lint failed:\n{output}")


def is_foreign_owned_stat(st: os.stat_result) -> bool:
    return st.st_uid != os.geteuid()


def overlaps_build_source(source_path: Path, target_canonical: Path) -> bool:
    return (
        target_canonical == Path("/")
        or target_canonical == source_path
        or source_path.is_relative_to(target_canonical)
        or target_canonical.is_relative_to(source_path)
    )


def check_build_output_overlap(source_path: Path, target_canonical: Path) -> None:
    if overlaps_build_source(source_path, target_canonical):
        raise ValueError(f"task output path overlaps task source: {target_canonical}")


def build_task(
    item: task,
    *,
    into: Path,
    with_hints: bool = False,
    overrides: Mapping[str, object] | None = None,
    seed: int | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
    dangerously_allow_extra_toml: bool = False,
    dangerously_allow_sidecar_host_env: bool = False,
) -> Path:
    """Emit a single vanilla Harbor `tasks/<id>/` directory."""
    safe_id = validate_task_id(item.id)
    source = resolve_task_source(type(item))
    spec = (
        apply_harbor_overrides(item.build(), overrides) if overrides else item.build()
    )
    assert spec.agent.user is not None
    assert spec.agent.workdir is not None
    assert spec.verifier.user is not None
    assert spec.verifier.workdir is not None

    into_fd, canonical_into = open_dir_no_symlinks(
        into,
        context="build_task output",
        allow_create=True,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        target_canonical = canonical_into / safe_id
        check_build_output_overlap(source.path, target_canonical)
        try:
            existing_st = os.stat(
                safe_id,
                dir_fd=into_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            existing_st = None
        if existing_st is not None:
            if stat.S_ISLNK(existing_st.st_mode):
                raise ValueError(
                    f"task output path cannot be a symlink: {target_canonical}"
                )
            if is_foreign_owned_stat(existing_st):
                raise ValueError(
                    f"task output path is foreign-owned: {target_canonical}"
                )

        config_json = item.dump_config(seed=seed, overrides=overrides)
        excluded_solve_rel = resolve_excluded_solve_rel_path(spec.solve, source)
        tmp_stage = Path(tempfile.mkdtemp(prefix=".ria-build-", dir=canonical_into))
        os.chmod(tmp_stage, private_dir_mode)
        stage_fd = open_dir_checked(
            tmp_stage.name,
            label=str(tmp_stage),
            context="build_task staging",
            dir_fd=into_fd,
        )
        try:
            write_instruction(
                tmp_stage,
                item,
                with_hints=with_hints,
                task_dir_fd=stage_fd,
            )
            write_regular_text_pinned(
                stage_fd,
                "task.toml",
                render_task_toml(
                    item,
                    spec,
                    task_spec=source.container_spec,
                    dangerously_allow_extra_toml=dangerously_allow_extra_toml,
                ),
                mode=file_mode,
                overwrite=False,
                label=str(tmp_stage / "task.toml"),
                context="task.toml",
            )

            needs_separate_verifier_dockerfile = (
                spec.verifier.container != spec.agent.container
                or bool(spec.agent.sidecars)
                or bool(spec.verifier.sidecars)
            )
            shared_verifier_workdir = (
                spec.verifier.workdir
                if (
                    not needs_separate_verifier_dockerfile
                    and spec.verifier.workdir != "/"
                    and spec.verifier.workdir != spec.agent.workdir
                )
                else None
            )

            env_dir = tmp_stage / "environment"
            env_fd = open_or_create_dir_checked(
                "environment",
                label=str(env_dir),
                context="build_task staging",
                dir_fd=stage_fd,
            )
            try:
                prepare_context_and_dockerfile(
                    spec.agent.container,
                    context_dir=env_dir,
                    context_fd=env_fd,
                    task_id=safe_id,
                    config_json=config_json,
                    source=source,
                    user=spec.agent.user,
                    workdir=spec.agent.workdir,
                    extra_verifier_workdir=shared_verifier_workdir,
                    include_tests=False,
                    label="agent base image",
                    excluded_solve_rel=excluded_solve_rel,
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
                )
                write_optional_qa_notes(
                    tmp_stage,
                    item,
                    env_fd=env_fd,
                )
                if spec.agent.sidecars:
                    write_regular_text_pinned(
                        env_fd,
                        "docker-compose.yaml",
                        render_compose(
                            spec.agent.sidecars,
                            stage_dir=env_dir,
                            stage_fd=env_fd,
                            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
                            dangerously_allow_sidecar_host_env=dangerously_allow_sidecar_host_env,
                        ),
                        mode=file_mode,
                        overwrite=False,
                        label=str(env_dir / "docker-compose.yaml"),
                        context="docker-compose.yaml",
                    )
            finally:
                os.close(env_fd)

            copy_optional_solve_script(
                tmp_stage,
                spec.solve,
                task_dir_fd=stage_fd,
            )

            tests_dir = tmp_stage / "tests"
            tests_fd = open_or_create_dir_checked(
                "tests",
                label=str(tests_dir),
                context="build_task staging",
                dir_fd=stage_fd,
            )
            try:
                write_regular_text_pinned(
                    tests_fd,
                    "test.sh",
                    render_test_sh(
                        item,
                        spec,
                        task_spec=source.container_spec,
                    ),
                    mode=private_exec_mode,
                    overwrite=False,
                    label=str(tests_dir / "test.sh"),
                    context="test.sh",
                )
                if needs_separate_verifier_dockerfile:
                    prepare_context_and_dockerfile(
                        spec.verifier.container,
                        context_dir=tests_dir,
                        context_fd=tests_fd,
                        task_id=safe_id,
                        config_json=config_json,
                        source=source,
                        user=spec.verifier.user,
                        workdir=spec.verifier.workdir,
                        include_tests=True,
                        label="verifier base image",
                        excluded_solve_rel=excluded_solve_rel,
                        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                        dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
                    )
                if spec.verifier.sidecars:
                    write_regular_text_pinned(
                        tests_fd,
                        "docker-compose.yaml",
                        render_compose(
                            spec.verifier.sidecars,
                            stage_dir=tests_dir,
                            stage_fd=tests_fd,
                            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
                            dangerously_allow_sidecar_host_env=dangerously_allow_sidecar_host_env,
                        ),
                        mode=file_mode,
                        overwrite=False,
                        label=str(tests_dir / "docker-compose.yaml"),
                        context="docker-compose.yaml",
                    )
            finally:
                os.close(tests_fd)

            os.close(stage_fd)
            stage_fd = -1
            remove_tree_at_fd(
                into_fd,
                safe_id,
                label=str(target_canonical),
                context="build_task output",
                require_owner=True,
            )
            os.rename(
                tmp_stage.name,
                safe_id,
                src_dir_fd=into_fd,
                dst_dir_fd=into_fd,
            )
        except BaseException:
            if stage_fd >= 0:
                os.close(stage_fd)
            remove_tree_at_fd(
                into_fd,
                tmp_stage.name,
                label=str(tmp_stage),
                context="build_task cleanup",
                require_owner=True,
            )
            raise
    finally:
        os.close(into_fd)
    return into / safe_id


def build_tasks(
    target: str,
    *,
    into: Path | None = None,
    dry_run: bool = False,
    with_hints: bool = False,
    prune: bool = True,
    lint: bool = True,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
    dangerously_allow_extra_toml: bool = False,
    dangerously_allow_sidecar_host_env: bool = False,
    overrides: Sequence[str] = (),
) -> build_result:
    """Resolve a task template, enumerate tasks, emit Harbor dirs, and lint."""
    task_cls = resolve_task_class(target)
    knobs, harbor_overrides = parse_set_args(overrides, task_cls=task_cls)
    gen = task_cls.generate(prune=prune, **knobs)
    if dry_run:
        return build_result(gen=gen, written=[])

    out_dir = into if into is not None else Path("tasks")
    written = [
        build_task(
            item,
            into=out_dir,
            with_hints=with_hints,
            overrides=harbor_overrides,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
            dangerously_allow_extra_toml=dangerously_allow_extra_toml,
            dangerously_allow_sidecar_host_env=dangerously_allow_sidecar_host_env,
        )
        for item in gen.tasks
    ]
    if lint and written:
        run_harbor_lint(written)
    return build_result(gen=gen, written=written)
