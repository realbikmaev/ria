import json
import os
import stat
import tempfile
from collections.abc import Mapping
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
from ria.core.json_toml import (
    load_task_toml,
    task_id_from_toml,
    validate_task_id,
)
from ria.core.tree_io import (
    copy_dir_fd_checked,
    remove_tree_at_fd,
    tree_limits,
)
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
    open_dir_no_symlinks,
    private_dir_mode,
)
from ria.parse.compose_paths import read_compose_relative_text
from ria.parse.compose_policy import validate_compose_manifest
from ria.parse.compose_yaml import compose_filenames
from ria.parse.dockerfile_check import (
    dockerfile_remote_add_sources_text,
    dockerfile_unpinned_refs_text,
    ensure_no_remote_add_sources,
    ensure_refs_pinned,
)
from ria.parse.stage_rules import (
    default_agent_workdir,
    validate_stage_workdir,
)
from ria.policy.bundle import qa_notes_rel_path
from ria.policy.invariants import validate_task_hard_invariants
from ria.policy.strict_bundle import collect_strict_task_violations
from ria.qa.mirror import (
    append_qa_layers_to_dockerfile,
    mirror_task_without_secrets,
    write_qa_instruction,
    write_qa_task_toml,
)
from ria.qa.redact_compose import empty_allowed_vars
from ria.qa.tree_copy import (
    is_regular_dir_stat,
    max_task_tree_bytes,
    max_task_tree_depth,
    max_task_tree_dirs,
    max_task_tree_files,
)

dot_leaf_names = frozenset({".", ".."})


def has_verifier_venv_files(snapshot_dir: Path) -> bool:
    verifier_venv_src = snapshot_dir / "tests" / "venv"
    return (verifier_venv_src / "pyproject.toml").is_file() and (
        verifier_venv_src / "uv.lock"
    ).is_file()


def load_qa_notes(task_dir: Path) -> str | None:
    """Load materialized `qa_notes.txt` without importing or executing task code."""
    notes_path = task_dir / qa_notes_rel_path
    try:
        _ = os.lstat(notes_path)
    except FileNotFoundError:
        return None
    text = read_regular_text(
        notes_path,
        max_bytes=max_metadata_file_bytes,
        context="qa notes",
    ).strip()
    return text if text else None


def is_nonempty_stripped_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def read_workdir(task_toml_data: Mapping[str, object]) -> str:
    env_table = task_toml_data.get("environment")
    if isinstance(env_table, Mapping):
        raw = cast(Mapping[str, object], env_table).get("workdir")
        if is_nonempty_stripped_str(raw):
            return validate_stage_workdir(cast(str, raw).strip(), allow_system=False)
    return default_agent_workdir


def discover_qa_stage_dirs(task_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for subdir_name in ("environment", "tests"):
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
    return found


def validate_qa_staged_source(
    tmp_stage: Path,
    prod_toml: Mapping[str, object],
    *,
    allowed_vars: frozenset[str],
    dangerously_allow_unpinned_containers: bool,
) -> None:
    ensure_no_dotenv_entries_in_tree(tmp_stage, context="QA task bundle")
    stage_dirs = discover_qa_stage_dirs(tmp_stage)
    validate_task_hard_invariants(
        prod_toml,
        stage_dirs=stage_dirs,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )
    violations = collect_strict_task_violations(tmp_stage, prod_toml)
    if violations:
        details = "\n".join(f"  - {item}" for item in violations)
        raise ValueError(f"QA staging requires a strict ria task bundle:\n{details}")

    for subdir_label, sub_dir in stage_dirs:
        dir_fd = open_dir_checked(
            sub_dir,
            label=subdir_label,
            context=f"task {subdir_label}",
        )
        try:
            for name in sorted(os.listdir(dir_fd)):
                if is_env_secret_filename(name):
                    raise ValueError(
                        f"unexpected dotenv file in {subdir_label}/{name}; remove task-level Compose .env files"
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
                rel_label = f"{subdir_label}/{filename}"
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
                    dangerously_allow_vanilla_tasks=False,
                )
                for ctx_rel, df_rel in custom_dfs:
                    df_text = read_compose_relative_text(
                        dir_fd,
                        subdir_label=subdir_label,
                        context_rel=ctx_rel,
                        dockerfile_rel=df_rel,
                    )
                    rel_path = PurePosixPath(ctx_rel) / PurePosixPath(df_rel)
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
                rendered_compose = (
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
                    rendered_compose,
                    overwrite=True,
                    label=rel_label,
                    context="canonical Compose",
                )
        finally:
            os.close(dir_fd)


def is_foreign_owned_stat(st: os.stat_result) -> bool:
    return st.st_uid != os.geteuid()


def check_existing_qa_leaf(
    parent_fd: int,
    leaf: str,
    *,
    label: Path,
) -> None:
    try:
        dst_st = os.stat(
            leaf,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    if stat.S_ISLNK(dst_st.st_mode):
        raise ValueError(f"QA staging destination cannot be a symlink: {label}")
    if not stat.S_ISDIR(dst_st.st_mode):
        raise ValueError(
            f"QA staging destination must be a directory (not a file): {label}"
        )
    if is_foreign_owned_stat(dst_st):
        raise ValueError(f"QA staging destination is foreign-owned: {label}")


def overlaps_qa_source(src_canonical: Path, target_canonical: Path) -> bool:
    return (
        target_canonical == Path("/")
        or target_canonical == src_canonical
        or src_canonical.is_relative_to(target_canonical)
        or target_canonical.is_relative_to(src_canonical)
    )


def check_qa_destination_overlap(
    src_canonical: Path,
    target_canonical: Path,
    *,
    raw_dst: Path,
) -> None:
    if overlaps_qa_source(src_canonical, target_canonical):
        raise ValueError(f"unsafe QA staging destination: {raw_dst}")


def is_invalid_qa_leaf(leaf: str) -> bool:
    return not leaf or leaf in dot_leaf_names


def validate_qa_destination_leaf(dst: Path) -> str:
    if ".." in dst.parts:
        raise ValueError(f"QA staging destination cannot contain '..': {dst}")
    leaf = dst.name
    if is_invalid_qa_leaf(leaf):
        raise ValueError(f"unsafe QA staging destination: {dst}")
    return leaf


def stage_qa_task(
    task_dir: Path,
    dst: Path,
    *,
    allowed_vars: frozenset[str] = empty_allowed_vars,
    dangerously_allow_unpinned_containers: bool = False,
) -> Path:
    """Clone a built Harbor task into `dst` configured for white-box QA auditing."""
    if ".." in task_dir.parts:
        raise ValueError(f"QA task source cannot contain '..': {task_dir}")
    leaf = validate_qa_destination_leaf(dst)
    src_fd, src_canonical = open_dir_no_symlinks(
        task_dir,
        context="QA task source",
        allow_create=False,
    )
    try:
        parent_fd, parent_canonical = open_dir_no_symlinks(
            dst.parent,
            context="QA staging destination",
            allow_create=True,
            require_trusted_ancestors=True,
            require_trusted_target=True,
        )
        try:
            target_canonical = parent_canonical / leaf
            check_qa_destination_overlap(
                src_canonical,
                target_canonical,
                raw_dst=dst,
            )
            check_existing_qa_leaf(
                parent_fd,
                leaf,
                label=target_canonical,
            )

            tmp_stage = Path(
                tempfile.mkdtemp(prefix=".ria-qa-stage-", dir=parent_canonical)
            )
            os.chmod(tmp_stage, private_dir_mode)
            try:
                copy_dir_fd_checked(
                    src_fd,
                    tmp_stage,
                    limits=tree_limits(
                        max_depth=max_task_tree_depth,
                        max_files=max_task_tree_files,
                        max_dirs=max_task_tree_dirs,
                        max_bytes=max_task_tree_bytes,
                    ),
                    context="task tree",
                    tree_filter=None,
                    preserve_exec=True,
                )

                prod_toml = load_task_toml(tmp_stage)
                validate_qa_staged_source(
                    tmp_stage,
                    prod_toml,
                    allowed_vars=allowed_vars,
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                )
                task_id = task_id_from_toml(prod_toml, fallback=src_canonical.name)
                workdir = read_workdir(prod_toml)
                qa_notes = load_qa_notes(tmp_stage)

                snapshot_dir = mirror_task_without_secrets(tmp_stage)
                has_verifier_venv = has_verifier_venv_files(snapshot_dir)

                append_qa_layers_to_dockerfile(
                    tmp_stage,
                    workdir=workdir,
                    has_verifier_venv=has_verifier_venv,
                )
                write_qa_task_toml(
                    tmp_stage,
                    prod_toml,
                    workdir=workdir,
                )
                write_qa_instruction(
                    tmp_stage,
                    task_id,
                    workdir=workdir,
                    qa_notes=qa_notes,
                    has_verifier_venv=has_verifier_venv,
                )
                remove_tree_at_fd(
                    parent_fd,
                    leaf,
                    label=str(target_canonical),
                    context="QA staging destination",
                    require_owner=True,
                )
                os.rename(
                    tmp_stage.name,
                    leaf,
                    src_dir_fd=parent_fd,
                    dst_dir_fd=parent_fd,
                )
            except BaseException:
                remove_tree_at_fd(
                    parent_fd,
                    tmp_stage.name,
                    label=str(tmp_stage),
                    context="QA staging cleanup",
                    require_owner=True,
                )
                raise
            return target_canonical
        finally:
            os.close(parent_fd)
    finally:
        os.close(src_fd)


def stage_qa_task_in_tempdir(
    task_dir: Path,
    task_id: str,
    tmp_root: str,
    *,
    allowed_vars: frozenset[str] = empty_allowed_vars,
    dangerously_allow_unpinned_containers: bool = False,
) -> Path:
    root_path = Path(tmp_root)
    safe_id = validate_task_id(task_id)
    dst = root_path / safe_id
    if dst.parent != root_path:
        raise ValueError(f"QA staging path escaped temporary directory: {dst}")
    return stage_qa_task(
        task_dir,
        dst,
        allowed_vars=allowed_vars,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )
