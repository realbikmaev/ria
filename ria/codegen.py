import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import cast, final, override

from pydantic import BaseModel

from ria.agent import (
    format_baked_agent_spec,
    render_agent_fetch_stage,
    render_agent_post_user_layers,
    render_agent_runtime_layers,
)
from ria.container import (
    container,
    dockerfile_remote_add_sources_text,
    dockerfile_unpinned_refs_text,
    ensure_no_remote_add_sources,
    ensure_refs_pinned,
    image,
    parse_dockerfile,
    parsed_dockerfile,
    sidecar,
)
from ria.fs import (
    copy_dir_fd_to_fd_checked,
    copy_regular_file,
    exec_mode,
    file_mode,
    is_env_secret_filename,
    is_root_owned_sticky_dir,
    is_trusted_dir_stat,
    is_trusted_file_stat,
    max_metadata_file_bytes,
    open_dir_checked,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
    open_regular_file_checked,
    private_dir_mode,
    private_exec_mode,
    private_file_mode,
    read_bounded_text,
    read_regular_text,
    remove_tree_at_fd,
    safe_open_flags,
    tree_limits,
    validate_task_id,
    write_regular_text_pinned,
)
from ria.generator import generator
from ria.harbor import (
    dangerous_env_names,
    dangerous_env_prefixes,
    harbor,
    sidecar_artifact_root,
    submission,
    validate_extra_toml,
    validate_harbor_metadata,
)
from ria.task import task
from ria.toml import dump_toml, dump_yaml

uv_image = "ghcr.io/astral-sh/uv@sha256:cf4eedcaa81655197f625739489effcbe71b61ceb1506f332c3facae5deceded"
uv_sync_flags = "--frozen --no-install-project --no-dev"
harbor_schema_version = "1.4"
allowed_ria_bins = frozenset({"/opt/ria/bin/ria", "/opt/venv/bin/ria"})
qa_notes_rel_path = Path("environment") / "ria" / "qa_notes.txt"
task_source_ignored_dirs = frozenset(
    {"__pycache__", ".git", ".venv", "test", "tests", "job", "tasks", "dist", "build"}
)
task_source_ignored_files = frozenset({".DS_Store", "solve.sh"})
source_copy_limits = tree_limits(
    max_depth=32,
    max_files=10_000,
    max_dirs=2_000,
    max_bytes=256 * 1024 * 1024,
)


@dataclass(frozen=True, slots=True)
class build_result:
    """Summary returned by `build_tasks`."""

    gen: generator[task]
    written: list[Path]


@dataclass(frozen=True, slots=True)
class task_source:
    """Located task module or package source and its container `--task` spec."""

    path: Path
    is_package: bool
    container_spec: str


dot_names = frozenset({".", ".."})


def should_skip_harbor_lint(
    harbor_bin: str | None,
    task_dirs: Sequence[Path],
) -> bool:
    return harbor_bin is None or not task_dirs


def run_harbor_lint(task_dirs: Sequence[Path]) -> None:
    harbor_bin = shutil.which("harbor")
    if should_skip_harbor_lint(harbor_bin, task_dirs):
        return
    assert harbor_bin is not None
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
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        output = (proc.stdout + "\n" + proc.stderr).strip()
        raise RuntimeError(f"harbor lint failed:\n{output}")


def is_harbor_override_key(
    key: str,
    task_fields: set[str] | frozenset[str],
    harbor_fields: frozenset[str],
) -> bool:
    return "." in key or (key not in task_fields and key in harbor_fields)


def parse_override_value(raw: str) -> object:
    try:
        return cast(object, json.loads(raw))
    except json.JSONDecodeError:
        return raw


def parse_set_args(
    items: Sequence[str],
    *,
    task_cls: type[task] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    knobs: dict[str, object] = {}
    harbor_overrides: dict[str, object] = {}
    task_fields = task_cls.field_names() if task_cls is not None else frozenset[str]()
    harbor_fields = frozenset(harbor.model_fields)
    for entry in items:
        if "=" not in entry:
            raise ValueError(f"--set expects key=value, got {entry!r}")
        key, raw_value = entry.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--set key must be non-empty, got {entry!r}")
        value = parse_override_value(raw_value)
        if is_harbor_override_key(
            key,
            task_fields,
            harbor_fields,
        ):
            harbor_overrides[key] = value
        else:
            knobs[key] = value
    return knobs, harbor_overrides


def is_concrete_task_subclass(obj: object) -> bool:
    return isinstance(obj, type) and issubclass(obj, task) and obj is not task


def collect_module_task_subclasses(module: ModuleType) -> list[type[task]]:
    return [
        cast(type[task], obj)
        for obj in cast(dict[str, object], vars(module)).values()
        if is_concrete_task_subclass(obj)
        and cast(type[task], obj).__module__ == module.__name__
    ]


def select_task_subclass(
    module: ModuleType,
    *,
    file_path: Path,
    raw_path: str,
    target: str,
    class_name: str | None,
) -> type[task]:
    if class_name is not None:
        candidate = cast(
            object,
            getattr(
                module,
                class_name,
                None,
            ),
        )
        if not is_concrete_task_subclass(candidate):
            raise ValueError(f"{target!r} is not a ria.task subclass")
        return cast(type[task], candidate)

    found = collect_module_task_subclasses(module)
    match found:
        case [only]:
            return only
        case []:
            raise ValueError(f"no ria.task subclass found in {file_path}")
        case _:
            names = ", ".join(cls.__name__ for cls in found)
            raise ValueError(
                f"multiple ria.task subclasses in {file_path} ({names}); pass {raw_path}:ClassName"
            )


def make_verified_module_spec(
    fullname: str,
    source_text: str,
    *,
    origin: str,
    is_package: bool,
) -> importlib.machinery.ModuleSpec:
    spec = importlib.machinery.ModuleSpec(
        fullname,
        checked_source_loader(source_text, origin),
        origin=origin,
        is_package=is_package,
    )
    spec.has_location = True
    if is_package:
        spec.submodule_search_locations = []
    return spec


def is_package_init_parts(rel_parts: tuple[str, ...]) -> bool:
    return rel_parts == ("__init__",)


def filter_other_package_finders[T](
    finders: Sequence[T],
    pkg_name: str,
) -> list[T]:
    return [
        finder
        for finder in finders
        if not (
            isinstance(finder, checked_package_finder) and finder.pkg_name == pkg_name
        )
    ]


def install_checked_package_finder(
    pkg_name: str,
    pkg_root: Path,
    *,
    expected_uid: int,
) -> None:
    if pkg_name == "ria":
        raise ValueError("task package cannot shadow 'ria'")
    sys.meta_path[:] = filter_other_package_finders(sys.meta_path, pkg_name)
    sys.meta_path.insert(
        0,
        checked_package_finder(
            pkg_name,
            pkg_root,
            expected_uid,
        ),
    )


def collect_stale_module_keys(pkg_name: str) -> list[str]:
    return [
        key for key in sys.modules if key == pkg_name or key.startswith(f"{pkg_name}.")
    ]


def matches_existing_package_root(existing_file: str | None, pkg_root: Path) -> bool:
    return existing_file is None or Path(existing_file).parent == pkg_root


def evict_conflicting_package_modules(pkg_name: str, pkg_root: Path) -> None:
    existing_pkg = sys.modules.get(pkg_name)
    existing_file = (
        cast(
            str | None,
            getattr(
                existing_pkg,
                "__file__",
                None,
            ),
        )
        if existing_pkg is not None
        else None
    )
    if matches_existing_package_root(existing_file, pkg_root):
        return
    stale = collect_stale_module_keys(pkg_name)
    for name in stale:
        del sys.modules[name]


def should_stop_ancestor_package_walk(
    cur_st: os.stat_result,
    *,
    is_leaf: bool,
    expected_uid: int,
    cur_fd: int,
    init_is_link: bool,
    init_trusted: bool,
) -> bool:
    return not is_leaf and (
        is_root_owned_sticky_dir(cur_st)
        or not is_trusted_dir_stat(
            cur_st,
            expected_uid=expected_uid,
            fd=cur_fd,
        )
        or init_is_link
        or not init_trusted
    )


def is_regular_non_symlink(st: os.stat_result, *, is_link: bool) -> bool:
    return not is_link and stat.S_ISREG(st.st_mode)


def verified_package_root_for(
    canonical_parent: Path, *, expected_uid: int
) -> Path | None:
    pkg: Path | None = None
    cur = canonical_parent
    while cur != cur.parent:
        is_leaf = cur == canonical_parent
        cur_fd, cur_canonical = open_dir_no_symlinks(
            cur,
            context="task package",
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=False,
            expected_uid=expected_uid,
        )
        try:
            cur_st = os.fstat(cur_fd)
            try:
                init_st = os.stat(
                    "__init__.py",
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                break
            init_is_link = stat.S_ISLNK(init_st.st_mode)
            init_trusted = False
            if is_regular_non_symlink(init_st, is_link=init_is_link):
                try:
                    init_fd = os.open(
                        "__init__.py",
                        safe_open_flags,
                        dir_fd=cur_fd,
                    )
                except OSError:
                    init_fd = -1
                if init_fd >= 0:
                    try:
                        init_fd_st = os.fstat(init_fd)
                        init_trusted = is_trusted_file_stat(
                            init_fd_st,
                            expected_uid=expected_uid,
                            fd=init_fd,
                        )
                    finally:
                        os.close(init_fd)
            if should_stop_ancestor_package_walk(
                cur_st,
                is_leaf=is_leaf,
                expected_uid=expected_uid,
                cur_fd=cur_fd,
                init_is_link=init_is_link,
                init_trusted=init_trusted,
            ):
                break
            if init_is_link:
                raise ValueError(
                    f"symlink refused in task package: {cur_canonical / '__init__.py'}"
                )
            if not is_trusted_dir_stat(
                cur_st,
                expected_uid=expected_uid,
                fd=cur_fd,
            ):
                raise ValueError(f"untrusted task package directory: {cur_canonical}")
            if not init_trusted:
                raise ValueError(
                    f"untrusted task package __init__.py: {cur_canonical / '__init__.py'}"
                )
            pkg = cur_canonical
        finally:
            os.close(cur_fd)
        cur = cur.parent
    return pkg


def import_verified_task_module(
    canonical_file: Path,
    *,
    source_text: str,
    expected_uid: int,
) -> ModuleType:
    pkg_root = verified_package_root_for(
        canonical_file.parent, expected_uid=expected_uid
    )
    if pkg_root is not None:
        pkg_name = pkg_root.name
        evict_conflicting_package_modules(pkg_name, pkg_root)
        install_checked_package_finder(
            pkg_name,
            pkg_root,
            expected_uid=expected_uid,
        )
        importlib.invalidate_caches()
        pkg_module = importlib.import_module(pkg_name)
        rel_parts = canonical_file.relative_to(pkg_root).with_suffix("").parts
        if is_package_init_parts(rel_parts):
            return pkg_module
        return importlib.import_module(".".join((pkg_name, *rel_parts)))

    module_name = f"ria_target_{canonical_file.stem}"
    origin = str(canonical_file)
    spec = make_verified_module_spec(
        module_name,
        source_text,
        origin=origin,
        is_package=False,
    )
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        _ = sys.modules.pop(module_name, None)
        raise
    return module


def read_verified_python_file(
    parent_fd: int,
    leaf: str,
    *,
    expected_uid: int | None,
    label: str,
) -> tuple[str, os.stat_result]:
    with open_regular_file_checked(
        leaf,
        max_bytes=source_copy_limits.max_bytes,
        label=label,
        context="task module",
        dir_fd=parent_fd,
    ) as (reader, st):
        euid = os.geteuid()
        owner_uid = (
            expected_uid
            if expected_uid is not None
            else (st.st_uid if euid == 0 else euid)
        )
        if not is_trusted_file_stat(
            st,
            expected_uid=owner_uid,
            fd=reader.fileno(),
        ):
            raise ValueError(f"untrusted task module file: {label}")
        source_text = read_bounded_text(
            reader,
            max_bytes=source_copy_limits.max_bytes,
            label=label,
            context="task module",
        )
        return source_text, st


def is_invalid_leaf_path(path: Path) -> bool:
    return ".." in path.parts or not path.name or path.name in dot_names


def ria_bin_path(box: container) -> str:
    return "/opt/venv/bin/ria" if box.venv is not None else "/opt/ria/bin/ria"


def render_test_sh(
    item: task,
    spec: harbor,
    *,
    task_spec: str,
) -> str:
    assert spec.agent.workdir is not None
    assert spec.verifier.workdir is not None
    return render_verifier_test_sh(
        ria_bin=ria_bin_path(spec.verifier.container),
        task_spec=task_spec,
        task_id=item.id,
        agent_workdir=spec.agent.workdir,
        verifier_workdir=spec.verifier.workdir,
    )


def copy_optional_solve_script(
    task_dir: Path,
    solve: Path | None,
    *,
    task_dir_fd: int | None = None,
) -> None:
    if solve is None:
        return
    if is_invalid_leaf_path(solve):
        raise ValueError(f"invalid solve script path: {solve}")
    try:
        solve_parent_fd, canonical_parent = open_dir_no_symlinks(
            solve.parent,
            context="solve script",
            allow_create=False,
        )
    except FileNotFoundError as err:
        raise FileNotFoundError(f"solve script not found: {solve}") from err
    try:
        canonical_solve = canonical_parent / solve.name
        try:
            content = read_regular_text(
                solve.name,
                max_bytes=source_copy_limits.max_bytes,
                label=str(canonical_solve),
                context="solve script",
                dir_fd=solve_parent_fd,
            )
        except FileNotFoundError as err:
            raise FileNotFoundError(f"solve script not found: {solve}") from err
    finally:
        os.close(solve_parent_fd)

    owned_task_fd = -1
    try:
        if task_dir_fd is None:
            owned_task_fd, _ = open_dir_no_symlinks(
                task_dir,
                context="solve script",
                allow_create=True,
            )
            base_fd = owned_task_fd
        else:
            base_fd = task_dir_fd
        sol_fd = open_or_create_dir_checked(
            "solution",
            label=str(task_dir / "solution"),
            context="solve script",
            dir_fd=base_fd,
        )
        try:
            write_regular_text_pinned(
                sol_fd,
                "solve.sh",
                content,
                mode=exec_mode,
                overwrite=False,
                label=str(task_dir / "solution" / "solve.sh"),
                context="solve script",
            )
        finally:
            os.close(sol_fd)
    finally:
        if owned_task_fd >= 0:
            os.close(owned_task_fd)


def has_positive_gpus(gpus: int | None) -> bool:
    return gpus is not None and gpus > 0


def ensure_dockerfile_text_pinned(
    text: str,
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    ensure_no_remote_add_sources(
        dockerfile_remote_add_sources_text(text),
        label=label,
    )
    ensure_refs_pinned(
        dockerfile_unpinned_refs_text(text),
        label=label,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )


def is_overlapping_copy_source(ctx_resolved: Path, canonical_src: Path) -> bool:
    return ctx_resolved == canonical_src or ctx_resolved.is_relative_to(canonical_src)


def stage_image_steps(
    img: image,
    context_dir: Path,
    *,
    context_fd: int | None = None,
) -> list[str]:
    lines: list[str] = []
    copy_index = 0
    owned_ctx_fd = -1
    files_fd = -1
    try:
        for step in img.steps:
            match step.kind:
                case "apt":
                    pkgs = " ".join(shlex.quote(pkg) for pkg in step.args)
                    lines.append(
                        f"RUN apt-get update && apt-get install -y --no-install-recommends -- {pkgs} && rm -rf /var/lib/apt/lists/*"
                    )
                case "env":
                    key, value = step.args
                    lines.append(f"ENV {key}={json.dumps(value)}")
                case "run":
                    lines.append(f"RUN {step.args[0]}")
                case "copy":
                    src_raw, dst = step.args
                    src_path = Path(src_raw)
                    if is_invalid_leaf_path(src_path):
                        raise ValueError(f"invalid image.copy source path: {src_path}")
                    try:
                        src_parent_fd, canonical_parent = open_dir_no_symlinks(
                            src_path.parent,
                            context="image.copy",
                            allow_create=False,
                        )
                    except FileNotFoundError as err:
                        raise FileNotFoundError(
                            f"image.copy source not found: {src_path}"
                        ) from err
                    try:
                        canonical_src = canonical_parent / src_path.name
                        try:
                            src_st = os.stat(
                                src_path.name,
                                dir_fd=src_parent_fd,
                                follow_symlinks=False,
                            )
                        except FileNotFoundError as err:
                            raise FileNotFoundError(
                                f"image.copy source not found: {src_path}"
                            ) from err
                        if stat.S_ISLNK(src_st.st_mode):
                            raise ValueError(
                                f"symlink refused in image.copy: {src_path}"
                            )
                        if any(
                            is_env_secret_filename(part)
                            for part in (*src_path.parts, *canonical_src.parts)
                        ):
                            raise ValueError(
                                f"secret dotenv file refused in image.copy: {src_path}"
                            )
                        if files_fd < 0:
                            if context_fd is None:
                                owned_ctx_fd, _ = open_dir_no_symlinks(
                                    context_dir,
                                    context="image.copy",
                                    allow_create=True,
                                )
                                ctx_fd = owned_ctx_fd
                            else:
                                ctx_fd = context_fd
                            files_fd = open_or_create_dir_checked(
                                "files",
                                label=str(context_dir / "files"),
                                context="image.copy",
                                dir_fd=ctx_fd,
                            )
                        rel_name = f"{copy_index}_{src_path.name}"
                        copy_index += 1
                        if stat.S_ISDIR(src_st.st_mode):
                            ctx_resolved = context_dir.resolve()
                            if is_overlapping_copy_source(ctx_resolved, canonical_src):
                                raise ValueError(
                                    f"image.copy source overlaps build output directory: {canonical_src}"
                                )
                            src_child_fd = open_dir_checked(
                                src_path.name,
                                label=str(canonical_src),
                                context="image.copy",
                                dir_fd=src_parent_fd,
                            )
                            try:
                                dst_child_fd = open_or_create_dir_checked(
                                    rel_name,
                                    label=str(context_dir / "files" / rel_name),
                                    context="image.copy",
                                    dir_fd=files_fd,
                                )
                                try:
                                    copy_dir_fd_to_fd_checked(
                                        src_child_fd,
                                        dst_child_fd,
                                        limits=source_copy_limits,
                                        context="image.copy",
                                        tree_filter=env_secret_tree_filter(),
                                        preserve_exec=True,
                                    )
                                finally:
                                    os.close(dst_child_fd)
                            finally:
                                os.close(src_child_fd)
                        else:
                            _ = copy_regular_file(
                                src_path.name,
                                rel_name,
                                remaining_bytes=source_copy_limits.max_bytes,
                                label=str(canonical_src),
                                context="image.copy",
                                preserve_exec=True,
                                dir_fd=src_parent_fd,
                                dst_dir_fd=files_fd,
                            )
                    finally:
                        os.close(src_parent_fd)
                    copy_args = json.dumps([f"files/{rel_name}", dst])
                    lines.append(f"COPY {copy_args}")
    finally:
        if files_fd >= 0:
            os.close(files_fd)
        if owned_ctx_fd >= 0:
            os.close(owned_ctx_fd)
    return lines


def read_raw_dockerfile_checked(path: Path) -> str:
    if is_invalid_leaf_path(path):
        raise ValueError(f"invalid Dockerfile path: {path}")
    parent_fd, canonical_parent = open_dir_no_symlinks(
        path.parent,
        context="Dockerfile",
        allow_create=False,
    )
    try:
        return read_regular_text(
            path.name,
            max_bytes=max_metadata_file_bytes,
            label=str(canonical_parent / path.name),
            context="Dockerfile",
            dir_fd=parent_fd,
        )
    finally:
        os.close(parent_fd)


def ensure_image_pinned(
    img: image,
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    base = img.base
    if base is not None:
        ensure_refs_pinned(
            img.unpinned_refs(),
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        return

    assert img.dockerfile is not None
    raw_text = read_raw_dockerfile_checked(img.dockerfile)
    ensure_dockerfile_text_pinned(
        raw_text,
        label=f"{label} {img.dockerfile}",
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )


def is_disallowed_raw_sidecar(
    img: image,
    *,
    dangerously_allow_raw_dockerfile: bool,
) -> bool:
    return img.dockerfile is not None and not dangerously_allow_raw_dockerfile


def is_buildable_sidecar_image(img: image) -> bool:
    return img.dockerfile is not None or bool(img.steps)


def build_sidecar_service_entry(
    name: str,
    sc: sidecar,
    *,
    stage_dir: Path,
    stage_fd: int | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
) -> dict[str, object]:
    label = f"sidecar {name!r} image"
    service: dict[str, object] = {}
    if is_buildable_sidecar_image(sc.image):
        if is_disallowed_raw_sidecar(
            sc.image,
            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
        ):
            raise ValueError(
                f"{label} uses raw Dockerfile {sc.image.dockerfile}; use image.from_base(...) or pass --dangerously-allow-raw-dockerfile"
            )
        ensure_image_pinned(
            sc.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        sidecar_ctx = stage_dir / "sidecar" / name
        owned_stage_fd = -1
        try:
            if stage_fd is None:
                owned_stage_fd, _ = open_dir_no_symlinks(
                    stage_dir,
                    context="sidecar context",
                    allow_create=True,
                )
                base_fd = owned_stage_fd
            else:
                base_fd = stage_fd
            sc_root_fd = open_or_create_dir_checked(
                "sidecar",
                label=str(stage_dir / "sidecar"),
                context="sidecar context",
                dir_fd=base_fd,
            )
            try:
                sc_ctx_fd = open_or_create_dir_checked(
                    name,
                    label=str(sidecar_ctx),
                    context="sidecar context",
                    dir_fd=sc_root_fd,
                )
                try:
                    sc_dockerfile = sc.image.dockerfile
                    if sc_dockerfile is not None:
                        raw_text = read_raw_dockerfile_checked(sc_dockerfile).rstrip()
                        rendered = raw_text + "\n"
                    else:
                        assert sc.image.base is not None
                        df_lines = [
                            f"FROM {sc.image.base}",
                            *stage_image_steps(
                                sc.image,
                                sidecar_ctx,
                                context_fd=sc_ctx_fd,
                            ),
                        ]
                        rendered = "\n".join(df_lines) + "\n"
                    ensure_dockerfile_text_pinned(
                        rendered,
                        label=label,
                        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    )
                    write_regular_text_pinned(
                        sc_ctx_fd,
                        "Dockerfile",
                        rendered,
                        mode=file_mode,
                        overwrite=False,
                        label=str(sidecar_ctx / "Dockerfile"),
                        context="Dockerfile",
                    )
                finally:
                    os.close(sc_ctx_fd)
            finally:
                os.close(sc_root_fd)
        finally:
            if owned_stage_fd >= 0:
                os.close(owned_stage_fd)
        service["build"] = {"context": f"sidecar/{name}", "dockerfile": "Dockerfile"}
    else:
        ensure_image_pinned(
            sc.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        assert sc.image.base is not None
        service["image"] = sc.image.base

    if sc.env:
        service["environment"] = dict(sc.env)
    if sc.command:
        service["command"] = [token.replace("$", "$$") for token in sc.command]
    resources: dict[str, object] = {}
    limits: dict[str, object] = {}
    sc_cpus = sc.cpus
    if sc_cpus is not None:
        limits["cpus"] = str(sc_cpus)
    sc_mem = sc.memory_mb
    if sc_mem is not None:
        limits["memory"] = f"{sc_mem}M"
    if limits:
        resources["limits"] = limits
    if has_positive_gpus(sc.gpus):
        resources["reservations"] = {
            "devices": [
                {
                    "driver": "nvidia",
                    "count": sc.gpus,
                    "capabilities": ["gpu"],
                }
            ]
        }
    if resources:
        service["deploy"] = {"resources": resources}
    return service


def is_missing_buildable_stage_dir(stage_dir: Path | None, img: image) -> bool:
    return stage_dir is None and is_buildable_sidecar_image(img)


def render_compose(
    sidecars: Mapping[str, sidecar],
    *,
    stage_dir: Path | None = None,
    stage_fd: int | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
) -> str:
    services: dict[str, object] = {}
    for name, sc in sidecars.items():
        if is_missing_buildable_stage_dir(stage_dir, sc.image):
            raise ValueError(
                f"buildable sidecar {name!r} requires stage_dir to write Dockerfile context"
            )
        services[name] = build_sidecar_service_entry(
            name,
            sc,
            stage_dir=stage_dir if stage_dir is not None else Path("."),
            stage_fd=stage_fd,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
        )
    return dump_yaml({"services": services})


def is_blank_optional_text(text: str | None) -> bool:
    return text is None or not text.strip()


@final
class checked_source_loader(importlib.abc.SourceLoader):
    def __init__(
        self,
        source_text: str,
        origin_path: str,
    ) -> None:
        self.source_bytes = source_text.encode("utf-8")
        self.origin_path = origin_path

    @override
    def get_filename(self, fullname: str) -> str:
        _ = fullname
        return self.origin_path

    @override
    def get_data(self, path: str | bytes) -> bytes:
        _ = path
        return self.source_bytes


@final
class checked_package_finder(importlib.abc.MetaPathFinder):
    def __init__(
        self,
        pkg_name: str,
        pkg_root: Path,
        expected_uid: int,
    ) -> None:
        self.pkg_name = pkg_name
        self.pkg_root = pkg_root
        self.expected_uid = expected_uid

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        _ = path
        _ = target
        if not is_package_fullname(fullname, self.pkg_name):
            return None
        rel_parts = fullname.split(".")[1:]
        root_fd, canonical_root = open_dir_no_symlinks(
            self.pkg_root,
            context="task package",
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=True,
            expected_uid=self.expected_uid,
        )
        cur_fd = root_fd
        cur_path = canonical_root
        try:
            for seg in rel_parts[:-1]:
                cur_path = cur_path / seg
                try:
                    next_fd = open_dir_checked(
                        seg,
                        label=str(cur_path),
                        context="task package",
                        dir_fd=cur_fd,
                    )
                except FileNotFoundError:
                    raise ModuleNotFoundError(
                        f"No module named {fullname!r}", name=fullname
                    ) from None
                os.close(cur_fd)
                cur_fd = next_fd
                if not is_trusted_dir_stat(
                    os.fstat(cur_fd),
                    expected_uid=self.expected_uid,
                    fd=cur_fd,
                ):
                    raise ValueError(f"untrusted task package directory: {cur_path}")
                _ = read_verified_python_file(
                    cur_fd,
                    "__init__.py",
                    expected_uid=self.expected_uid,
                    label=str(cur_path / "__init__.py"),
                )

            if not rel_parts:
                origin = str(cur_path / "__init__.py")
                source_text, _ = read_verified_python_file(
                    cur_fd,
                    "__init__.py",
                    expected_uid=self.expected_uid,
                    label=origin,
                )
                return make_verified_module_spec(
                    fullname,
                    source_text,
                    origin=origin,
                    is_package=True,
                )

            leaf = rel_parts[-1]
            try:
                dir_st = os.stat(
                    leaf,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                dir_st = None
            if dir_st is not None:
                if stat.S_ISLNK(dir_st.st_mode):
                    raise ValueError(
                        f"symlink refused in task package: {cur_path / leaf}"
                    )
                if stat.S_ISDIR(dir_st.st_mode):
                    sub_path = cur_path / leaf
                    sub_fd = open_dir_checked(
                        leaf,
                        label=str(sub_path),
                        context="task package",
                        dir_fd=cur_fd,
                    )
                    try:
                        if not is_trusted_dir_stat(
                            os.fstat(sub_fd),
                            expected_uid=self.expected_uid,
                            fd=sub_fd,
                        ):
                            raise ValueError(
                                f"untrusted task package directory: {sub_path}"
                            )
                        origin = str(sub_path / "__init__.py")
                        source_text, _ = read_verified_python_file(
                            sub_fd,
                            "__init__.py",
                            expected_uid=self.expected_uid,
                            label=origin,
                        )
                    finally:
                        os.close(sub_fd)
                    return make_verified_module_spec(
                        fullname,
                        source_text,
                        origin=origin,
                        is_package=True,
                    )

            py_name = f"{leaf}.py"
            try:
                _ = os.stat(
                    py_name,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                raise ModuleNotFoundError(
                    f"No module named {fullname!r}", name=fullname
                ) from None
            origin = str(cur_path / py_name)
            source_text, _ = read_verified_python_file(
                cur_fd,
                py_name,
                expected_uid=self.expected_uid,
                label=origin,
            )
            return make_verified_module_spec(
                fullname,
                source_text,
                origin=origin,
                is_package=False,
            )
        finally:
            os.close(cur_fd)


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


def is_skipped_extra_workdir(workdir: str | None) -> bool:
    return workdir is None or workdir == "/"


def render_extra_verifier_workdir_layer(workdir: str | None) -> list[str]:
    if is_skipped_extra_workdir(workdir):
        return []
    assert workdir is not None
    quoted = shlex.quote(workdir)
    return [
        f"RUN if [ ! -d {quoted} ]; then mkdir -p {quoted} && chmod 0700 {quoted}; fi"
    ]


def render_group_nonzero_check(group_name: str) -> str:
    if group_name.isdigit():
        return f"test {int(group_name)} -ne 0"
    quoted_group = shlex.quote(group_name)
    return f'test "$(getent group {quoted_group} | cut -d: -f3)" -ne 0'


def is_root_user_token(user_name: str) -> bool:
    return user_name == "root" or (user_name.isdigit() and int(user_name) == 0)


def is_root_user_value(user: str | int) -> bool:
    return user == "root" or user == 0


def render_non_root_user_layer(user: str | int) -> list[str]:
    if is_root_user_value(user):
        return []
    if isinstance(user, int):
        quoted_uid = shlex.quote(str(user))
        checks = [
            f'ria_user="$(getent passwd {quoted_uid} | cut -d: -f1)"',
            'test -n "$ria_user"',
            'test "$(id -u "$ria_user")" -ge 1000',
            'test "$(id -u "$ria_user")" -ne 65534',
            'test "$(id -g "$ria_user")" -ne 0',
            'case " $(id -G "$ria_user") " in *" 0 "*) exit 1 ;; esac',
        ]
        return ["RUN " + " && ".join(checks)]
    user_name, sep, group_name = user.partition(":")
    if is_root_user_token(user_name):
        return []
    if user_name.isdigit():
        quoted_uid = shlex.quote(str(int(user_name)))
        checks = [
            f'ria_user="$(getent passwd {quoted_uid} | cut -d: -f1)"',
            'test -n "$ria_user"',
            'test "$(id -u "$ria_user")" -ge 1000',
            'test "$(id -u "$ria_user")" -ne 65534',
            'test "$(id -g "$ria_user")" -ne 0',
            'case " $(id -G "$ria_user") " in *" 0 "*) exit 1 ;; esac',
        ]
        if sep and group_name:
            checks.append(render_group_nonzero_check(group_name))
        return ["RUN " + " && ".join(checks)]
    quoted = shlex.quote(user_name)
    create_user = " ".join(
        [
            'ria_sh="/bin/sh";',
            'if [ -x /bin/bash ]; then ria_sh="/bin/bash"; fi;',
            "if command -v useradd >/dev/null 2>&1; then",
            f'(getent group {quoted} >/dev/null 2>&1 && useradd -m -N -s "$ria_sh" {quoted} || useradd -m -s "$ria_sh" {quoted});',
            "elif command -v adduser >/dev/null 2>&1; then",
            f'(getent group {quoted} >/dev/null 2>&1 && adduser -D -G {quoted} -s "$ria_sh" {quoted} || adduser -D -s "$ria_sh" {quoted});',
            "else echo 'no useradd or adduser available' >&2; exit 1; fi",
        ]
    )
    checks = [
        f"(id -u {quoted} >/dev/null 2>&1 || ({create_user}))",
        f'test "$(id -u {quoted})" -ge 1000',
        f'test "$(id -u {quoted})" -ne 65534',
        f'test "$(id -g {quoted})" -ne 0',
        f'case " $(id -G {quoted}) " in *" 0 "*) exit 1 ;; esac',
    ]
    if sep and group_name:
        checks.append(render_group_nonzero_check(group_name))
    return ["RUN " + " && ".join(checks)]


def render_alpine_bash_layer() -> str:
    return "RUN if [ ! -x /bin/bash ] && command -v apk >/dev/null 2>&1; then apk add --no-cache bash; fi"


def copy_venv_files(
    venv_dir: Path,
    dst_dir: Path,
    *,
    dst_fd: int | None = None,
) -> None:
    venv_fd, canonical_venv = open_dir_no_symlinks(
        venv_dir,
        context="venv",
        allow_create=False,
    )
    owned_dst_fd = -1
    try:
        for req_name in ("pyproject.toml", "uv.lock"):
            try:
                _ = os.stat(
                    req_name,
                    dir_fd=venv_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError as err:
                raise FileNotFoundError(
                    f"venv {req_name} not found: {canonical_venv / req_name}"
                ) from err
        if dst_fd is None:
            owned_dst_fd, _ = open_dir_no_symlinks(
                dst_dir,
                context="venv",
                allow_create=True,
            )
            target_fd = owned_dst_fd
        else:
            target_fd = dst_fd
        for req_name in ("pyproject.toml", "uv.lock"):
            _ = copy_regular_file(
                req_name,
                req_name,
                remaining_bytes=source_copy_limits.max_bytes,
                label=str(canonical_venv / req_name),
                context=f"venv {req_name}",
                dir_fd=venv_fd,
                dst_dir_fd=target_fd,
            )
    finally:
        if owned_dst_fd >= 0:
            os.close(owned_dst_fd)
        os.close(venv_fd)


def render_venv_layers(
    box: container,
    context_dir: Path,
    *,
    context_fd: int | None = None,
) -> list[str]:
    lines = ["COPY ria/runtime/ /ria/runtime/"]
    venv_path = box.venv
    if venv_path is not None:
        if context_fd is not None:
            venv_dst_fd = open_or_create_dir_checked(
                "venv",
                label=str(context_dir / "venv"),
                context="venv",
                dir_fd=context_fd,
            )
            try:
                copy_venv_files(
                    venv_path,
                    context_dir / "venv",
                    dst_fd=venv_dst_fd,
                )
            finally:
                os.close(venv_dst_fd)
        else:
            copy_venv_files(venv_path, context_dir / "venv")
        lines.append("COPY venv/pyproject.toml venv/uv.lock /opt/venv-src/")
        lines.append(
            f"RUN {render_venv_sync_run('/opt/venv', project_dir='/opt/venv-src')} && rm -rf /ria/runtime /opt/venv-src"
        )
        lines.append('ENV PATH="/opt/venv/bin:${PATH}"')
    else:
        lines.append(f"RUN {render_venv_sync_run('/opt/ria')} && rm -rf /ria/runtime")
        lines.append('ENV PATH="/opt/ria/bin:${PATH}"')
    return lines


packaged_pyproject_name = "runtime_pyproject.toml"
packaged_uv_lock_name = "runtime_uv.lock"


def copy_task_source(
    source: task_source,
    *,
    ria_src_dir: Path,
    ria_src_fd: int | None = None,
    excluded_solve_rel: PurePosixPath | None = None,
) -> None:
    owned_dst_fd = -1
    try:
        if ria_src_fd is None:
            owned_dst_fd, _ = open_dir_no_symlinks(
                ria_src_dir,
                context="task source",
                allow_create=True,
            )
            dst_fd = owned_dst_fd
        else:
            dst_fd = ria_src_fd
        if source.is_package:
            src_fd, _ = open_dir_no_symlinks(
                source.path,
                context="task source",
                allow_create=False,
            )
            try:
                pkg_dst_fd = open_or_create_dir_checked(
                    source.path.name,
                    label=str(ria_src_dir / source.path.name),
                    context="task source",
                    dir_fd=dst_fd,
                )
                try:
                    copy_dir_fd_to_fd_checked(
                        src_fd,
                        pkg_dst_fd,
                        limits=source_copy_limits,
                        context="task source",
                        tree_filter=task_source_tree_filter(
                            excluded_solve_rel=excluded_solve_rel
                        ),
                        preserve_exec=True,
                    )
                finally:
                    os.close(pkg_dst_fd)
            finally:
                os.close(src_fd)
        else:
            src_parent_fd, _ = open_dir_no_symlinks(
                source.path.parent,
                context="task source",
                allow_create=False,
            )
            try:
                _ = copy_regular_file(
                    source.path.name,
                    source.path.name,
                    remaining_bytes=source_copy_limits.max_bytes,
                    label=source.path.name,
                    context="task source",
                    preserve_exec=True,
                    dir_fd=src_parent_fd,
                    dst_dir_fd=dst_fd,
                )
            finally:
                os.close(src_parent_fd)
    finally:
        if owned_dst_fd >= 0:
            os.close(owned_dst_fd)


def render_runtime_installer(ria_ver: str) -> str:
    return f"""import shutil
import sys
import sysconfig
from pathlib import Path

root = Path(__file__).resolve().parent
purelib = Path(sysconfig.get_path("purelib"))
scripts = Path(sysconfig.get_path("scripts"))

pkg_dst = purelib / "ria"
if pkg_dst.exists():
    shutil.rmtree(pkg_dst)
shutil.copytree(root / "ria", pkg_dst)

for old_info in purelib.glob("ria-*.dist-info"):
    if old_info.is_dir() and not old_info.is_symlink():
        shutil.rmtree(old_info)
    else:
        old_info.unlink()
dist_info = purelib / "ria-{ria_ver}.dist-info"
dist_info.mkdir(parents=True)
(dist_info / "METADATA").write_text(
    "Metadata-Version: 2.1\\nName: ria\\nVersion: {ria_ver}\\n",
    encoding="utf-8",
)
(dist_info / "INSTALLER").write_text("ria\\n", encoding="utf-8")

scripts.mkdir(parents=True, exist_ok=True)
entry = scripts / "ria"
entry.write_text(
    f"#!{{sys.executable}} -I\\nfrom ria.ria import ria\\nif __name__ == '__main__':\\n    ria()\\n",
    encoding="utf-8",
)
entry.chmod(0o755)
"""


def has_ria_project_lockfiles(dir_fd: int, root_dir: Path) -> bool:
    for meta_name in ("pyproject.toml", "uv.lock"):
        try:
            st = os.stat(
                meta_name,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(st.st_mode):
            return False
    try:
        raw_toml = read_regular_text(
            "pyproject.toml",
            max_bytes=max_metadata_file_bytes,
            label=str(root_dir / "pyproject.toml"),
            context="ria runtime",
            dir_fd=dir_fd,
            allow_hardlinks=True,
        )
        parsed = tomllib.loads(raw_toml)
    except OSError, ValueError:
        return False
    project_obj = parsed.get("project")
    return (
        isinstance(project_obj, Mapping)
        and cast(Mapping[object, object], project_obj).get("name") == "ria"
    )


def resolve_ria_runtime_lockfiles(
    repo_fd: int,
    repo_root: Path,
    pkg_src_fd: int,
    pkg_src: Path,
) -> tuple[int, Path, str, str]:
    if has_ria_project_lockfiles(repo_fd, repo_root):
        return repo_fd, repo_root, "pyproject.toml", "uv.lock"
    for packaged_name in (packaged_pyproject_name, packaged_uv_lock_name):
        try:
            st = os.stat(
                packaged_name,
                dir_fd=pkg_src_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError as err:
            raise FileNotFoundError(
                f"ria pyproject.toml and uv.lock not found under {repo_root} or {pkg_src}"
            ) from err
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(
                f"special file refused in ria runtime: {pkg_src / packaged_name}"
            )
    return pkg_src_fd, pkg_src, packaged_pyproject_name, packaged_uv_lock_name


def is_runtime_package_file(name: str) -> bool:
    return name.endswith(".py") or name == "py.typed"


@dataclass(frozen=True, slots=True)
class task_source_tree_filter:
    excluded_solve_rel: PurePosixPath | None = None

    def should_skip_dir(self, rel: PurePosixPath) -> bool:
        return is_ignored_task_source_dir(rel)

    def should_skip_file(
        self,
        name: str,
        rel: PurePosixPath,
    ) -> bool:
        if is_ignored_task_source_file(name):
            return True
        return self.excluded_solve_rel is not None and rel == self.excluded_solve_rel


@dataclass(frozen=True, slots=True)
class env_secret_tree_filter:
    def should_skip_dir(self, rel: PurePosixPath) -> bool:
        return is_env_secret_dir(rel)

    def should_skip_file(
        self,
        name: str,
        rel: PurePosixPath,
    ) -> bool:
        _ = rel
        return is_env_secret_filename(name)


def copy_ria_runtime(
    dst: Path,
    *,
    dst_fd: int | None = None,
    pkg_src_override: Path | None = None,
) -> None:
    """Bundle a self-contained, lockfile-pinned copy of `ria` for container installation."""
    pkg_src = (
        pkg_src_override.resolve()
        if pkg_src_override is not None
        else Path(__file__).resolve().parent
    )
    repo_root = pkg_src.parent
    repo_fd = open_dir_checked(
        repo_root,
        label=str(repo_root),
        context="ria runtime",
    )
    pkg_src_fd = open_dir_checked(
        pkg_src,
        label=str(pkg_src),
        context="ria runtime",
    )
    owned_dst_fd = -1
    try:
        if dst_fd is None:
            owned_dst_fd, _ = open_dir_no_symlinks(
                dst,
                context="ria runtime",
                allow_create=True,
            )
            target_fd = owned_dst_fd
        else:
            target_fd = dst_fd
        pkg_dst_fd = open_or_create_dir_checked(
            "ria",
            label=str(dst / "ria"),
            context="ria runtime",
            dir_fd=target_fd,
        )
        try:
            with os.scandir(pkg_src_fd) as scanner:
                names = sorted(entry.name for entry in scanner)
            for name in names:
                if not is_runtime_package_file(name):
                    continue
                item_st = os.stat(
                    name,
                    dir_fd=pkg_src_fd,
                    follow_symlinks=False,
                )
                if not stat.S_ISREG(item_st.st_mode):
                    continue
                _ = copy_regular_file(
                    name,
                    name,
                    remaining_bytes=source_copy_limits.max_bytes,
                    label=f"ria/{name}",
                    context="ria runtime",
                    dir_fd=pkg_src_fd,
                    dst_dir_fd=pkg_dst_fd,
                    allow_hardlinks=True,
                )
        finally:
            os.close(pkg_dst_fd)

        meta_fd, meta_dir, pyproject_src, lock_src = resolve_ria_runtime_lockfiles(
            repo_fd,
            repo_root,
            pkg_src_fd,
            pkg_src,
        )
        for src_name, dst_name in (
            (pyproject_src, "pyproject.toml"),
            (lock_src, "uv.lock"),
        ):
            _ = copy_regular_file(
                src_name,
                dst_name,
                remaining_bytes=source_copy_limits.max_bytes,
                label=str(meta_dir / src_name),
                context="ria runtime",
                dir_fd=meta_fd,
                dst_dir_fd=target_fd,
                allow_hardlinks=True,
            )
        ria_ver = importlib.metadata.version("ria")
        write_regular_text_pinned(
            target_fd,
            "install.py",
            render_runtime_installer(ria_ver),
            mode=file_mode,
            overwrite=False,
            label=str(dst / "install.py"),
            context="ria runtime",
        )
    finally:
        if owned_dst_fd >= 0:
            os.close(owned_dst_fd)
        os.close(pkg_src_fd)
        os.close(repo_fd)


def stage_ria_bundle(
    context_dir: Path,
    *,
    context_fd: int,
    task_id: str,
    config_json: str,
    source: task_source,
    excluded_solve_rel: PurePosixPath | None = None,
) -> None:
    ria_dir = context_dir / "ria"
    ria_fd = open_or_create_dir_checked(
        "ria",
        label=str(ria_dir),
        context="ria bundle",
        dir_fd=context_fd,
    )
    try:
        runtime_fd = open_or_create_dir_checked(
            "runtime",
            label=str(ria_dir / "runtime"),
            context="ria bundle",
            dir_fd=ria_fd,
        )
        try:
            copy_ria_runtime(ria_dir / "runtime", dst_fd=runtime_fd)
        finally:
            os.close(runtime_fd)
        src_fd = open_or_create_dir_checked(
            "src",
            label=str(ria_dir / "src"),
            context="ria bundle",
            dir_fd=ria_fd,
        )
        try:
            copy_task_source(
                source,
                ria_src_dir=ria_dir / "src",
                ria_src_fd=src_fd,
                excluded_solve_rel=excluded_solve_rel,
            )
        finally:
            os.close(src_fd)
        write_regular_text_pinned(
            ria_fd,
            f"{task_id}.json",
            config_json,
            mode=private_file_mode,
            overwrite=False,
            label=str(ria_dir / f"{task_id}.json"),
            context="ria bundle",
        )
    finally:
        os.close(ria_fd)


def has_unclosed_raw_dockerfile(parsed_raw: object) -> bool:
    parsed = cast(parsed_dockerfile, parsed_raw)
    return parsed.trailing_continuation or any(
        entry.heredoc_unclosed for entry in parsed.entries
    )


def prepare_context_and_dockerfile(
    box: container,
    *,
    context_dir: Path,
    context_fd: int | None = None,
    task_id: str,
    config_json: str,
    source: task_source,
    user: str | int,
    workdir: str,
    extra_verifier_workdir: str | None = None,
    include_tests: bool,
    label: str = "base image",
    excluded_solve_rel: PurePosixPath | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
) -> None:
    owned_ctx_fd = -1
    try:
        if context_fd is None:
            owned_ctx_fd, _ = open_dir_no_symlinks(
                context_dir,
                context="stage context",
                allow_create=True,
            )
            ctx_fd = owned_ctx_fd
        else:
            ctx_fd = context_fd
        raw_dockerfile = box.image.dockerfile
        if raw_dockerfile is not None:
            if not dangerously_allow_raw_dockerfile:
                raise ValueError(
                    f"{label} uses raw Dockerfile {raw_dockerfile}; use image.from_base(...) or pass --dangerously-allow-raw-dockerfile"
                )
            ensure_image_pinned(
                box.image,
                label=label,
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )
            raw_text = read_raw_dockerfile_checked(raw_dockerfile).rstrip()
            parsed_raw = parse_dockerfile(raw_text)
            if has_unclosed_raw_dockerfile(parsed_raw):
                raise ValueError(
                    f"{label} raw Dockerfile {raw_dockerfile} cannot end with an active line continuation or unclosed heredoc"
                )
            stage_ria_bundle(
                context_dir,
                context_fd=ctx_fd,
                task_id=task_id,
                config_json=config_json,
                source=source,
                excluded_solve_rel=excluded_solve_rel,
            )
            tail = [
                "USER root",
                f"COPY --from={uv_image} /uv /usr/local/bin/uv",
                *render_venv_layers(
                    box,
                    context_dir,
                    context_fd=ctx_fd,
                ),
                render_alpine_bash_layer(),
                *render_non_root_user_layer(user),
                f"RUN mkdir -p {shlex.quote(workdir)}",
                *render_extra_verifier_workdir_layer(extra_verifier_workdir),
                f"WORKDIR {workdir}",
            ]
            if include_tests:
                tail.extend(
                    ["COPY test.sh /tests/test.sh", "RUN chmod 0700 /tests/test.sh"]
                )
            tail.extend(
                [
                    "COPY ria/src/ /ria/src/",
                    "RUN chmod -R 0700 /ria",
                    f"COPY ria/{task_id}.json /ria/{task_id}.json",
                    f"RUN chmod 0600 /ria/{task_id}.json",
                ]
            )
            rendered = raw_text + "\n" + "\n".join(tail) + "\n"
            ensure_dockerfile_text_pinned(
                rendered,
                label=label,
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )
            write_regular_text_pinned(
                ctx_fd,
                "Dockerfile",
                rendered,
                mode=file_mode,
                overwrite=False,
                label=str(context_dir / "Dockerfile"),
                context="Dockerfile",
            )
            return

        ensure_image_pinned(
            box.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        assert box.image.base is not None
        stage_ria_bundle(
            context_dir,
            context_fd=ctx_fd,
            task_id=task_id,
            config_json=config_json,
            source=source,
            excluded_solve_rel=excluded_solve_rel,
        )

        lines = [
            *render_agent_fetch_stage(box.image.base, box.image.agents),
            f"FROM {box.image.base}",
            f"COPY --from={uv_image} /uv /usr/local/bin/uv",
            *render_agent_runtime_layers(box.image.agents),
            *stage_image_steps(
                box.image,
                context_dir,
                context_fd=ctx_fd,
            ),
            *render_venv_layers(
                box,
                context_dir,
                context_fd=ctx_fd,
            ),
            render_alpine_bash_layer(),
            *render_non_root_user_layer(user),
            *render_agent_post_user_layers(box.image.agents, user),
            f"RUN mkdir -p {shlex.quote(workdir)}",
            *render_extra_verifier_workdir_layer(extra_verifier_workdir),
            f"WORKDIR {workdir}",
        ]
        if include_tests:
            lines.extend(
                ["COPY test.sh /tests/test.sh", "RUN chmod 0700 /tests/test.sh"]
            )
        lines.extend(
            [
                "COPY ria/src/ /ria/src/",
                "RUN chmod -R 0700 /ria",
                f"COPY ria/{task_id}.json /ria/{task_id}.json",
                f"RUN chmod 0600 /ria/{task_id}.json",
            ]
        )
        rendered = "\n".join(lines) + "\n"
        ensure_dockerfile_text_pinned(
            rendered,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        write_regular_text_pinned(
            ctx_fd,
            "Dockerfile",
            rendered,
            mode=file_mode,
            overwrite=False,
            label=str(context_dir / "Dockerfile"),
            context="Dockerfile",
        )
    finally:
        if owned_ctx_fd >= 0:
            os.close(owned_ctx_fd)


def are_nested_mappings(existing: object, value: object) -> bool:
    return isinstance(existing, dict) and isinstance(value, Mapping)


uv_python_install_dir = "/opt/uv-python"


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


def should_skip_excluded_solve(
    solve_path: Path | None,
    source: task_source,
) -> bool:
    return solve_path is None or not source.is_package


def resolve_excluded_solve_rel_path(
    solve_path: Path | None, source: task_source
) -> PurePosixPath | None:
    if should_skip_excluded_solve(solve_path, source):
        return None
    assert solve_path is not None
    if is_invalid_leaf_path(solve_path):
        return None
    try:
        parent_fd, canonical_parent = open_dir_no_symlinks(
            solve_path.parent,
            context="solve script",
            allow_create=False,
        )
    except FileNotFoundError:
        return None
    os.close(parent_fd)
    canonical_solve = canonical_parent / solve_path.name
    if not canonical_solve.is_relative_to(source.path):
        return None
    return PurePosixPath(canonical_solve.relative_to(source.path).as_posix())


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


def resolve_task_source(task_cls: type[task]) -> task_source:
    """Locate a task class's source file/package and its container `--task` spec."""
    source_file = inspect.getsourcefile(task_cls)
    if source_file is None:
        raise ValueError(f"cannot locate source file for {task_cls.__name__}")
    raw = Path(source_file)
    parent_fd, canonical_parent = open_dir_no_symlinks(
        raw.parent,
        context="task source",
        allow_create=False,
        require_trusted_ancestors=False,
        require_trusted_target=False,
    )
    try:
        canonical_file = canonical_parent / raw.name
        _, file_st = read_verified_python_file(
            parent_fd,
            raw.name,
            expected_uid=None,
            label=str(canonical_file),
        )
        euid = os.geteuid()
        expected_uid = file_st.st_uid if euid == 0 else euid
        if not is_trusted_dir_stat(
            os.fstat(parent_fd),
            expected_uid=expected_uid,
            fd=parent_fd,
        ):
            raise ValueError(f"untrusted task source directory: {canonical_parent}")
    finally:
        os.close(parent_fd)

    check_fd, _ = open_dir_no_symlinks(
        canonical_parent,
        context="task source",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
        expected_uid=expected_uid,
    )
    os.close(check_fd)

    pkg_root = verified_package_root_for(canonical_parent, expected_uid=expected_uid)
    if pkg_root is not None:
        rel_file = canonical_file.relative_to(pkg_root.parent).as_posix()
        return task_source(
            pkg_root,
            True,
            f"/ria/src/{rel_file}:{task_cls.__name__}",
        )
    return task_source(
        canonical_file,
        False,
        f"/ria/src/{canonical_file.name}:{task_cls.__name__}",
    )


def is_single_path_part(parts: Sequence[str]) -> bool:
    return len(parts) == 1


def has_model_field(model_type: type[BaseModel], field_name: str) -> bool:
    return field_name in model_type.model_fields


def replace_model_path[m: BaseModel](
    model: m,
    parts: Sequence[str],
    value: object,
) -> m:
    field_name = parts[0]
    model_type = type(model)
    if not has_model_field(model_type, field_name):
        raise ValueError(
            f"unknown override field {field_name!r} on {model_type.__name__}"
        )
    data: dict[str, object] = {
        name: cast(object, getattr(model, name)) for name in model_type.model_fields
    }
    if is_single_path_part(parts):
        data[field_name] = value
    else:
        current = data[field_name]
        if not isinstance(current, BaseModel):
            raise ValueError(
                f"cannot descend through non-model field {field_name!r} on {model_type.__name__}"
            )
        data[field_name] = replace_model_path(
            current,
            parts[1:],
            value,
        )
    return model_type.model_validate(data)


def has_empty_path_parts(parts: Sequence[str]) -> bool:
    return not parts or any(not part for part in parts)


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
        )
        for item in gen.tasks
    ]
    if lint and written:
        run_harbor_lint(written)
    return build_result(gen=gen, written=written)


def resolve_task_class(target: str) -> type[task]:
    """Load a `task` subclass from `path.py` or `path.py:ClassName`."""
    raw_path, sep, suffix = target.rpartition(":")
    if not sep:
        raw_path, class_name = target, None
    else:
        class_name = suffix

    raw = Path(raw_path)
    if is_invalid_leaf_path(raw):
        raise ValueError(f"invalid task module path: {raw_path!r}")
    parent_fd, canonical_parent = open_dir_no_symlinks(
        raw.parent,
        context="task module",
        allow_create=False,
        require_trusted_ancestors=False,
        require_trusted_target=False,
    )
    try:
        canonical_file = canonical_parent / raw.name
        source_text, file_st = read_verified_python_file(
            parent_fd,
            raw.name,
            expected_uid=None,
            label=str(canonical_file),
        )
        euid = os.geteuid()
        expected_uid = file_st.st_uid if euid == 0 else euid
        if not is_trusted_dir_stat(
            os.fstat(parent_fd),
            expected_uid=expected_uid,
            fd=parent_fd,
        ):
            raise ValueError(f"untrusted task module directory: {canonical_parent}")
    finally:
        os.close(parent_fd)

    check_fd, _ = open_dir_no_symlinks(
        canonical_parent,
        context="task module",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
        expected_uid=expected_uid,
    )
    os.close(check_fd)

    module = import_verified_task_module(
        canonical_file,
        source_text=source_text,
        expected_uid=expected_uid,
    )
    return select_task_subclass(
        module,
        file_path=canonical_file,
        raw_path=raw_path,
        target=target,
        class_name=class_name,
    )


def render_verifier_test_sh(
    *,
    ria_bin: str,
    task_spec: str,
    task_id: str,
    agent_workdir: str,
    verifier_workdir: str,
) -> str:
    safe_id = validate_task_id(task_id)
    quoted = shlex.quote(task_spec)
    config_arg = shlex.quote(f"/ria/{safe_id}.json")
    quoted_agent_wd = shlex.quote(agent_workdir)
    quoted_verifier_wd = shlex.quote(
        verifier_workdir if verifier_workdir != "/" else agent_workdir
    )
    quoted_sidecar_root = shlex.quote(sidecar_artifact_root.as_posix())
    scrub_tokens = " ".join(
        [
            *(f'"${{!{prefix}@}}"' for prefix in dangerous_env_prefixes),
            *sorted(dangerous_env_names),
        ]
    )
    return f"""#!/bin/bash -p
set -euo pipefail
builtin cd /
while IFS= read -r ria_fn; do
  builtin unset -f "$ria_fn" 2>/dev/null || true
done < <(compgen -A function)
for var in {scrub_tokens}; do
  builtin unset "$var" 2>/dev/null || true
done
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1
ria_blocked_agent={quoted_agent_wd}
ria_blocked_verifier={quoted_verifier_wd}
ria_blocked_sidecar={quoted_sidecar_root}
ria_blocked_agent_real="$(cd -P -- "$ria_blocked_agent" 2>/dev/null && pwd -P || printf '%s' "$ria_blocked_agent")"
ria_blocked_verifier_real="$(cd -P -- "$ria_blocked_verifier" 2>/dev/null && pwd -P || printf '%s' "$ria_blocked_verifier")"
ria_blocked_sidecar_real="$(cd -P -- "$ria_blocked_sidecar" 2>/dev/null && pwd -P || printf '%s' "$ria_blocked_sidecar")"
ria_stat=""
if [[ -x /usr/bin/stat ]]; then
  ria_stat=/usr/bin/stat
elif [[ -x /bin/stat ]]; then
  ria_stat=/bin/stat
fi
ria_stat_fmt="-c"
ria_stat_spec="%u %a"
if [[ -n "$ria_stat" ]] && ! "$ria_stat" -c "%u %a" / >/dev/null 2>&1; then
  ria_stat_fmt="-f"
  ria_stat_spec="%u %Lp"
fi
ria_clean_path=""
while IFS= read -r -d ':' ria_dir; do
  [[ "$ria_dir" == /* ]] || continue
  [[ "$ria_dir" == "$ria_blocked_agent" || "$ria_dir" == "$ria_blocked_agent/"* ]] && continue
  [[ "$ria_dir" == "$ria_blocked_verifier" || "$ria_dir" == "$ria_blocked_verifier/"* ]] && continue
  [[ "$ria_dir" == "$ria_blocked_sidecar" || "$ria_dir" == "$ria_blocked_sidecar/"* ]] && continue
  ria_resolved="$(cd -P -- "$ria_dir" 2>/dev/null && pwd -P)" || continue
  [[ "$ria_resolved" == "$ria_blocked_agent" || "$ria_resolved" == "$ria_blocked_agent/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_agent_real" || "$ria_resolved" == "$ria_blocked_agent_real/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_verifier" || "$ria_resolved" == "$ria_blocked_verifier/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_verifier_real" || "$ria_resolved" == "$ria_blocked_verifier_real/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_sidecar" || "$ria_resolved" == "$ria_blocked_sidecar/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_sidecar_real" || "$ria_resolved" == "$ria_blocked_sidecar_real/"* ]] && continue
  if [[ -n "$ria_stat" ]]; then
    ria_meta="$("$ria_stat" "$ria_stat_fmt" "$ria_stat_spec" "$ria_resolved" 2>/dev/null)" || continue
    ria_uid="${{ria_meta%% *}}"
    ria_perm="${{ria_meta##* }}"
    (( (8#${{ria_perm}} & 18) == 0 )) || continue
    if [[ "$ria_uid" != "0" && "$ria_uid" != "$EUID" ]]; then
      continue
    fi
  else
    case "$ria_resolved" in
      /opt/venv/bin|/opt/ria/bin|/usr/local/sbin|/usr/local/bin|/usr/sbin|/usr/bin|/sbin|/bin) ;;
      *) continue ;;
    esac
  fi
  ria_clean_path="${{ria_clean_path:+${{ria_clean_path}}:}}${{ria_resolved}}"
done <<< "${{PATH:-}}:"
export PATH="${{ria_clean_path:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}}"
{ria_bin} setup --phase verifier --task {quoted} --config {config_arg}
{ria_bin} grade --task {quoted} --config {config_arg}
"""


def render_venv_sync_run(
    venv_dir: str,
    *,
    project_dir: str | None = None,
    runtime_dir: str = "/ria/runtime",
) -> str:
    quoted_venv = shlex.quote(venv_dir)
    quoted_rt = shlex.quote(runtime_dir)
    quoted_py = shlex.quote(uv_python_install_dir)
    py_env = f"UV_PYTHON_INSTALL_DIR={quoted_py}"
    install_script = shlex.quote(PurePosixPath(runtime_dir, "install.py").as_posix())
    if project_dir is not None:
        quoted_proj = shlex.quote(project_dir)
        setup_step = f"{py_env} UV_PROJECT_ENVIRONMENT={quoted_venv} uv sync --project {quoted_proj} {uv_sync_flags}"
    else:
        setup_step = f"{py_env} uv venv {quoted_venv}"
    return " && ".join(
        [
            f"mkdir -p {quoted_py}",
            f"chmod 0755 {quoted_py}",
            setup_step,
            f"{py_env} UV_PROJECT_ENVIRONMENT={quoted_venv} uv sync --project {quoted_rt} --inexact {uv_sync_flags}",
            f"chmod -R a+rX,go-w {quoted_py}",
            f"{venv_dir}/bin/python {install_script}",
        ]
    )


def render_agent_setup_command(
    *,
    ria_bin: str,
    task_spec: str,
    task_id: str,
) -> str:
    safe_id = validate_task_id(task_id)
    config_arg = shlex.quote(f"/ria/{safe_id}.json")
    return f"{ria_bin} setup --phase agent --task {shlex.quote(task_spec)} --config {config_arg}"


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


def apply_harbor_overrides(spec: harbor, overrides: Mapping[str, object]) -> harbor:
    updated = spec
    for path, value in overrides.items():
        parts = path.split(".")
        if has_empty_path_parts(parts):
            raise ValueError(f"invalid override path: {path!r}")
        updated = replace_model_path(
            updated,
            parts,
            value,
        )
    return updated


def is_package_fullname(fullname: str, pkg_name: str) -> bool:
    return fullname == pkg_name or fullname.startswith(f"{pkg_name}.")


def is_ignored_task_source_file(name: str) -> bool:
    return (
        name in task_source_ignored_files
        or name.endswith(".pyc")
        or is_env_secret_filename(name)
    )


def is_ignored_task_source_dir(rel: PurePosixPath) -> bool:
    return any(
        part in task_source_ignored_dirs or is_env_secret_filename(part)
        for part in rel.parts
    )


def is_env_secret_dir(rel: PurePosixPath) -> bool:
    return any(is_env_secret_filename(part) for part in rel.parts)
