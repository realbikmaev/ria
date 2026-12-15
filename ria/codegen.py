import importlib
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
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import cast

from pydantic import BaseModel

from ria.agent import (
    format_baked_agent_spec,
    render_agent_fetch_stage,
    render_agent_post_user_layers,
    render_agent_runtime_layers,
)
from ria.container import (
    container,
    dockerfile_unpinned_refs,
    dockerfile_unpinned_refs_text,
    image,
    sidecar,
)
from ria.fs import (
    copy_regular_file,
    copy_tree_checked,
    has_unsafe_write_mode,
    is_env_secret_filename,
    private_exec_mode,
    read_regular_text,
    tree_limits,
    validate_task_id,
    write_executable,
)
from ria.generator import generator
from ria.harbor import harbor, submission, validate_extra_toml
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
        if "." in key or (key not in task_fields and key in harbor_fields):
            harbor_overrides[key] = value
        else:
            knobs[key] = value
    return knobs, harbor_overrides


def replace_model_path[m: BaseModel](
    model: m, parts: Sequence[str], value: object
) -> m:
    field_name = parts[0]
    model_type = type(model)
    if field_name not in model_type.model_fields:
        raise ValueError(
            f"unknown override field {field_name!r} on {model_type.__name__}"
        )
    data: dict[str, object] = {
        name: cast(object, getattr(model, name)) for name in model_type.model_fields
    }
    if len(parts) == 1:
        data[field_name] = value
    else:
        current = data[field_name]
        if not isinstance(current, BaseModel):
            raise ValueError(
                f"cannot descend through non-model field {field_name!r} on {model_type.__name__}"
            )
        data[field_name] = replace_model_path(current, parts[1:], value)
    return model_type.model_validate(data)


def apply_harbor_overrides(spec: harbor, overrides: Mapping[str, object]) -> harbor:
    updated = spec
    for path, value in overrides.items():
        parts = path.split(".")
        if not parts or any(not part for part in parts):
            raise ValueError(f"invalid override path: {path!r}")
        updated = replace_model_path(updated, parts, value)
    return updated


def deep_merge(
    base: dict[str, object],
    extra: Mapping[str, object],
) -> dict[str, object]:
    merged: dict[str, object] = dict(base)
    for key, value in extra.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            merged[key] = deep_merge(
                cast(dict[str, object], existing),
                cast(Mapping[str, object], value),
            )
        else:
            merged[key] = value
    return merged


def is_safe_package_dir(directory: Path, *, expected_uid: int | None = None) -> bool:
    if directory == directory.parent or directory.is_symlink():
        return False
    init_file = directory / "__init__.py"
    try:
        dir_st = os.lstat(directory)
        init_st = os.lstat(init_file)
    except OSError:
        return False
    if not stat.S_ISDIR(dir_st.st_mode) or not stat.S_ISREG(init_st.st_mode):
        return False
    if has_unsafe_write_mode(dir_st) or has_unsafe_write_mode(init_st):
        return False
    if dir_st.st_uid != init_st.st_uid:
        return False
    euid = os.geteuid()
    if euid != 0:
        return dir_st.st_uid == euid
    if expected_uid is not None:
        return dir_st.st_uid == expected_uid
    return dir_st.st_uid == 0


def package_root_for(file_path: Path) -> Path | None:
    try:
        file_st = os.lstat(file_path)
    except OSError:
        return None
    expected_uid = file_st.st_uid if os.geteuid() == 0 else os.geteuid()
    if not is_safe_package_dir(file_path.parent, expected_uid=expected_uid):
        return None
    pkg = file_path.parent
    while is_safe_package_dir(pkg.parent, expected_uid=expected_uid):
        pkg = pkg.parent
    return pkg


def evict_conflicting_package_modules(pkg_name: str, pkg_root: Path) -> None:
    existing_pkg = sys.modules.get(pkg_name)
    existing_file = (
        cast(str | None, getattr(existing_pkg, "__file__", None))
        if existing_pkg is not None
        else None
    )
    if existing_file is None or Path(existing_file).resolve().parent == pkg_root:
        return
    stale = [
        key for key in sys.modules if key == pkg_name or key.startswith(f"{pkg_name}.")
    ]
    for name in stale:
        del sys.modules[name]


def load_package_root_module(pkg_name: str, pkg_root: Path) -> ModuleType:
    existing = sys.modules.get(pkg_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        pkg_root / "__init__.py",
        submodule_search_locations=[str(pkg_root)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load package from {pkg_root}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        _ = sys.modules.pop(pkg_name, None)
        raise
    return module


def import_task_module(file_path: Path) -> ModuleType:
    pkg_root = package_root_for(file_path)
    if pkg_root is not None:
        evict_conflicting_package_modules(pkg_root.name, pkg_root)
        importlib.invalidate_caches()
        pkg_module = load_package_root_module(pkg_root.name, pkg_root)
        rel_parts = file_path.relative_to(pkg_root).with_suffix("").parts
        if rel_parts == ("__init__",):
            return pkg_module
        return importlib.import_module(".".join((pkg_root.name, *rel_parts)))

    module_name = f"ria_target_{file_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def is_concrete_task_subclass(obj: object) -> bool:
    return isinstance(obj, type) and issubclass(obj, task) and obj is not task


def select_task_subclass(
    module: ModuleType,
    *,
    file_path: Path,
    raw_path: str,
    target: str,
    class_name: str | None,
) -> type[task]:
    if class_name is not None:
        candidate = cast(object, getattr(module, class_name, None))
        if not is_concrete_task_subclass(candidate):
            raise ValueError(f"{target!r} is not a ria.task subclass")
        return cast(type[task], candidate)

    module_vars = cast(dict[str, object], vars(module))
    found = [
        cast(type[task], obj)
        for obj in module_vars.values()
        if is_concrete_task_subclass(obj)
        and cast(type[task], obj).__module__ == module.__name__
    ]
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


def resolve_task_class(target: str) -> type[task]:
    """Load a `task` subclass from `path.py` or `path.py:ClassName`."""
    raw_path, sep, suffix = target.rpartition(":")
    if not sep:
        raw_path, class_name = target, None
    else:
        class_name = suffix

    file_path = Path(raw_path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"task module not found: {file_path}")
    module = import_task_module(file_path)
    return select_task_subclass(
        module,
        file_path=file_path,
        raw_path=raw_path,
        target=target,
        class_name=class_name,
    )


def resolve_task_source(task_cls: type[task]) -> task_source:
    """Locate a task class's source file/package and its container `--task` spec."""
    source_file = inspect.getsourcefile(task_cls)
    if source_file is None:
        raise ValueError(f"cannot locate source file for {task_cls.__name__}")
    file_path = Path(source_file).resolve()
    pkg_root = package_root_for(file_path)
    if pkg_root is not None:
        rel_file = file_path.relative_to(pkg_root.parent).as_posix()
        return task_source(pkg_root, True, f"/ria/src/{rel_file}:{task_cls.__name__}")
    return task_source(
        file_path, False, f"/ria/src/{file_path.name}:{task_cls.__name__}"
    )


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

dist_info = purelib / "ria-{ria_ver}.dist-info"
if dist_info.exists():
    shutil.rmtree(dist_info)
dist_info.mkdir(parents=True)
(dist_info / "METADATA").write_text(
    "Metadata-Version: 2.1\\nName: ria\\nVersion: {ria_ver}\\n",
    encoding="utf-8",
)
(dist_info / "INSTALLER").write_text("ria\\n", encoding="utf-8")

scripts.mkdir(parents=True, exist_ok=True)
entry = scripts / "ria"
entry.write_text(
    f"#!{{sys.executable}}\\nfrom ria.ria import ria\\nif __name__ == '__main__':\\n    ria()\\n",
    encoding="utf-8",
)
entry.chmod(0o755)
"""


def copy_ria_runtime(dst: Path) -> None:
    """Bundle a self-contained, lockfile-pinned copy of `ria` for container installation."""
    pkg_src = Path(__file__).resolve().parent
    repo_root = pkg_src.parent
    pyproject_src = repo_root / "pyproject.toml"
    lock_src = repo_root / "uv.lock"
    if not pyproject_src.is_file() or not lock_src.is_file():
        raise FileNotFoundError(
            f"ria pyproject.toml and uv.lock not found under {repo_root}"
        )

    pkg_dst = dst / "ria"
    pkg_dst.mkdir(parents=True, exist_ok=True)
    for item in pkg_src.iterdir():
        if item.is_file() and (item.suffix == ".py" or item.name == "py.typed"):
            _ = shutil.copy2(item, pkg_dst / item.name)

    _ = shutil.copy2(pyproject_src, dst / "pyproject.toml")
    _ = shutil.copy2(lock_src, dst / "uv.lock")
    ria_ver = importlib.metadata.version("ria")
    _ = (dst / "install.py").write_text(
        render_runtime_installer(ria_ver), encoding="utf-8"
    )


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


def copy_task_source(source: task_source, *, ria_src_dir: Path) -> None:
    ria_src_dir.mkdir(parents=True, exist_ok=True)
    if source.is_package:
        copy_tree_checked(
            source.path,
            ria_src_dir / source.path.name,
            limits=source_copy_limits,
            context="task source",
            skip_file=is_ignored_task_source_file,
            skip_dir=is_ignored_task_source_dir,
            preserve_exec=True,
        )
    else:
        _ = copy_regular_file(
            source.path,
            ria_src_dir / source.path.name,
            remaining_bytes=source_copy_limits.max_bytes,
            label=source.path.name,
            context="task source",
            preserve_exec=True,
        )


def copy_venv_files(venv_dir: Path, dst_dir: Path) -> None:
    pyproject = venv_dir / "pyproject.toml"
    uv_lock = venv_dir / "uv.lock"
    if not pyproject.is_file():
        raise FileNotFoundError(f"venv pyproject.toml not found: {pyproject}")
    if not uv_lock.is_file():
        raise FileNotFoundError(f"venv uv.lock not found: {uv_lock}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    _ = copy_regular_file(
        pyproject,
        dst_dir / "pyproject.toml",
        remaining_bytes=source_copy_limits.max_bytes,
        label=str(pyproject),
        context="venv pyproject.toml",
    )
    _ = copy_regular_file(
        uv_lock,
        dst_dir / "uv.lock",
        remaining_bytes=source_copy_limits.max_bytes,
        label=str(uv_lock),
        context="venv uv.lock",
    )


def ensure_dockerfile_text_pinned(
    text: str,
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    unpinned = dockerfile_unpinned_refs_text(text)
    if not unpinned:
        return
    refs = ", ".join(repr(ref) for ref in unpinned)
    msg = f"{label} has unpinned image ref(s): {refs}; pin an @sha256:<digest>"
    if dangerously_allow_unpinned_containers:
        warnings.warn(msg, stacklevel=4)
        return
    raise ValueError(f"{msg} or pass --dangerously-allow-unpinned-containers")


def ensure_image_pinned(
    img: image,
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    if img.base is not None:
        unpinned = img.unpinned_refs()
        if not unpinned:
            return
        if unpinned == (img.base,):
            msg = f"{label} {img.base!r} is unpinned; pin an @sha256:<digest>"
        else:
            refs = ", ".join(repr(ref) for ref in unpinned)
            msg = f"{label} has unpinned image ref(s): {refs}; pin an @sha256:<digest>"
        if dangerously_allow_unpinned_containers:
            warnings.warn(msg, stacklevel=4)
            return
        raise ValueError(f"{msg} or pass --dangerously-allow-unpinned-containers")

    assert img.dockerfile is not None
    if not img.dockerfile.is_file():
        raise FileNotFoundError(f"Dockerfile not found: {img.dockerfile}")
    unpinned = dockerfile_unpinned_refs(img.dockerfile)
    if not unpinned:
        return
    refs = ", ".join(repr(ref) for ref in unpinned)
    msg = f"{label} {img.dockerfile} has unpinned image ref(s): {refs}; pin an @sha256:<digest>"
    if dangerously_allow_unpinned_containers:
        warnings.warn(msg, stacklevel=4)
        return
    raise ValueError(f"{msg} or pass --dangerously-allow-unpinned-containers")


def render_venv_sync_run(
    venv_dir: str,
    *,
    project_dir: str | None = None,
    runtime_dir: str = "/ria/runtime",
) -> str:
    quoted_venv = shlex.quote(venv_dir)
    quoted_rt = shlex.quote(runtime_dir)
    install_script = shlex.quote(PurePosixPath(runtime_dir, "install.py").as_posix())
    if project_dir is not None:
        quoted_proj = shlex.quote(project_dir)
        setup_step = f"UV_PROJECT_ENVIRONMENT={quoted_venv} uv sync --project {quoted_proj} {uv_sync_flags}"
    else:
        setup_step = f"uv venv {quoted_venv}"
    return " && ".join(
        [
            setup_step,
            f"UV_PROJECT_ENVIRONMENT={quoted_venv} uv sync --project {quoted_rt} --inexact {uv_sync_flags}",
            f"{venv_dir}/bin/python {install_script}",
        ]
    )


def ria_bin_path(box: container) -> str:
    return "/opt/venv/bin/ria" if box.venv is not None else "/opt/ria/bin/ria"


def stage_ria_bundle(
    context_dir: Path,
    *,
    task_id: str,
    config_json: str,
    source: task_source,
) -> None:
    ria_dir = context_dir / "ria"
    copy_ria_runtime(ria_dir / "runtime")
    copy_task_source(source, ria_src_dir=ria_dir / "src")
    _ = (ria_dir / f"{task_id}.json").write_text(config_json, encoding="utf-8")


def is_env_secret_dir(rel: PurePosixPath) -> bool:
    return any(is_env_secret_filename(part) for part in rel.parts)


def stage_image_steps(img: image, context_dir: Path) -> list[str]:
    lines: list[str] = []
    copy_index = 0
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
                try:
                    src_st = os.lstat(src_path)
                except FileNotFoundError as err:
                    raise FileNotFoundError(
                        f"image.copy source not found: {src_path}"
                    ) from err
                if stat.S_ISLNK(src_st.st_mode):
                    raise ValueError(f"symlink refused in image.copy: {src_path}")
                if is_env_secret_filename(src_path.name):
                    raise ValueError(
                        f"secret dotenv file refused in image.copy: {src_path}"
                    )
                rel_name = f"{copy_index}_{src_path.name}"
                copy_index += 1
                staged = context_dir / "files" / rel_name
                staged.parent.mkdir(parents=True, exist_ok=True)
                if stat.S_ISDIR(src_st.st_mode):
                    copy_tree_checked(
                        src_path,
                        staged,
                        limits=source_copy_limits,
                        context="image.copy",
                        skip_file=is_env_secret_filename,
                        skip_dir=is_env_secret_dir,
                        preserve_exec=True,
                    )
                else:
                    _ = copy_regular_file(
                        src_path,
                        staged,
                        remaining_bytes=source_copy_limits.max_bytes,
                        label=str(src_path),
                        context="image.copy",
                        preserve_exec=True,
                    )
                copy_args = json.dumps([f"files/{rel_name}", dst])
                lines.append(f"COPY {copy_args}")
    return lines


def render_venv_layers(box: container, context_dir: Path) -> list[str]:
    lines = ["COPY ria/runtime/ /ria/runtime/"]
    if box.venv is not None:
        copy_venv_files(box.venv, context_dir / "venv")
        lines.append("COPY venv/pyproject.toml venv/uv.lock /opt/venv-src/")
        lines.append(
            f"RUN {render_venv_sync_run('/opt/venv', project_dir='/opt/venv-src')} && rm -rf /ria/runtime /opt/venv-src"
        )
        lines.append('ENV PATH="/opt/venv/bin:${PATH}"')
    else:
        lines.append(f"RUN {render_venv_sync_run('/opt/ria')} && rm -rf /ria/runtime")
        lines.append('ENV PATH="/opt/ria/bin:${PATH}"')
    return lines


def render_non_root_user_layer(user: str | int) -> list[str]:
    if not isinstance(user, str) or user == "root":
        return []
    user_name, sep, group_name = user.partition(":")
    if user_name.isdigit():
        return []
    quoted = shlex.quote(user_name)
    checks = [
        f"(id -u {quoted} >/dev/null 2>&1 || useradd -m -s /bin/bash {quoted})",
        f'test "$(id -u {quoted})" -ne 0',
        f'test "$(id -g {quoted})" -ne 0',
    ]
    if sep and group_name and not group_name.isdigit():
        quoted_group = shlex.quote(group_name)
        checks.append(f'test "$(getent group {quoted_group} | cut -d: -f3)" -ne 0')
    return ["RUN " + " && ".join(checks)]


def prepare_context_and_dockerfile(
    box: container,
    *,
    context_dir: Path,
    task_id: str,
    config_json: str,
    source: task_source,
    user: str | int,
    workdir: str,
    include_tests: bool,
    label: str = "base image",
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
) -> None:
    context_dir.mkdir(parents=True, exist_ok=True)
    if box.image.dockerfile is not None:
        if not dangerously_allow_raw_dockerfile:
            raise ValueError(
                f"{label} uses raw Dockerfile {box.image.dockerfile}; use image.from_base(...) or pass --dangerously-allow-raw-dockerfile"
            )
        ensure_image_pinned(
            box.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        raw_text = read_regular_text(
            box.image.dockerfile,
            max_bytes=source_copy_limits.max_bytes,
            context="Dockerfile",
        ).rstrip()
        stage_ria_bundle(
            context_dir,
            task_id=task_id,
            config_json=config_json,
            source=source,
        )
        tail = [
            "USER root",
            f"COPY --from={uv_image} /uv /usr/local/bin/uv",
            *render_venv_layers(box, context_dir),
            *render_non_root_user_layer(user),
            f"RUN mkdir -p {shlex.quote(workdir)}",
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
        _ = (context_dir / "Dockerfile").write_text(rendered, encoding="utf-8")
        return

    ensure_image_pinned(
        box.image,
        label=label,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )
    assert box.image.base is not None
    stage_ria_bundle(
        context_dir,
        task_id=task_id,
        config_json=config_json,
        source=source,
    )

    lines = [
        *render_agent_fetch_stage(box.image.base, box.image.agents),
        f"FROM {box.image.base}",
        f"COPY --from={uv_image} /uv /usr/local/bin/uv",
        *render_agent_runtime_layers(box.image.agents),
        *stage_image_steps(box.image, context_dir),
        *render_venv_layers(box, context_dir),
        *render_non_root_user_layer(user),
        *render_agent_post_user_layers(box.image.agents, user),
        f"RUN mkdir -p {shlex.quote(workdir)}",
        f"WORKDIR {workdir}",
    ]
    if include_tests:
        lines.extend(["COPY test.sh /tests/test.sh", "RUN chmod 0700 /tests/test.sh"])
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
    _ = (context_dir / "Dockerfile").write_text(rendered, encoding="utf-8")


def build_sidecar_service_entry(
    name: str,
    sc: sidecar,
    *,
    stage_dir: Path,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
) -> dict[str, object]:
    label = f"sidecar {name!r} image"
    service: dict[str, object] = {}
    if sc.image.dockerfile is not None:
        if not dangerously_allow_raw_dockerfile:
            raise ValueError(
                f"{label} uses raw Dockerfile {sc.image.dockerfile}; use image.from_base(...) or pass --dangerously-allow-raw-dockerfile"
            )
        ensure_image_pinned(
            sc.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        sidecar_ctx = stage_dir / "sidecar" / name
        sidecar_ctx.mkdir(parents=True, exist_ok=True)
        raw_text = read_regular_text(
            sc.image.dockerfile,
            max_bytes=source_copy_limits.max_bytes,
            context="Dockerfile",
        ).rstrip()
        rendered = raw_text + "\n"
        ensure_dockerfile_text_pinned(
            rendered,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        _ = (sidecar_ctx / "Dockerfile").write_text(rendered, encoding="utf-8")
        service["build"] = {"context": f"sidecar/{name}", "dockerfile": "Dockerfile"}
    elif sc.image.steps:
        ensure_image_pinned(
            sc.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        assert sc.image.base is not None
        sidecar_ctx = stage_dir / "sidecar" / name
        sidecar_ctx.mkdir(parents=True, exist_ok=True)
        df_lines = [
            f"FROM {sc.image.base}",
            *stage_image_steps(sc.image, sidecar_ctx),
        ]
        rendered = "\n".join(df_lines) + "\n"
        ensure_dockerfile_text_pinned(
            rendered,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        _ = (sidecar_ctx / "Dockerfile").write_text(rendered, encoding="utf-8")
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
    if sc.cpus is not None:
        limits["cpus"] = str(sc.cpus)
    if sc.memory_mb is not None:
        limits["memory"] = f"{sc.memory_mb}M"
    if limits:
        resources["limits"] = limits
    if sc.gpus is not None and sc.gpus > 0:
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


def render_compose(
    sidecars: Mapping[str, sidecar],
    *,
    stage_dir: Path | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
) -> str:
    services: dict[str, object] = {}
    for name, sc in sidecars.items():
        if stage_dir is None and (sc.image.steps or sc.image.dockerfile is not None):
            raise ValueError(
                f"buildable sidecar {name!r} requires stage_dir to write Dockerfile context"
            )
        services[name] = build_sidecar_service_entry(
            name,
            sc,
            stage_dir=stage_dir if stage_dir is not None else Path("."),
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
        )
    return dump_yaml({"services": services})


def network_fields(
    hosts: Sequence[str], *, default: str = "no-network"
) -> dict[str, object]:
    if hosts:
        return {"network_mode": "allowlist", "allowed_hosts": list(hosts)}
    return {"network_mode": default}


def container_resource_fields(box: container) -> dict[str, object]:
    fields: dict[str, object] = {}
    if box.cpus is not None:
        fields["cpus"] = box.cpus
    if box.gpus is not None:
        fields["gpus"] = box.gpus
    if box.gpu_types:
        fields["gpu_types"] = list(box.gpu_types)
    if box.memory_mb is not None:
        fields["memory_mb"] = box.memory_mb
    if box.storage_mb is not None:
        fields["storage_mb"] = box.storage_mb
    return fields


def render_agent_setup_command(
    *,
    ria_bin: str,
    task_spec: str,
    task_id: str,
) -> str:
    safe_id = validate_task_id(task_id)
    config_arg = shlex.quote(f"/ria/{safe_id}.json")
    return f"{ria_bin} setup --phase agent --task {shlex.quote(task_spec)} --config {config_arg}"


def render_environment_table(
    item: task, spec: harbor, *, task_spec: str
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


def render_task_toml(item: task, spec: harbor, *, task_spec: str) -> str:
    assert spec.agent.user is not None
    assert spec.agent.workdir is not None
    safe_id = validate_task_id(item.id)
    metadata: dict[str, object] = {**spec.metadata, "task_id": safe_id}
    if spec.agent.container.image.base is not None:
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
    sidecar_artifacts = [
        {"source": artifact_path, "service": name}
        for name, sc in spec.agent.sidecars.items()
        for artifact_path in sc.artifacts
    ]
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
    root["environment"] = render_environment_table(item, spec, task_spec=task_spec)
    root["agent"] = {
        "user": spec.agent.user,
        "timeout_sec": spec.agent.timeout_sec,
        **network_fields(spec.agent.hosts),
    }
    root["verifier"] = render_verifier_table(spec)
    if spec.extra_toml:
        validate_extra_toml(spec.extra_toml)
        root = deep_merge(root, spec.extra_toml)
    return dump_toml(root)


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
    return f"""#!/bin/bash -p
set -euo pipefail
builtin cd /
while IFS= read -r ria_fn; do
  builtin unset -f "$ria_fn" 2>/dev/null || true
done < <(compgen -A function)
for var in "${{!LD_@}}" "${{!PYTHON@}}" "${{!BASH_FUNC_@}}" BASH_ENV ENV CDPATH IFS TMPDIR TEMP TMP SHELLOPTS BASHOPTS PS4; do
  builtin unset "$var" 2>/dev/null || true
done
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1
ria_blocked_agent={quoted_agent_wd}
ria_blocked_verifier={quoted_verifier_wd}
ria_blocked_agent_real="$(cd -P -- "$ria_blocked_agent" 2>/dev/null && pwd -P || printf '%s' "$ria_blocked_agent")"
ria_blocked_verifier_real="$(cd -P -- "$ria_blocked_verifier" 2>/dev/null && pwd -P || printf '%s' "$ria_blocked_verifier")"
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
  ria_resolved="$(cd -P -- "$ria_dir" 2>/dev/null && pwd -P)" || continue
  [[ "$ria_resolved" == "$ria_blocked_agent" || "$ria_resolved" == "$ria_blocked_agent/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_agent_real" || "$ria_resolved" == "$ria_blocked_agent_real/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_verifier" || "$ria_resolved" == "$ria_blocked_verifier/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_verifier_real" || "$ria_resolved" == "$ria_blocked_verifier_real/"* ]] && continue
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


def render_test_sh(item: task, spec: harbor, *, task_spec: str) -> str:
    assert spec.agent.workdir is not None
    assert spec.verifier.workdir is not None
    return render_verifier_test_sh(
        ria_bin=ria_bin_path(spec.verifier.container),
        task_spec=task_spec,
        task_id=item.id,
        agent_workdir=spec.agent.workdir,
        verifier_workdir=spec.verifier.workdir,
    )


def write_instruction(task_dir: Path, item: task, *, with_hints: bool) -> None:
    text = item.instruction().rstrip() + "\n"
    if with_hints:
        hint_text = item.hints()
        if hint_text:
            text = f"{text}\n## Hints\n\n{hint_text.rstrip()}\n"
    _ = (task_dir / "instruction.md").write_text(text, encoding="utf-8")


def write_optional_qa_notes(task_dir: Path, item: task) -> None:
    qa_text = item.qa()
    if qa_text is None or not qa_text.strip():
        return
    qa_notes_path = task_dir / qa_notes_rel_path
    qa_notes_path.parent.mkdir(parents=True, exist_ok=True)
    _ = qa_notes_path.write_text(qa_text.strip() + "\n", encoding="utf-8")


def copy_optional_solve_script(task_dir: Path, solve: Path | None) -> None:
    if solve is None:
        return
    if not solve.is_file():
        raise FileNotFoundError(f"solve script not found: {solve}")
    content = read_regular_text(
        solve, max_bytes=source_copy_limits.max_bytes, context="solve script"
    )
    write_executable(task_dir / "solution" / "solve.sh", content)


def build_task(
    item: task,
    *,
    into: Path,
    with_hints: bool = False,
    overrides: Mapping[str, object] | None = None,
    seed: int | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
) -> Path:
    """Emit a single vanilla Harbor `tasks/<id>/` directory."""
    safe_id = validate_task_id(item.id)
    spec = (
        apply_harbor_overrides(item.build(), overrides) if overrides else item.build()
    )
    assert spec.agent.user is not None
    assert spec.agent.workdir is not None
    assert spec.verifier.user is not None
    assert spec.verifier.workdir is not None

    task_dir = into / safe_id
    if task_dir.is_symlink():
        raise ValueError(f"task output path cannot be a symlink: {task_dir}")
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)

    source = resolve_task_source(type(item))
    config_json = item.dump_config(seed=seed, overrides=overrides)

    write_instruction(task_dir, item, with_hints=with_hints)
    _ = (task_dir / "task.toml").write_text(
        render_task_toml(item, spec, task_spec=source.container_spec),
        encoding="utf-8",
    )

    env_dir = task_dir / "environment"
    prepare_context_and_dockerfile(
        spec.agent.container,
        context_dir=env_dir,
        task_id=safe_id,
        config_json=config_json,
        source=source,
        user=spec.agent.user,
        workdir=spec.agent.workdir,
        include_tests=False,
        label="agent base image",
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
    )
    write_optional_qa_notes(task_dir, item)
    if spec.agent.sidecars:
        _ = (env_dir / "docker-compose.yaml").write_text(
            render_compose(
                spec.agent.sidecars,
                stage_dir=env_dir,
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
            ),
            encoding="utf-8",
        )
    copy_optional_solve_script(task_dir, spec.solve)

    tests_dir = task_dir / "tests"
    write_executable(
        tests_dir / "test.sh",
        render_test_sh(item, spec, task_spec=source.container_spec),
        mode=private_exec_mode,
    )
    if (
        spec.verifier.container != spec.agent.container
        or spec.agent.sidecars
        or spec.verifier.sidecars
    ):
        prepare_context_and_dockerfile(
            spec.verifier.container,
            context_dir=tests_dir,
            task_id=safe_id,
            config_json=config_json,
            source=source,
            user=spec.verifier.user,
            workdir=spec.verifier.workdir,
            include_tests=True,
            label="verifier base image",
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
        )
    if spec.verifier.sidecars:
        _ = (tests_dir / "docker-compose.yaml").write_text(
            render_compose(
                spec.verifier.sidecars,
                stage_dir=tests_dir,
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
            ),
            encoding="utf-8",
        )
    return task_dir


def run_harbor_lint(task_dirs: Sequence[Path]) -> None:
    harbor_bin = shutil.which("harbor")
    if harbor_bin is None or not task_dirs:
        return
    resolved = [str(path.resolve()) for path in task_dirs]
    cmd = [harbor_bin, "lint", "--", *resolved]
    with tempfile.TemporaryDirectory(prefix="ria-lint-") as lint_cwd:
        proc = subprocess.run(
            cmd, cwd=lint_cwd, capture_output=True, text=True, check=False
        )
    if proc.returncode != 0:
        output = (proc.stdout + "\n" + proc.stderr).strip()
        raise RuntimeError(f"harbor lint failed:\n{output}")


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
        )
        for item in gen.tasks
    ]
    if lint and written:
        run_harbor_lint(written)
    return build_result(gen=gen, written=written)
