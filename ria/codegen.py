import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import shlex
import shutil
import subprocess
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from pydantic import BaseModel

from ria.container import container
from ria.generator import generator
from ria.harbor import harbor, submission
from ria.task import task
from ria.toml import dump_toml, dump_yaml

uv_image = "ghcr.io/astral-sh/uv@sha256:cf4eedcaa81655197f625739489effcbe71b61ceb1506f332c3facae5deceded"


@dataclass(frozen=True)
class build_result:
    """Summary returned by `build_tasks`."""

    gen: generator[task]
    written: list[Path]


def parse_override_value(raw: str) -> object:
    try:
        return cast(object, json.loads(raw))
    except json.JSONDecodeError:
        return raw


def parse_set_args(
    items: Sequence[str],
) -> tuple[dict[str, object], dict[str, object]]:
    knobs: dict[str, object] = {}
    harbor_overrides: dict[str, object] = {}
    for entry in items:
        if "=" not in entry:
            raise ValueError(f"--set expects key=value, got {entry!r}")
        key, raw_value = entry.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--set key must be non-empty, got {entry!r}")
        value = parse_override_value(raw_value)
        if "." in key:
            harbor_overrides[key] = value
        else:
            knobs[key] = value
    return knobs, harbor_overrides


def set_dot_path(model: BaseModel, parts: Sequence[str], value: object) -> BaseModel:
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
        data[field_name] = set_dot_path(current, parts[1:], value)
    return model_type.model_validate(data)


def apply_harbor_overrides(spec: harbor, overrides: Mapping[str, object]) -> harbor:
    updated: BaseModel = spec
    for path, value in overrides.items():
        parts = [part for part in path.split(".") if part]
        if not parts:
            raise ValueError(f"invalid override path: {path!r}")
        updated = set_dot_path(updated, parts, value)
    assert isinstance(updated, harbor)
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


def package_root_for(file_path: Path) -> Path | None:
    if not (file_path.parent / "__init__.py").is_file():
        return None
    pkg = file_path.parent
    while (pkg.parent / "__init__.py").is_file():
        pkg = pkg.parent
    return pkg


def resolve_task_class(target: str) -> type[task]:
    """Load a `task` subclass from `path.py` or `path.py:ClassName`."""
    if ":" in target:
        raw_path, class_name = target.rsplit(":", 1)
    else:
        raw_path, class_name = target, None

    file_path = Path(raw_path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"task module not found: {file_path}")

    pkg_root = package_root_for(file_path)
    if pkg_root is not None:
        import_root = str(pkg_root.parent)
        pkg_name = pkg_root.name
        existing_pkg = sys.modules.get(pkg_name)
        existing_file = (
            cast(str | None, getattr(existing_pkg, "__file__", None))
            if existing_pkg is not None
            else None
        )
        if (
            existing_file is not None
            and Path(existing_file).resolve().parent != pkg_root
        ):
            for name in [
                key
                for key in sys.modules
                if key == pkg_name or key.startswith(f"{pkg_name}.")
            ]:
                del sys.modules[name]
        if import_root in sys.path:
            sys.path.remove(import_root)
        sys.path.insert(0, import_root)
        importlib.invalidate_caches()
        rel = file_path.relative_to(pkg_root.parent).with_suffix("")
        module_name = ".".join(rel.parts)
        module = importlib.import_module(module_name)
    else:
        module_name = f"ria_target_{file_path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"could not load module from {file_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    if class_name is not None:
        candidate = getattr(module, class_name, None)
        if not (
            isinstance(candidate, type)
            and issubclass(candidate, task)
            and candidate is not task
        ):
            raise ValueError(f"{target!r} is not a ria.task subclass")
        return candidate

    module_vars = cast(dict[str, object], vars(module))
    found = [
        obj
        for obj in module_vars.values()
        if isinstance(obj, type)
        and issubclass(obj, task)
        and obj is not task
        and obj.__module__ == module.__name__
    ]
    if not found:
        raise ValueError(f"no ria.task subclass found in {file_path}")
    if len(found) > 1:
        names = ", ".join(cls.__name__ for cls in found)
        raise ValueError(
            f"multiple ria.task subclasses in {file_path} ({names}); pass {raw_path}:ClassName"
        )
    return found[0]


def resolve_task_source(task_cls: type[task]) -> tuple[Path, bool, str]:
    """Return `(source_path, is_package_dir, container_task_spec)`."""
    source_file = inspect.getsourcefile(task_cls)
    if source_file is None:
        raise ValueError(f"cannot locate source file for {task_cls.__name__}")
    file_path = Path(source_file).resolve()
    pkg_root = package_root_for(file_path)
    if pkg_root is not None:
        rel_file = file_path.relative_to(pkg_root.parent).as_posix()
        return pkg_root, True, f"/ria/src/{rel_file}:{task_cls.__name__}"
    return file_path, False, f"/ria/src/{file_path.name}:{task_cls.__name__}"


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


def copy_task_source(
    source_path: Path,
    *,
    is_package: bool,
    ria_src_dir: Path,
) -> None:
    ria_src_dir.mkdir(parents=True, exist_ok=True)
    if is_package:
        _ = shutil.copytree(
            source_path,
            ria_src_dir / source_path.name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
        )
    else:
        _ = shutil.copy2(source_path, ria_src_dir / source_path.name)


def copy_venv_files(venv_dir: Path, dst_dir: Path) -> None:
    pyproject = venv_dir / "pyproject.toml"
    uv_lock = venv_dir / "uv.lock"
    if not pyproject.is_file():
        raise FileNotFoundError(f"venv pyproject.toml not found: {pyproject}")
    if not uv_lock.is_file():
        raise FileNotFoundError(f"venv uv.lock not found: {uv_lock}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    _ = shutil.copy2(pyproject, dst_dir / "pyproject.toml")
    _ = shutil.copy2(uv_lock, dst_dir / "uv.lock")


def format_dotenv(env: Mapping[str, str]) -> str:
    lines: list[str] = []
    for key, value in env.items():
        lines.append(f"{key}={json.dumps(value)}")
    return "\n".join(lines) + "\n"


def ria_bin_path(box: container) -> str:
    if box.image.dockerfile is not None:
        return "ria"
    return "/opt/venv/bin/ria" if box.venv is not None else "/opt/ria/bin/ria"


def prepare_context_and_dockerfile(
    box: container,
    *,
    context_dir: Path,
    task_id: str,
    config_json: str,
    source_path: Path,
    is_package: bool,
    user: str | int,
    workdir: str,
    setup_env: Mapping[str, str],
    include_tests: bool,
) -> None:
    context_dir.mkdir(parents=True, exist_ok=True)

    if box.image.dockerfile is not None:
        if not box.image.dockerfile.is_file():
            raise FileNotFoundError(f"Dockerfile not found: {box.image.dockerfile}")
        _ = shutil.copy2(box.image.dockerfile, context_dir / "Dockerfile")
        return

    assert box.image.base is not None
    if not box.image.is_pinned:
        warnings.warn(
            f"base image {box.image.base!r} is unpinned; pin an @sha256:<digest>",
            stacklevel=3,
        )

    ria_dir = context_dir / "ria"
    copy_ria_runtime(ria_dir / "runtime")
    copy_task_source(
        source_path,
        is_package=is_package,
        ria_src_dir=ria_dir / "src",
    )
    if setup_env:
        _ = (ria_dir / ".env").write_text(format_dotenv(setup_env), encoding="utf-8")
    _ = (ria_dir / f"{task_id}.json").write_text(config_json, encoding="utf-8")

    lines: list[str] = [
        f"FROM {box.image.base}",
        f"COPY --from={uv_image} /uv /usr/local/bin/uv",
    ]

    copy_index = 0
    for step in box.image.steps:
        if step.kind == "apt":
            pkgs = " ".join(shlex.quote(pkg) for pkg in step.args)
            lines.append(
                f"RUN apt-get update && apt-get install -y --no-install-recommends {pkgs} && rm -rf /var/lib/apt/lists/*"
            )
        elif step.kind == "env":
            key, value = step.args
            lines.append(f"ENV {key}={json.dumps(value)}")
        elif step.kind == "run":
            lines.append(f"RUN {step.args[0]}")
        elif step.kind == "copy":
            src_raw, dst = step.args
            src_path = Path(src_raw)
            if not src_path.exists():
                raise FileNotFoundError(f"image.copy source not found: {src_path}")
            rel_name = f"{copy_index}_{src_path.name}"
            copy_index += 1
            staged = context_dir / "files" / rel_name
            staged.parent.mkdir(parents=True, exist_ok=True)
            if src_path.is_dir():
                _ = shutil.copytree(src_path, staged)
            else:
                _ = shutil.copy2(src_path, staged)
            lines.append(f"COPY files/{rel_name} {dst}")

    lines.append("COPY ria/runtime/ /ria/runtime/")
    if box.venv is not None:
        copy_venv_files(box.venv, context_dir / "venv")
        lines.append("COPY venv/pyproject.toml venv/uv.lock /opt/venv-src/")
        lines.append(
            "RUN UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --project /opt/venv-src --frozen --no-install-project --no-dev && UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --project /ria/runtime --inexact --frozen --no-install-project --no-dev && /opt/venv/bin/python /ria/runtime/install.py"
        )
        lines.append('ENV PATH="/opt/venv/bin:${PATH}"')
    else:
        lines.append(
            "RUN uv venv /opt/ria && UV_PROJECT_ENVIRONMENT=/opt/ria uv sync --project /ria/runtime --inexact --frozen --no-install-project --no-dev && /opt/ria/bin/python /ria/runtime/install.py"
        )
        lines.append('ENV PATH="/opt/ria/bin:${PATH}"')

    if isinstance(user, str) and user != "root":
        user_name = user.split(":", 1)[0]
        if not user_name.isdigit():
            quoted_user = shlex.quote(user_name)
            lines.append(
                f'RUN (id -u {quoted_user} >/dev/null 2>&1 || useradd -m -s /bin/bash {quoted_user}) && test "$(id -u {quoted_user})" -ne 0'
            )

    lines.append(f"RUN mkdir -p {shlex.quote(workdir)}")
    lines.append(f"WORKDIR {workdir}")

    if include_tests:
        lines.append("COPY test.sh /tests/test.sh")
        lines.append("RUN chmod 0700 /tests/test.sh")

    lines.append("COPY ria/src/ /ria/src/")
    if setup_env:
        lines.append("COPY ria/.env /ria/.env")
    lines.append("RUN chmod -R 0700 /ria")
    lines.append(f"COPY ria/{task_id}.json /ria/{task_id}.json")
    lines.append(f"RUN chmod 0600 /ria/{task_id}.json")

    _ = (context_dir / "Dockerfile").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def render_compose(sidecar: container) -> str:
    if sidecar.image.base is None:
        raise ValueError("sidecar container requires image.from_base(...)")
    if not sidecar.image.is_pinned:
        warnings.warn(
            f"sidecar image {sidecar.image.base!r} is unpinned; pin an @sha256:<digest>",
            stacklevel=3,
        )
    service: dict[str, object] = {"image": sidecar.image.base}
    if sidecar.env:
        service["environment"] = dict(sidecar.env)
    if sidecar.ports:
        service["ports"] = [f"{port}:{port}" for port in sidecar.ports]
    if sidecar.command:
        service["command"] = list(sidecar.command)
    if sidecar.gpus is not None and sidecar.gpus > 0:
        service["deploy"] = {
            "resources": {
                "reservations": {
                    "devices": [
                        {
                            "driver": "nvidia",
                            "count": sidecar.gpus,
                            "capabilities": ["gpu"],
                        }
                    ]
                }
            }
        }
    return dump_yaml({"services": {"sidecar": service}})


def network_fields(hosts: Sequence[str]) -> dict[str, object]:
    if hosts:
        return {"network_mode": "allowlist", "allowed_hosts": list(hosts)}
    return {"network_mode": "no-network"}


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


def render_task_toml(item: task, spec: harbor, *, task_spec: str) -> str:
    assert spec.agent.user is not None
    assert spec.agent.workdir is not None
    assert spec.verifier.user is not None
    assert spec.verifier.workdir is not None

    agent_ria = ria_bin_path(spec.agent.container)
    setup_cmd = f"{agent_ria} setup --phase agent --task {shlex.quote(task_spec)} --config /ria/{item.id}.json"

    env_net: dict[str, object] = (
        {"network_mode": "allowlist", "allowed_hosts": list(spec.setup.hosts)}
        if spec.setup.hosts
        else {"network_mode": "public"}
    )
    env_table: dict[str, object] = {
        **env_net,
        **container_resource_fields(spec.agent.container),
        "workdir": spec.agent.workdir,
    }
    agent_env = {**spec.agent.container.env, **spec.agent.env}
    if agent_env:
        env_table["env"] = agent_env
    env_table["healthcheck"] = {
        "command": setup_cmd,
        "timeout_sec": spec.setup.timeout_sec,
        "retries": 1,
    }

    agent_table: dict[str, object] = {
        "user": spec.agent.user,
        "timeout_sec": spec.agent.timeout_sec,
        **network_fields(spec.agent.hosts),
    }

    verifier_table: dict[str, object] = {
        "environment_mode": "separate",
        "user": spec.verifier.user,
        "timeout_sec": spec.verifier.timeout_sec,
        **network_fields(spec.verifier.hosts),
    }
    verifier_env = {**spec.verifier.container.env, **spec.verifier.env}
    if verifier_env:
        verifier_table["env"] = verifier_env

    if spec.verifier.container != spec.agent.container:
        v_env_table: dict[str, object] = {
            **container_resource_fields(spec.verifier.container),
            "workdir": spec.verifier.workdir,
        }
        verifier_table["environment"] = v_env_table

    root: dict[str, object] = {
        "schema_version": "1.4",
        "metadata": {"task_id": item.id, **spec.metadata},
    }
    if spec.submissions:
        subs = cast(tuple[submission, ...], spec.submissions)
        root["artifacts"] = [
            PurePosixPath(spec.agent.workdir, sub.path).as_posix() for sub in subs
        ]
    root["environment"] = env_table
    root["agent"] = agent_table
    root["verifier"] = verifier_table

    if spec.extra_toml:
        root = deep_merge(root, spec.extra_toml)
    return dump_toml(root)


def render_test_sh(item: task, spec: harbor, *, task_spec: str) -> str:
    quoted = shlex.quote(task_spec)
    verifier_ria = ria_bin_path(spec.verifier.container)
    return f"""#!/usr/bin/env bash
set -euo pipefail
for var in "${{!LD_@}}" "${{!PYTHON@}}"; do
  unset "$var"
done
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1
{verifier_ria} setup --phase verifier --task {quoted} --config /ria/{item.id}.json
{verifier_ria} grade --task {quoted} --config /ria/{item.id}.json
"""


def build_task(
    item: task,
    *,
    into: Path,
    with_hints: bool = False,
    overrides: Mapping[str, object] | None = None,
    seed: int | None = None,
) -> Path:
    """Emit a single vanilla Harbor `tasks/<id>/` directory."""
    spec = item.build()
    if overrides:
        spec = apply_harbor_overrides(spec, overrides)

    assert spec.agent.user is not None
    assert spec.agent.workdir is not None
    assert spec.verifier.user is not None
    assert spec.verifier.workdir is not None

    task_dir = into / item.id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)

    source_path, is_package, task_spec = resolve_task_source(type(item))
    config_json = item.dump_config(seed=seed)

    instruction_text = item.instruction().rstrip() + "\n"
    if with_hints:
        hint_text = item.hints()
        if hint_text:
            instruction_text = f"{instruction_text}\n## Hints\n\n{hint_text.rstrip()}\n"
    _ = (task_dir / "instruction.md").write_text(instruction_text, encoding="utf-8")

    task_toml = render_task_toml(item, spec, task_spec=task_spec)
    _ = (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    env_dir = task_dir / "environment"
    prepare_context_and_dockerfile(
        spec.agent.container,
        context_dir=env_dir,
        task_id=item.id,
        config_json=config_json,
        source_path=source_path,
        is_package=is_package,
        user=spec.agent.user,
        workdir=spec.agent.workdir,
        setup_env=spec.setup.env,
        include_tests=False,
    )
    qa_text = item.qa()
    if qa_text is not None and qa_text.strip():
        qa_notes_path = env_dir / "ria" / "qa_notes.txt"
        qa_notes_path.parent.mkdir(parents=True, exist_ok=True)
        _ = qa_notes_path.write_text(qa_text.strip() + "\n", encoding="utf-8")

    if spec.sidecar is not None:
        _ = (env_dir / "docker-compose.yaml").write_text(
            render_compose(spec.sidecar),
            encoding="utf-8",
        )

    if spec.solve is not None:
        if not spec.solve.is_file():
            raise FileNotFoundError(f"solve script not found: {spec.solve}")
        solution_dir = task_dir / "solution"
        solution_dir.mkdir(parents=True, exist_ok=True)
        solve_dst = solution_dir / "solve.sh"
        _ = shutil.copy2(spec.solve, solve_dst)
        solve_dst.chmod(0o755)

    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    test_sh = tests_dir / "test.sh"
    _ = test_sh.write_text(
        render_test_sh(item, spec, task_spec=task_spec), encoding="utf-8"
    )
    test_sh.chmod(0o755)

    if spec.verifier.container != spec.agent.container:
        prepare_context_and_dockerfile(
            spec.verifier.container,
            context_dir=tests_dir,
            task_id=item.id,
            config_json=config_json,
            source_path=source_path,
            is_package=is_package,
            user=spec.verifier.user,
            workdir=spec.verifier.workdir,
            setup_env=spec.setup.env,
            include_tests=True,
        )

    return task_dir


def run_harbor_lint(task_dirs: Sequence[Path]) -> None:
    harbor_bin = shutil.which("harbor")
    if harbor_bin is None or not task_dirs:
        return
    cmd = [harbor_bin, "lint", *(str(path) for path in task_dirs)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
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
    overrides: Sequence[str] = (),
) -> build_result:
    """Resolve a task template, enumerate tasks, emit Harbor dirs, and lint."""
    task_cls = resolve_task_class(target)
    knobs, harbor_overrides = parse_set_args(overrides)
    gen = task_cls.generate(prune=prune, **knobs)

    written: list[Path] = []
    out_dir = into if into is not None else Path("tasks")
    if not dry_run:
        for item in gen.tasks:
            written.append(
                build_task(
                    item,
                    into=out_dir,
                    with_hints=with_hints,
                    overrides=harbor_overrides,
                )
            )
        if lint and written:
            run_harbor_lint(written)

    return build_result(gen=gen, written=written)
