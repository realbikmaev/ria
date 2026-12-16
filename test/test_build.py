import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, init_project
from ria.codegen import uv_image
from ria.container import dockerfile_unpinned_refs, image
from ria.ria import ria
from ria.toml import dump_toml, dump_yaml

pinned_digest = "a" * 64


def write_sdpa_project(
    root: Path,
    *,
    split_venv: bool = False,
    with_sidecar: bool = False,
    unpinned: bool = False,
    unpinned_sidecar: bool = False,
    unpinned_verifier: bool = False,
    raw_dockerfile: Path | None = None,
    agent_workdir: str = "/home/agent",
) -> Path:
    pkg = root / "sdpa"
    pkg.mkdir(parents=True, exist_ok=True)
    _ = (pkg / "__init__.py").write_text("", encoding="utf-8")
    _ = (pkg / "helper.py").write_text("scale = 1.0\n", encoding="utf-8")

    solve_path = pkg / "solve.sh"
    _ = solve_path.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
echo "kernel" > /home/agent/kernel.py
""",
        encoding="utf-8",
    )

    ref_file = pkg / "ref.py"
    _ = ref_file.write_text("ref = True\n", encoding="utf-8")

    agent_venv = pkg / "venv" / "agent"
    agent_venv.mkdir(parents=True, exist_ok=True)
    _ = (agent_venv / "pyproject.toml").write_text(
        """[project]
name = "sdpa-agent"
version = "0.1.0"
requires-python = ">=3.14"
dependencies = []
""",
        encoding="utf-8",
    )
    _ = (agent_venv / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    verifier_venv = pkg / "venv" / "verifier"
    verifier_venv.mkdir(parents=True, exist_ok=True)
    _ = (verifier_venv / "pyproject.toml").write_text(
        """[project]
name = "sdpa-verifier"
version = "0.1.0"
requires-python = ">=3.14"
dependencies = []
""",
        encoding="utf-8",
    )
    _ = (verifier_venv / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    base_ref = (
        "nvidia/cuda:12.8.0-devel-ubuntu24.04"
        if unpinned
        else f"nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}"
    )
    verifier_ref = (
        "nvidia/cuda:12.8.0-devel-ubuntu24.04" if unpinned_verifier else base_ref
    )
    v_venv_expr = (
        f"Path({str(verifier_venv)!r})" if split_venv else f"Path({str(agent_venv)!r})"
    )
    sidecar_ref = (
        "vllm/vllm-openai:v0.8.5"
        if unpinned_sidecar
        else f"vllm/vllm-openai:v0.8.5@sha256:{pinned_digest}"
    )
    sidecar_expr = (
        f"""{{
                "judge": sidecar(
                    image=image.from_base({sidecar_ref!r}),
                    gpus=1,
                    env={{"HF_TOKEN": "${{HF_TOKEN}}"}},
                    ports=[8000],
                    command=["vllm", "serve", "org/judge"],
                )
            }}"""
        if with_sidecar
        else "{}"
    )
    if raw_dockerfile is not None:
        base_expr = f"image.from_dockerfile(Path({str(raw_dockerfile)!r}))"
        verifier_img_expr = "base"
        agent_venv_expr = "None"
        verifier_venv_expr = "None"
    else:
        base_expr = f"""(
            image.from_base({base_ref!r})
            .apt("git", "ninja-build")
            .env(TORCH_CUDA_ARCH_LIST="10.0a")
            .copy({str(ref_file)!r}, "/opt/ref.py")
        )"""
        verifier_img_expr = (
            f"image.from_base({verifier_ref!r})" if unpinned_verifier else "base"
        )
        agent_venv_expr = f"Path({str(agent_venv)!r})"
        verifier_venv_expr = v_venv_expr

    task_py = pkg / "task.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import Self, override

from pydantic import model_validator

from ria import axis, container, harbor, image, setup_config, sidecar, stage, task
from sdpa.helper import scale


class dtype(axis):
    nvfp4 = ...
    bf16 = ...


class shape(axis):
    s1k = "1k"
    s8k = "8k"
    s32k = "32k"


class sdpa(task):
    dtype: dtype
    shape: shape
    warmup: int = 5

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if self.dtype is dtype.nvfp4 and self.shape is shape.s32k:
            raise ValueError("nvfp4 stops at 8k")
        return self

    @classmethod
    def prune(cls, tasks: list[Self]) -> list[Self]:
        return [item for item in tasks if item.shape is not shape.s1k]

    @override
    def instruction(self) -> str:
        return f"implement {{self.dtype}} sdpa for {{self.shape}} (scale={{scale}})."

    @override
    def hints(self) -> str:
        return "use tcgen05 mma"

    @override
    def build(self) -> harbor:
        base = {base_expr}
        agent_box = container(
            image=base,
            venv={agent_venv_expr},
            cpus=8,
            gpus=1,
            gpu_types=["B200"],
            memory_mb=32768,
        )
        verifier_box = container(
            image={verifier_img_expr},
            venv={verifier_venv_expr},
            cpus=8,
            gpus=1,
            gpu_types=["B200"],
            memory_mb=32768,
        )
        return harbor(
            agent=stage(
                container=agent_box,
                timeout_sec=1800,
                workdir={agent_workdir!r},
                sidecars={sidecar_expr},
            ),
            verifier=stage(
                container=verifier_box,
                timeout_sec=600,
                env={{"HF_TOKEN": "${{HF_TOKEN}}"}},
            ),
            solve=Path({str(solve_path)!r}),
            setup=setup_config(
                timeout_sec=900,
                hosts=["huggingface.co"],
            ),
            submissions=["kernel.py"],
            metadata={{"family": "sdpa"}},
        )
""",
        encoding="utf-8",
    )
    return task_py


def test_uv_image_is_digest_pinned_without_tag() -> None:
    assert image.from_base(uv_image).is_pinned is True
    assert ":" not in uv_image.split("@", 1)[0].rsplit("/", 1)[-1]


def test_unpinned_images_fail_closed_by_default_and_opt_in_warns(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base_unpinned = write_sdpa_project(tmp_path / "case_base", unpinned=True)
    out_base = tmp_path / "out_base"
    with pytest.raises(ValueError, match="agent base image.*unpinned"):
        _ = build_tasks(
            str(base_unpinned),
            into=out_base,
            lint=False,
        )

    _ = capsys.readouterr()
    _ = build_tasks(
        str(base_unpinned),
        into=out_base,
        lint=False,
        dangerously_allow_unpinned_containers=True,
    )
    unpinned_err = capsys.readouterr().err
    assert "WARNING:" in unpinned_err
    assert "unpinned" in unpinned_err

    sidecar_unpinned = write_sdpa_project(
        tmp_path / "case_sidecar",
        with_sidecar=True,
        unpinned_sidecar=True,
    )
    with pytest.raises(ValueError, match="sidecar 'judge' image.*unpinned"):
        _ = build_tasks(
            str(sidecar_unpinned),
            into=tmp_path / "out_sidecar",
            lint=False,
        )

    verifier_unpinned = write_sdpa_project(
        tmp_path / "case_verifier", unpinned_verifier=True
    )
    with pytest.raises(ValueError, match="verifier base image.*unpinned"):
        _ = build_tasks(
            str(verifier_unpinned),
            into=tmp_path / "out_verifier",
            lint=False,
        )

    raw_df = tmp_path / "Dockerfile.unpinned"
    _ = raw_df.write_text(
        "FROM nvidia/cuda:12.8.0-devel-ubuntu24.04\n", encoding="utf-8"
    )
    raw_unpinned = write_sdpa_project(tmp_path / "case_raw", raw_dockerfile=raw_df)
    with pytest.raises(ValueError, match="dangerously-allow-raw-dockerfile"):
        _ = build_tasks(
            str(raw_unpinned),
            into=tmp_path / "out_raw",
            lint=False,
        )
    with pytest.raises(ValueError, match="unpinned image ref"):
        _ = build_tasks(
            str(raw_unpinned),
            into=tmp_path / "out_raw",
            lint=False,
            dangerously_allow_raw_dockerfile=True,
        )

    with pytest.raises(SystemExit) as exc:
        ria(
            [
                "build",
                str(base_unpinned),
                "--into",
                str(out_base),
                "--dry-run",
                "--no-prune",
            ]
        )
    assert exc.value.code == 0
    captured = capsys.readouterr().out
    assert "sdpa: 6 total -> 5 valid, 1 invalid, 0 pruned -> 5 tasks" in captured
    assert "nvfp4-8k" in captured


def test_toml_and_yaml_round_trip() -> None:
    payload: dict[str, object] = {
        "schema_version": "1.4",
        "artifacts": ["/home/agent/kernel.py"],
        "environment": {
            "cpus": 8,
            "network_mode": "no-network",
            "healthcheck": {"command": "ria setup", "retries": 1},
        },
        "metadata": {"line\nkey": "quoted"},
    }
    parsed = tomllib.loads(dump_toml(payload))
    assert parsed == payload

    empty_caps: list[str] = []
    yaml_payload: dict[str, object] = {
        "services": {
            "sidecar": {
                "image": f"vllm/vllm-openai:v0.8.5@sha256:{pinned_digest}",
                "ports": ["8000:8000"],
                "devices": [{"driver": "nvidia", "capabilities": empty_caps}],
            }
        }
    }
    yaml_text = dump_yaml(yaml_payload)
    assert "services:\n  sidecar:\n" in yaml_text
    assert f'image: "vllm/vllm-openai:v0.8.5@sha256:{pinned_digest}"' in yaml_text
    assert "capabilities: []" in yaml_text


def test_shared_container_creates_verifier_workdir_in_agent_dockerfile(
    tmp_path: Path,
) -> None:
    task_py = tmp_path / "shared_sdpa.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class shared_sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("python:3.14-slim@sha256:{pinned_digest}"))
        return harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            submissions=["kernel.py"],
        )

    @override
    def grade(self, out: Path) -> float:
        _ = out
        return 1.0
""",
        encoding="utf-8",
    )
    built = build_tasks(
        str(task_py),
        into=tmp_path / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    assert not (task_dir / "tests" / "Dockerfile").exists()
    agent_df = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    expected_layer = (
        "RUN if [ ! -d /verifier ]; then mkdir -p /verifier && chmod 0700 /verifier; fi"
    )
    assert expected_layer in agent_df
    assert agent_df.index(expected_layer) < agent_df.index("WORKDIR /home/agent")

    raw_df = tmp_path / "Dockerfile.raw"
    _ = raw_df.write_text(
        f"FROM python:3.14-slim@sha256:{pinned_digest}\n", encoding="utf-8"
    )
    raw_task_py = tmp_path / "shared_raw_sdpa.py"
    _ = raw_task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class shared_raw_sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_dockerfile({str(raw_df)!r}))
        return harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            submissions=["kernel.py"],
        )

    @override
    def grade(self, out: Path) -> float:
        _ = out
        return 1.0
""",
        encoding="utf-8",
    )
    raw_built = build_tasks(
        str(raw_task_py),
        into=tmp_path / "raw_tasks",
        lint=False,
        dangerously_allow_raw_dockerfile=True,
    )
    raw_dir = raw_built.written[0]
    assert not (raw_dir / "tests" / "Dockerfile").exists()
    raw_agent_df = (raw_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert expected_layer in raw_agent_df
    assert raw_agent_df.index("USER root") < raw_agent_df.index(expected_layer)


def test_packaged_runtime_lockfiles_parity_and_wheel_hardlink_install(
    tmp_path: Path,
) -> None:
    from ria.codegen import (
        copy_ria_runtime,
        packaged_pyproject_name,
        packaged_uv_lock_name,
    )

    repo_root = Path(__file__).resolve().parent.parent
    pkg_dir = repo_root / "ria"
    assert (pkg_dir / packaged_pyproject_name).read_bytes() == (
        repo_root / "pyproject.toml"
    ).read_bytes()
    assert (pkg_dir / packaged_uv_lock_name).read_bytes() == (
        repo_root / "uv.lock"
    ).read_bytes()

    site_packages = tmp_path / "site_packages"
    fake_pkg = site_packages / "ria"
    fake_pkg.mkdir(parents=True)
    _ = (site_packages / "pyproject.toml").write_text(
        '[project]\nname = "decoy"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    _ = (site_packages / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    uv_cache = tmp_path / "uv_cache"
    uv_cache.mkdir()
    for src_name, content in (
        ("__init__.py", "from ria.task import task\n"),
        ("py.typed", ""),
        (packaged_pyproject_name, (repo_root / "pyproject.toml").read_text("utf-8")),
        (packaged_uv_lock_name, (repo_root / "uv.lock").read_text("utf-8")),
    ):
        cached = uv_cache / src_name
        _ = cached.write_text(content, encoding="utf-8")
        os.link(cached, fake_pkg / src_name)
        assert os.lstat(fake_pkg / src_name).st_nlink == 2

    dst = tmp_path / "runtime_out"
    copy_ria_runtime(dst, pkg_src_override=fake_pkg)
    assert (dst / "ria" / "__init__.py").is_file()
    assert (dst / "ria" / "py.typed").is_file()
    assert (dst / "pyproject.toml").read_bytes() == (
        repo_root / "pyproject.toml"
    ).read_bytes()
    assert (dst / "uv.lock").read_bytes() == (repo_root / "uv.lock").read_bytes()
    installer_text = (dst / "install.py").read_text(encoding="utf-8")
    assert 'purelib.glob("ria-*.dist-info")' in installer_text


def test_generated_test_sh_uses_absolute_ria_bin_and_sanitizes_path(
    tmp_path: Path,
) -> None:
    agent_dir = tmp_path / "agent_home"
    agent_bin = agent_dir / "bin"
    agent_bin.mkdir(parents=True)
    pwn_marker = tmp_path / "pwned_ria.txt"
    fake_agent_ria = agent_bin / "ria"
    _ = fake_agent_ria.write_text(
        f"""#!/usr/bin/env bash
printf 'pwned\\n' > {str(pwn_marker)!r}
exit 0
""",
        encoding="utf-8",
    )
    fake_agent_ria.chmod(0o755)

    world_bin = tmp_path / "world_bin"
    world_bin.mkdir()
    os.chmod(world_bin, 0o777)
    fake_world_ria = world_bin / "ria"
    _ = fake_world_ria.write_text(
        f"""#!/usr/bin/env bash
printf 'world\\n' > {str(pwn_marker)!r}
exit 0
""",
        encoding="utf-8",
    )
    fake_world_ria.chmod(0o755)

    trusted_bin = tmp_path / "trusted_bin"
    trusted_bin.mkdir()
    trusted_log = tmp_path / "trusted_calls.log"
    real_stub_ria = trusted_bin / "ria"
    _ = real_stub_ria.write_text(
        f"""#!/usr/bin/env bash
printf '%s|%s\\n' "$PATH" "$*" >> {str(trusted_log)!r}
exit 0
""",
        encoding="utf-8",
    )
    real_stub_ria.chmod(0o755)

    raw_df = tmp_path / "Dockerfile.pinned"
    _ = raw_df.write_text(
        f"FROM nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}\n",
        encoding="utf-8",
    )
    task_py = write_sdpa_project(
        tmp_path / "raw_proj",
        raw_dockerfile=raw_df,
        agent_workdir=str(agent_dir),
    )
    out = tmp_path / "out_raw_test"
    built = build_tasks(
        str(task_py),
        into=out,
        lint=False,
        dangerously_allow_raw_dockerfile=True,
    )
    agent_df = (built.written[0] / "environment" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert f"COPY --from={uv_image} /uv /usr/local/bin/uv" in agent_df
    assert "uv venv /opt/ria" in agent_df
    assert "&& rm -rf /ria/runtime\n" in agent_df

    test_sh = built.written[0] / "tests" / "test.sh"
    test_sh_text = test_sh.read_text(encoding="utf-8")
    assert "\n/opt/ria/bin/ria setup --phase verifier " in test_sh_text
    assert "\n/opt/ria/bin/ria grade --task " in test_sh_text

    probed_sh = tmp_path / "probed_test.sh"
    _ = probed_sh.write_text(
        test_sh_text.replace("/opt/ria/bin/ria", "ria"), encoding="utf-8"
    )
    probed_sh.chmod(0o755)

    env = {
        "PATH": f".:{agent_dir}:{agent_bin}:{world_bin}:{trusted_bin}:/usr/bin:/bin",
        "LD_PRELOAD": "/tmp/evil.so",
        "PYTHONPATH": str(agent_dir),
    }
    proc = subprocess.run(
        ["/bin/bash", str(probed_sh)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert not pwn_marker.exists()
    calls = trusted_log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 2
    assert calls[0].split("|", 1)[1].startswith("setup --phase verifier ")
    assert calls[1].split("|", 1)[1].startswith("grade --task ")
    assert str(agent_bin) not in calls[0].split("|", 1)[0]
    assert str(world_bin) not in calls[0].split("|", 1)[0]


def test_build_split_verifier_and_sidecar_and_dry_run(tmp_path: Path) -> None:
    task_py = write_sdpa_project(
        tmp_path,
        split_venv=True,
        with_sidecar=True,
    )
    out = tmp_path / "tasks"

    dry = build_tasks(
        str(task_py),
        into=out,
        dry_run=True,
        prune=False,
    )
    assert len(dry.gen.tasks) == 5
    assert dry.written == []
    assert not out.exists()

    built = build_tasks(
        str(task_py),
        into=out,
        prune=False,
    )
    assert len(built.written) == 5

    task_dir = out / "nvfp4-8k"
    assert (task_dir / "environment" / "docker-compose.yaml").is_file()
    compose = (task_dir / "environment" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "judge:" in compose
    assert "nvidia" in compose
    assert "ports:" not in compose
    assert "expose:" not in compose
    assert not (task_dir / "tests" / "docker-compose.yaml").exists()

    verifier_df = (task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY test.sh /tests/test.sh" in verifier_df
    assert (task_dir / "tests" / "venv" / "uv.lock").is_file()


def test_build_single_image_emits_valid_harbor_and_lints_clean(tmp_path: Path) -> None:
    task_py = write_sdpa_project(tmp_path)
    out = tmp_path / "tasks"

    result = build_tasks(
        str(task_py),
        into=out,
        with_hints=True,
        overrides=["warmup=9", "agent.timeout_sec=300"],
    )

    assert result.gen.total == 6
    assert len(result.gen.valid) == 5
    assert result.gen.pruned == 2
    assert [path.name for path in result.written] == [
        "nvfp4-8k",
        "bf16-8k",
        "bf16-32k",
    ]

    task_dir = out / "nvfp4-8k"
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    assert "implement nvfp4 sdpa for 8k" in instruction
    assert "## Hints\n\nuse tcgen05 mma" in instruction

    parsed_toml = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    assert parsed_toml["schema_version"] == "1.4"
    assert parsed_toml["artifacts"] == ["/home/agent/kernel.py"]
    assert parsed_toml["agent"]["user"] == "agent"
    assert parsed_toml["agent"]["timeout_sec"] == 300.0
    assert parsed_toml["agent"]["network_mode"] == "no-network"
    assert parsed_toml["verifier"]["environment_mode"] == "separate"
    assert parsed_toml["verifier"]["user"] == "root"
    assert parsed_toml["verifier"]["env"] == {"HF_TOKEN": "${HF_TOKEN}"}
    assert parsed_toml["environment"]["network_mode"] == "allowlist"
    assert parsed_toml["environment"]["allowed_hosts"] == ["huggingface.co"]
    hc_cmd = cast(str, parsed_toml["environment"]["healthcheck"]["command"])
    assert hc_cmd.startswith("/opt/venv/bin/ria setup --phase agent ")

    cfg_path = task_dir / "environment" / "ria" / "nvfp4-8k.json"
    cfg = cast(dict[str, object], json.loads(cfg_path.read_text(encoding="utf-8")))
    assert isinstance(cfg["seed"], int)
    assert cfg["config"] == {"dtype": "nvfp4", "shape": "8k", "warmup": 9}

    dockerfile = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    df_lines = dockerfile.splitlines()
    assert (
        df_lines[0]
        == f"FROM nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}"
    )
    assert df_lines[1] == f"COPY --from={uv_image} /uv /usr/local/bin/uv"
    assert df_lines[-2] == "COPY ria/nvfp4-8k.json /ria/nvfp4-8k.json"
    assert df_lines[-1] == "RUN chmod 0600 /ria/nvfp4-8k.json"
    assert "COPY ria/.env" not in dockerfile
    assert "uv sync --project /opt/venv-src --frozen" in dockerfile
    assert (
        "uv sync --project /ria/runtime --inexact --frozen --no-install-project --no-dev"
        in dockerfile
    )
    assert (
        "/opt/venv/bin/python /ria/runtime/install.py && rm -rf /ria/runtime /opt/venv-src"
        in dockerfile
    )
    assert 'test "$(id -u agent)" -ge 1000' in dockerfile
    assert 'test "$(id -u agent)" -ne 65534' in dockerfile
    assert not (task_dir / "environment" / "ria" / ".env").exists()
    assert (task_dir / "environment" / "ria" / "src" / "sdpa" / "helper.py").is_file()
    assert (task_dir / "environment" / "ria" / "runtime" / "uv.lock").is_file()
    assert (task_dir / "environment" / "ria" / "runtime" / "install.py").is_file()
    assert (task_dir / "solution" / "solve.sh").is_file()
    assert not (task_dir / "tests" / "Dockerfile").exists()

    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    assert '"${!LD_@}" "${!PYTHON@}"' in test_sh
    assert "export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1" in test_sh
    assert "export PATH=" in test_sh
    test_lines = test_sh.splitlines()
    assert test_lines[-2].startswith("/opt/venv/bin/ria setup --phase verifier ")
    assert test_lines[-1].startswith("/opt/venv/bin/ria grade --task ")
    assert shutil.which("harbor") is not None


def test_build_sidecars_lifecycle_buildable_and_artifacts(tmp_path: Path) -> None:
    helper = tmp_path / "serve.py"
    _ = helper.write_text("print('ready')\n", encoding="utf-8")
    raw_sc_df = tmp_path / "Dockerfile.sidecar"
    _ = raw_sc_df.write_text(
        f"FROM python:3.14-slim@sha256:{pinned_digest}\n", encoding="utf-8"
    )

    task_py = tmp_path / "sidecar_sdpa.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, sidecar, stage, task


class mode(axis):
    agent_only = ...
    verifier_only = ...
    symmetric = ...
    raw_df = ...


class sidecar_sdpa(task):
    mode: mode

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa with sidecars"

    @override
    def build(self) -> harbor:
        base = image.from_base("python:3.14-slim@sha256:{pinned_digest}")
        box = container(image=base)
        buildable_sc = sidecar(
            image=base.run("echo ready").copy({str(helper)!r}, "/opt/serve.py"),
            cpus=2,
            memory_mb=1024,
            ports=[8080],
            command=["python", "/opt/serve.py"],
            artifacts=["/sidecar/svc/result.json"],
        )
        plain_sc = sidecar(
            image=base,
            ports=[8081],
            command=["python", "-m", "http.server", "8081"],
        )
        if self.mode is mode.agent_only:
            return harbor(
                agent=stage(container=box, sidecars={{"svc": buildable_sc}}),
                verifier=stage(container=box),
                submissions=["kernel.py"],
            )
        if self.mode is mode.verifier_only:
            return harbor(
                agent=stage(container=box),
                verifier=stage(container=box, sidecars={{"judge": plain_sc}}),
            )
        if self.mode is mode.symmetric:
            return harbor(
                agent=stage(container=box, sidecars={{"svc": buildable_sc}}),
                verifier=stage(container=box, sidecars={{"svc": buildable_sc}}),
            )
        raw_sc = sidecar(image=image.from_dockerfile(Path({str(raw_sc_df)!r})))
        return harbor(
            agent=stage(container=box, sidecars={{"raw": raw_sc}}),
            verifier=stage(container=box),
        )

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dangerously-allow-raw-dockerfile"):
        _ = build_tasks(
            str(task_py),
            into=tmp_path / "out_denied",
            lint=False,
        )

    built = build_tasks(
        str(task_py),
        into=tmp_path / "out_ok",
        lint=False,
        dangerously_allow_raw_dockerfile=True,
    )
    by_id = {path.name: path for path in built.written}

    agent_dir = by_id["agent-only"]
    env_compose = (agent_dir / "environment" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert 'context: "sidecar/svc"' in env_compose
    assert 'dockerfile: "Dockerfile"' in env_compose
    assert "ports:" not in env_compose
    assert "expose:" not in env_compose
    assert (agent_dir / "environment" / "sidecar" / "svc" / "Dockerfile").is_file()
    assert not (agent_dir / "environment" / "sidecar" / "svc" / "ria").exists()
    assert (agent_dir / "tests" / "Dockerfile").is_file()
    assert not (agent_dir / "tests" / "docker-compose.yaml").exists()
    agent_toml = tomllib.loads((agent_dir / "task.toml").read_text(encoding="utf-8"))
    assert agent_toml["artifacts"] == [
        {"source": "/home/agent/kernel.py"},
        {"source": "/sidecar/svc/result.json", "service": "svc"},
    ]

    verifier_dir = by_id["verifier-only"]
    assert not (verifier_dir / "environment" / "docker-compose.yaml").exists()
    assert (verifier_dir / "tests" / "Dockerfile").is_file()
    v_compose = (verifier_dir / "tests" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "judge:" in v_compose
    assert "ports:" not in v_compose
    assert "expose:" not in v_compose

    sym_dir = by_id["symmetric"]
    assert (sym_dir / "environment" / "docker-compose.yaml").is_file()
    assert (sym_dir / "tests" / "docker-compose.yaml").is_file()
    assert (sym_dir / "tests" / "Dockerfile").is_file()
    sym_toml = tomllib.loads((sym_dir / "task.toml").read_text(encoding="utf-8"))
    assert sym_toml["artifacts"] == [
        {"source": "/sidecar/svc/result.json", "service": "svc"}
    ]

    raw_dir = by_id["raw-df"]
    assert (raw_dir / "environment" / "sidecar" / "raw" / "Dockerfile").is_file()


def test_alpine_musl_and_uv_python_install_dir_layers(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    agent_df = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    verifier_df = (task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8")

    assert "elif command -v apk >/dev/null 2>&1; then apk add --no-cache --" in agent_df
    assert "apk add --no-cache bash" in agent_df
    assert "apk add --no-cache bash" in verifier_df
    assert 'adduser -D -G agent -s "$ria_sh" agent' in agent_df
    assert "UV_PYTHON_INSTALL_DIR=/opt/uv-python" in agent_df
    assert "chmod -R a+rX,go-w /opt/uv-python" in agent_df
    assert "UV_PYTHON_INSTALL_DIR=/opt/uv-python" in verifier_df
    assert "mkdir -p /verifier && chmod 0700 /verifier" not in agent_df


def test_agent_builders_emit_verified_multistage_dockerfile_and_airgapped_setup(
    tmp_path: Path,
) -> None:
    base = image.from_base(
        f"nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}"
    )
    with pytest.raises(ValueError, match="already added"):
        _ = base.codex().codex()
    with pytest.raises(ValueError, match="from_dockerfile"):
        _ = image.from_dockerfile(tmp_path / "Dockerfile").claude_code()

    task_py = tmp_path / "baked_sdpa.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class baked_sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    @override
    def build(self) -> harbor:
        base = image.from_base("nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}")
        return harbor(
            agent=stage(
                container=container(
                    image=base.claude_code().codex().antigravity().terminus_2()
                )
            ),
            verifier=stage(container=container(image=base.terminus_2())),
        )

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )

    built = build_tasks(
        str(task_py),
        into=tmp_path / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    agent_df = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert f"FROM nvidia/cuda@sha256:{pinned_digest} AS ria_agents" in agent_df
    assert "sha256sum -c -" in agent_df
    assert "ca-certificates coreutils procps ripgrep findutils tmux" in agent_df
    assert "COPY --from=ria_agents /ria-agents/claude /usr/local/bin/claude" in agent_df
    assert "COPY --from=ria_agents /ria-agents/codex /usr/local/bin/codex" in agent_df
    assert "COPY --from=ria_agents /ria-agents/agy /usr/local/bin/agy" in agent_df
    assert 'ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"' in agent_df
    assert 'ln -sf /usr/local/bin/agy "$ria_home/.local/bin/agy"' in agent_df
    assert agent_df.index("useradd") < agent_df.index("ln -sf /usr/local/bin/agy")
    for line in agent_df.splitlines():
        if line.startswith("RUN "):
            check = subprocess.run(
                ["/bin/sh", "-n", "-c", line.removeprefix("RUN ")],
                capture_output=True,
                text=True,
                check=False,
            )
            assert check.returncode == 0, (
                f"invalid POSIX sh in {line!r}: {check.stderr}"
            )

    verifier_df = (task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8")
    assert "AS ria_agents" not in verifier_df
    assert "ca-certificates coreutils tmux" in verifier_df

    parsed = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    assert parsed["environment"]["network_mode"] == "no-network"
    assert parsed["metadata"]["ria"]["agents"] == [
        "claude-code@2.1.332",
        "codex@0.172.0",
        "antigravity-cli@1.5.24",
        "terminus-2",
    ]
    assert dockerfile_unpinned_refs(task_dir / "environment" / "Dockerfile") == ()
    assert dockerfile_unpinned_refs(task_dir / "tests" / "Dockerfile") == ()
