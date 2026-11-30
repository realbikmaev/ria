import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks
from ria.codegen import uv_image
from ria.container import image
from ria.ria import ria
from ria.toml import dump_toml, dump_yaml

pinned_digest = "a" * 64


def write_sdpa_project(
    root: Path,
    *,
    split_venv: bool = False,
    with_sidecar: bool = False,
    unpinned: bool = False,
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
requires-python = ">=3.12"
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
requires-python = ">=3.12"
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
    v_venv_expr = (
        f"Path({str(verifier_venv)!r})" if split_venv else f"Path({str(agent_venv)!r})"
    )
    sidecar_ref = f"vllm/vllm-openai:v0.8.5@sha256:{pinned_digest}"
    sidecar_expr = (
        f"""container(
            image=image.from_base({sidecar_ref!r}),
            gpus=1,
            env={{"HF_TOKEN": "${{HF_TOKEN}}"}},
            ports=[8000],
            command=["vllm", "serve", "org/judge"],
        )"""
        if with_sidecar
        else "None"
    )

    task_py = pkg / "task.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import Self, override

from pydantic import model_validator

from ria import axis, container, harbor, image, setup_config, stage, task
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
        base = (
            image.from_base({base_ref!r})
            .apt("git", "ninja-build")
            .env(TORCH_CUDA_ARCH_LIST="10.0a")
            .copy({str(ref_file)!r}, "/opt/ref.py")
        )
        agent_box = container(
            image=base,
            venv=Path({str(agent_venv)!r}),
            cpus=8,
            gpus=1,
            gpu_types=["B200"],
            memory_mb=32768,
        )
        verifier_box = container(
            image=base,
            venv={v_venv_expr},
            cpus=8,
            gpus=1,
            gpu_types=["B200"],
            memory_mb=32768,
        )
        return harbor(
            agent=stage(container=agent_box, timeout_sec=1800),
            verifier=stage(
                container=verifier_box,
                timeout_sec=600,
                env={{"HF_TOKEN": "${{HF_TOKEN}}"}},
            ),
            sidecar={sidecar_expr},
            solve=Path({str(solve_path)!r}),
            setup=setup_config(
                timeout_sec=900,
                hosts=["huggingface.co"],
                env={{"DATASET_TAG": "v1"}},
            ),
            submissions=["kernel.py"],
            metadata={{"family": "sdpa"}},
        )
""",
        encoding="utf-8",
    )
    return task_py


def test_toml_and_yaml_round_trip() -> None:
    payload: dict[str, object] = {
        "schema_version": "1.4",
        "artifacts": ["/home/agent/kernel.py"],
        "environment": {
            "cpus": 8,
            "network_mode": "no-network",
            "healthcheck": {"command": "ria setup", "retries": 1},
        },
    }
    parsed = tomllib.loads(dump_toml(payload))
    assert parsed == payload

    yaml_text = dump_yaml(
        {
            "services": {
                "sidecar": {
                    "image": f"vllm/vllm-openai:v0.8.5@sha256:{pinned_digest}",
                    "ports": ["8000:8000"],
                }
            }
        }
    )
    assert "services:\n  sidecar:\n" in yaml_text
    assert f'image: "vllm/vllm-openai:v0.8.5@sha256:{pinned_digest}"' in yaml_text


def test_uv_image_is_digest_pinned_and_runtime_requirements_match_lock() -> None:
    assert image.from_base(uv_image).is_pinned is True
    assert ":" not in uv_image.split("@", 1)[0].rsplit("/", 1)[-1]
    repo_root = Path(__file__).resolve().parent.parent
    committed = (repo_root / "ria" / "runtime_requirements.txt").read_text(
        encoding="utf-8"
    )
    assert "--hash=sha256:" in committed
    proc = subprocess.run(
        [
            "uv",
            "export",
            "--frozen",
            "--no-dev",
            "--no-emit-project",
            "--no-header",
            "--hashes",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert committed == proc.stdout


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
    assert "uv sync --project /opt/venv-src --frozen" in dockerfile
    assert "--no-deps --require-hashes -r /ria/runtime/requirements.txt" in dockerfile
    assert "/opt/venv/bin/python /ria/runtime/install.py" in dockerfile
    assert 'test "$(id -u agent)" -ne 0' in dockerfile
    assert (task_dir / "environment" / "ria" / ".env").is_file()
    assert (task_dir / "environment" / "ria" / "src" / "sdpa" / "helper.py").is_file()
    assert (task_dir / "environment" / "ria" / "runtime" / "requirements.txt").is_file()
    assert (task_dir / "environment" / "ria" / "runtime" / "install.py").is_file()
    assert (task_dir / "solution" / "solve.sh").is_file()
    assert not (task_dir / "tests" / "Dockerfile").exists()

    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    assert '"${!LD_@}" "${!PYTHON@}"' in test_sh
    assert "export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1" in test_sh
    test_lines = test_sh.splitlines()
    assert test_lines[-2].startswith("/opt/venv/bin/ria setup --phase verifier ")
    assert test_lines[-1].startswith("/opt/venv/bin/ria grade --task ")
    assert shutil.which("harbor") is not None


def test_build_split_verifier_and_sidecar_and_dry_run(tmp_path: Path) -> None:
    task_py = write_sdpa_project(tmp_path, split_venv=True, with_sidecar=True)
    out = tmp_path / "tasks"

    dry = build_tasks(str(task_py), into=out, dry_run=True, prune=False)
    assert len(dry.gen.tasks) == 5
    assert dry.written == []
    assert not out.exists()

    built = build_tasks(str(task_py), into=out, prune=False)
    assert len(built.written) == 5

    task_dir = out / "nvfp4-8k"
    assert (task_dir / "environment" / "docker-compose.yaml").is_file()
    compose = (task_dir / "environment" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "sidecar:" in compose
    assert "nvidia" in compose

    verifier_df = (task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY test.sh /tests/test.sh" in verifier_df
    assert (task_dir / "tests" / "venv" / "uv.lock").is_file()


def test_unpinned_base_image_warns_and_cli_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_py = write_sdpa_project(tmp_path, unpinned=True)
    out = tmp_path / "tasks"

    with pytest.warns(UserWarning, match="unpinned"):
        _ = build_tasks(str(task_py), into=out, lint=False)

    with pytest.raises(SystemExit) as exc:
        ria(["build", str(task_py), "--into", str(out), "--dry-run", "--no-prune"])
    assert exc.value.code == 0
    captured = capsys.readouterr().out
    assert "sdpa: 6 total -> 5 valid, 1 invalid, 0 pruned -> 5 tasks" in captured
    assert "nvfp4-8k" in captured
