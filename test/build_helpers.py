from pathlib import Path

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
