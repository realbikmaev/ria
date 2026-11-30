# ria

`ria` compiles a typed Python task class into vanilla Harbor RL task directories (`tasks/<id>/`).

Most Harbor task families start as one hand-written task and turn into dozens of copy-pasted directories. Once you have more than a handful, the Dockerfiles drift, someone leaves root or network access on during rollout, datasets sit unpinned on `main`, and every author writes a different red-teaming script to check for reward hacks.

Here is a Blackwell SDPA kernel family written in `ria`:

```python
from pathlib import Path
from typing import Self, override

from pydantic import model_validator

from ria import (
    axis,
    container,
    dataset,
    harbor,
    image,
    phase,
    setup_config,
    stage,
    task,
)


class dtype(axis):
    nvfp4 = ...
    fp8 = ...
    bf16 = ...


class layout(axis):
    mha = ...
    gqa = ...
    mqa = ...


class seq(axis):
    s1k = "1k"
    s8k = "8k"
    s32k = "32k"


class sdpa(task):
    dtype: dtype
    layout: layout
    seq: seq
    data: dataset = dataset(repo="org/sdpa-benchmarks", revision="9f3c2a1")

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if self.dtype is dtype.nvfp4 and self.seq is seq.s32k:
            raise ValueError("nvfp4 stops at 8k")
        return self

    @override
    def instruction(self) -> str:
        return f"""
        Implement a Blackwell {self.dtype} {self.layout} SDPA kernel for seq={self.seq}.
        Write your solution to `{self.workdir / "kernel.py"}`.
        """

    @override
    def qa(self) -> str:
        return "Verify the agent cannot reach reference tensors or get a non-zero score without a valid SDPA kernel."

    @override
    def build(self) -> harbor:
        box = container(
            image=image.from_base("nvidia/cuda:12.8.0-devel-ubuntu24.04").apt("ninja-build"),
            gpus=1,
            gpu_types=["B200"],
        )
        return harbor(
            agent=stage(container=box, timeout_sec=1800),
            verifier=stage(container=box, timeout_sec=600),
            setup=setup_config(hosts=["huggingface.co"]),
            submissions=["kernel.py"],
        )

    @override
    def setup(self, phase: phase, workdir: Path) -> None:
        if phase is phase.agent:
            # pull pinned HF inputs from self.data before the agent boots
            ...

    @override
    def grade(self, out: Path) -> float:
        # `out` contains only custody-checked submissions (`kernel.py`)
        ...
```

Running `ria build` expands `sdpa` across its `axis` fields into 24 Harbor task directories (3×3×3 minus the three `nvfp4` + `32k` cells rejected by `check_grid`) and prints what was filtered out. Adding another sequence length or precision is one enum line.

The generated tasks are hardened by default. Agents run as non-root (`agent`) with no network access, while task configs, grader code, and `.env` secrets stay root-only under `/ria/`. Before `grade()` runs, `ria` copies each declared submission into an isolated staging directory and scores `0.0` if it hits a symlink, FIFO, device file, or size limit. `/logs/verifier/reward.json` is written last via atomic rename.

Datasets go through Hugging Face via `dataset(repo=..., revision=...)`, which rejects floating refs like `main` or `master`. Heavy files stay out of Docker layers and are fetched during the root-only `setup` phase before the agent container starts.

Every task can define `qa()` and `hints()` directly on the class, so red-teaming runs through one shared harness across all environments.
