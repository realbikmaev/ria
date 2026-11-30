# ria

`ria` compiles a typed Python task class into standard Harbor (`0.27.0`) RL task directories (`tasks/<id>/`) that run with `harbor run` and `harbor lint`.

Harbor task families usually start as one hand-written task and turn into dozens of copy-pasted directories. Dockerfiles drift, someone leaves root or network access on during rollout, datasets sit unpinned on `main`, and every author writes a separate script to check for reward hacks.

Requires Python 3.12+ and `harbor` (`0.27.0`):

```bash
uv add ria
```

A Blackwell SDPA kernel family (`variant = ...` defaults an `axis` member's value to its name):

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
            # pull pinned HF inputs from self.data into workdir
            ...

    @override
    def grade(self, out: Path) -> float:
        # `out` contains staged copies of declared submissions (`kernel.py`)
        ...
```

`ria build` expands `sdpa` across its `axis` fields in declaration order (`tasks/nvfp4-mha-1k/`, etc.) into 24 Harbor directories (3×3×3 minus the three `nvfp4` + `32k` cells rejected by `check_grid`) and runs `harbor lint`.

## Usage

```bash
ria init sdpa                                  # scaffold sdpa/task.py, sdpa/test/{pass,fail}/, ria.toml
ria build sdpa/task.py                         # emit tasks/<id>/ and run harbor lint
ria test tasks/nvfp4-mha-1k -j 4               # run pass/fail scripts concurrently via harbor oracle
ria run tasks/nvfp4-mha-1k -a codex -e docker  # run a task with a ria.toml preset into ./job/
ria run tasks/nvfp4-mha-1k -a codex --qa       # white-box QA run, collecting /home/agent/qa/
```

`ria init` writes a `ria.toml` with `codex`, `claude`, and `deepseek` presets (`oracle` and `nop` work without a preset):

```toml
[agent.codex]
agent = "codex"
model = "openai/gpt-6.2-sol"
effort = "max"
allow_hosts = ["chatgpt.com", "auth.openai.com", "api.openai.com"]
kwargs = { version = "0.172.0", disable_web_search = true }
```

Preset `env` entries expand `${VAR}` from `.env` or the host environment. `ria run` wraps `harbor run` (with `-e docker`, `-e modal`, etc.) and writes outputs to `./job/<task-id>-<timestamp>/`.

`ria test` stages each script in `<pkg>/test/pass/*.sh` and `<pkg>/test/fail/*.sh` as `solution/solve.sh` and runs `harbor run -a oracle` in parallel (`-j`, default `4`). `pass/` scripts must score `1.0` and `fail/` scripts must score `0.0`, both without trial exceptions.

`ria run --qa` gives an agent a read-only copy of the built task at `/home/agent/task/` (with `.env` stripped) plus any notes from `task.qa()`. The agent probes the grader inside the container, saves `qa/qa.md` and `qa/*.sh` repros, and leaves its best false-positive submission in `/home/agent` for the real verifier. Harbor pulls `/home/agent/qa/` into `./job/`.

## Hardening

- Agents run as non-root (`agent`, `/home/agent`) under `network_mode = "no-network"`. `ria.toml` presets open only the agent's API hosts via `--allow-agent-host`. Verifiers run in `environment_mode = "separate"`.
- Root setup runs via the container healthcheck (`ria setup --phase agent`) before the agent starts and via `tests/test.sh` (`ria setup --phase verifier`) before grading. Task code, config JSON, and `.env` stay under root-only `/ria/` (`0700`/`0600`).
- Before `grade(out)`, `ria` copies declared `submissions` into an isolated root-owned staging directory (limits configurable via `submission(...)`). Symlinks, hardlinks, FIFOs, device files, or oversized trees never reach the grader; `ria` writes `{"reward": 0.0, "misbehavior": 1.0}` to `reward.json` and logs the reason in `misbehavior.txt`.
- During grading, `ria` strips `LD_*` and `PYTHON*` env vars, sets `PYTHONSAFEPATH=1` and `PYTHONNOUSERSITE=1`, drops non-root or world-writable `PATH` entries, clears any existing `/logs/verifier/reward.json`, and writes the final reward file last by atomic rename.

## Datasets

`dataset(repo=..., revision=...)` pulls from Hugging Face and rejects floating refs (`main`, `master`). Fetch heavy files during `setup()` using `setup_config(hosts=[...])` so they stay out of Docker layers.

## Development

```bash
just tidy  # ruff, ria.slop, ty, basedpyright, pytest
just e2e   # live Docker + Harbor suite
```
