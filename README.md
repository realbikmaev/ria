# ria

`ria` compiles a typed Python task class into standard Harbor (`0.27.0`) RL task directories (`tasks/<id>/`) that run with plain `harbor run` and `harbor lint`.

Most Harbor task families start as one hand-written task and turn into dozens of copy-pasted directories. Once you have more than a handful, the Dockerfiles drift, someone leaves root or network access on during rollout, datasets sit unpinned on `main`, and every author writes a different red-teaming script to check for reward hacks.

Requires Python 3.12+ and the `harbor` (`0.27.0`) CLI:

```bash
uv add ria
```

Here is a Blackwell SDPA kernel family written in `ria` (using `variant = ...` on `axis` subclasses so each member's string value defaults to its name):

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

Running `ria build` expands `sdpa` across its `axis` fields in declaration order (`tasks/nvfp4-mha-1k/`, etc.) into 24 Harbor task directories (3×3×3 minus the three `nvfp4` + `32k` cells rejected by `check_grid`), prints what was filtered out, and runs `harbor lint` on the generated tasks. Adding another sequence length or precision is one enum line.

## CLI

```bash
ria init sdpa                                  # scaffold sdpa/task.py, sdpa/test/{pass,fail}/, ria.toml
ria build sdpa/task.py                         # expand axes into tasks/<id>/ and run harbor lint
ria test tasks/nvfp4-mha-1k -j 4               # run sdpa/test/{pass,fail}/*.sh concurrently via harbor oracle
ria run tasks/nvfp4-mha-1k -a codex -e docker  # run a task with a ria.toml preset into ./job/
ria run tasks/nvfp4-mha-1k -a codex --qa       # white-box qa audit, collecting /home/agent/qa/
```

`ria setup` and `ria grade` are container-side entrypoints wired into each generated task's `task.toml` healthcheck and `tests/test.sh`.

### Agent presets (`ria.toml`)

`ria init` writes a `ria.toml` at the project root with presets for `codex`, `claude`, and `deepseek` (Harbor's built-in `oracle` and `nop` agents work without a preset):

```toml
[agent.codex]
agent = "codex"
model = "openai/gpt-6.2-sol"
effort = "max"
allow_hosts = ["chatgpt.com", "auth.openai.com", "api.openai.com"]
kwargs = { version = "0.172.0", disable_web_search = true }
```

Preset `env` values expand `${VAR}` from `.env` or the host environment. `ria run` wraps `harbor run` (passing `-e` for the backend, such as `docker` or `modal`) and writes results to `./job/<task-id>-<timestamp>/`.

### Regression suite (`ria test`)

Put valid solutions in `<pkg>/test/pass/*.sh` and exploit or failure cases in `<pkg>/test/fail/*.sh`. `ria test` stages each script as `solution/solve.sh` and runs `harbor run -a oracle` concurrently (`--jobs` / `-j`, default `4`). Scripts under `pass/` must finish cleanly with reward `1.0`; scripts under `fail/` must finish cleanly with reward `0.0`.

### White-box QA (`ria run --qa`)

`ria run --qa` runs an agent against a staged copy of a built task to hunt for grader bugs and unintended shortcut passes. Inside the container, the agent gets a read-only copy of the full task directory (minus `.env` secrets) at `/home/agent/task/`, read-only venvs, and an audit prompt built with any optional `task.qa()` notes. The agent tests candidate submissions live in the sandbox, writes `qa/qa.md` and standalone `qa/*.sh` reproduction scripts, and leaves its strongest false-positive submission in `/home/agent` for the real verifier to grade. Harbor collects `/home/agent/qa/` into the trial's `artifacts/` directory under `./job/`.

## Hardening defaults

Generated tasks lock down common container and grader loopholes by default:

- Agents run as non-root (`agent`, workdir `/home/agent`) under `network_mode = "no-network"`; at run time, `ria.toml` presets open only the specific API hosts the agent CLI needs via `--allow-agent-host`. Verifiers run in a separate Harbor container (`environment_mode = "separate"`).
- Root-only setup runs inside the container healthcheck (`ria setup --phase agent`) before the agent executes, and again for the verifier (`ria setup --phase verifier`) before grading. Task source, config JSON, and setup `.env` stay under root-only `/ria/` (`0700`/`0600`).
- Before calling `grade(out)`, `ria` stages declared `submissions` (relative paths or directories under the workdir, with configurable byte, file, and depth limits via `submission(...)`) into an isolated root-owned directory. Symlinks, hardlinks, FIFOs, device files, or oversized trees never reach the grader; `ria` writes `{"reward": 0.0, "misbehavior": 1.0}` to `reward.json` and records the reason in `misbehavior.txt`.
- During verification, `ria` strips `LD_*` and `PYTHON*` environment variables, sets `PYTHONSAFEPATH=1` and `PYTHONNOUSERSITE=1`, drops non-root or world-writable `PATH` entries, clears any pre-existing `/logs/verifier/reward.json`, and writes the final reward file last via atomic rename.

## Datasets

Datasets go through Hugging Face via `dataset(repo=..., revision=...)`, which rejects floating refs like `main` or `master`. Heavy files stay out of Docker layers and are fetched during `setup()` using the hosts allowlisted in `setup_config(hosts=[...])`.

## Development

```bash
just tidy  # ruff format/check, ria.slop conventions check, ty, basedpyright, unit pytest
just e2e   # live Docker + Harbor end-to-end and hardening regression suite
```
