# ria

`ria` compiles a declarative Python task family, defined over axes of variation, into standard Harbor RL task directories (`tasks/<id>/`).

Harbor stores each task as its own directory of disconnected files (`Dockerfile`, `task.toml`, `instruction.md`, `tests/test.sh`), a layout built for authoring tasks by hand. RL environments at scale are driven by axes of variation: you start from a base problem, expand it across typed axes into dozens or hundreds of tasks, and prune combinations that make no sense. Without a compiler, every environment ends up rewriting the same generator, setup, and hardening code.

An RL environment comes down to three things: instructions, the container environment (image, packages, files, datasets, and hardware), and the grader. `ria` keeps the whole environment spec in one `task.py` file and generates the Harbor directories and shared plumbing from it.

```bash
uv tool install harbor
uv add ria
```

A Blackwell SDPA kernel family (`nvfp4 = ...` uses the member name as its value):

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
from sdpa.grade import (
    benchmark_kernel_against_cublas_baseline,
    compile_kernel_in_isolated_subprocess,
    load_heldout_sdpa_reference_cases,
    reject_kernel_if_calling_torch_sdpa_or_flash_attn,
    stage_public_sdpa_benchmarks_into_workdir,
    verify_numerical_accuracy_within_dtype_tolerance,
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
    data: dataset = dataset(
        repo="org/sdpa-benchmarks",
        revision="9f3c2a1b4d5e6f708192a3b4c5d6e7f8091a2b3c",
    )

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
        base = image.from_base(
            "nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        ).apt("ninja-build")
        agent_box = container(
            image=base.claude_code().codex().antigravity().terminus_2(),
            gpus=1,
            gpu_types=["B200"],
        )
        verifier_box = container(image=base, gpus=1, gpu_types=["B200"])
        return harbor(
            agent=stage(container=agent_box, timeout_sec=1800),
            verifier=stage(container=verifier_box, timeout_sec=600),
            setup=setup_config(hosts=["huggingface.co", "*.hf.co"]),
            submissions=["kernel.py"],
        )

    @override
    def setup(self, phase: phase, workdir: Path) -> None:
        if phase is phase.agent:
            stage_public_sdpa_benchmarks_into_workdir(
                self.data, workdir, self.dtype, self.layout, self.seq
            )

    @override
    def grade(self, out: Path) -> float:
        kernel = compile_kernel_in_isolated_subprocess(out / "kernel.py")
        if reject_kernel_if_calling_torch_sdpa_or_flash_attn(kernel):
            return 0.0
        cases = load_heldout_sdpa_reference_cases(
            self.data, self.dtype, self.layout, self.seq
        )
        if not verify_numerical_accuracy_within_dtype_tolerance(
            kernel, cases, self.dtype
        ):
            return 0.0
        return benchmark_kernel_against_cublas_baseline(kernel, cases)
```

`ria build` expands `sdpa` across its `axis` fields into 24 Harbor directories (`tasks/nvfp4-mha-1k/`, etc.; 3×3×3 minus the three `nvfp4` + `32k` cells rejected by `check_grid`), so scaling any axis is adding one enum member.

Treat `task.py` as the review surface for the whole environment. Keep `grade()` short (roughly 10 to 20 lines) and push low-level mechanics into a sibling module like `grade.py`, without hiding the grading logic behind a single `return grade(out)` call. Import descriptive `snake_case` verb-phrase functions and compose them in story or pipeline style so every guard, anti-hack check, and scoring step is visible right in `task.py`. A reviewer who reads only `task.py` should walk away with a whiteboard-level model of how the environment works and how solutions are scored.

```bash
ria init sdpa                             # scaffold task, tests, and ria.toml
ria build sdpa/task.py                    # emit tasks/<id>/ and run harbor lint
ria test tasks/nvfp4-mha-1k               # run test/{pass,fail}/*.sh (expect 1.0 / 0.0)
ria run tasks/nvfp4-mha-1k -a codex       # run a task using a ria.toml preset (or pass --root DIR from outside the project)
ria run tasks/nvfp4-mha-1k -a codex --qa  # audit the built task for reward hacks
```

Generated tasks are hardened and fail closed by default. Setup (`[environment]`), agent, and verifier stages all default to `no-network`; bake agent CLIs at image build time with `.claude_code()`, `.codex()`, `.antigravity()`, and `.terminus_2()` (verified by pinned SHA-256 digests in a multi-stage fetch layer) instead of installing at runtime. Base, verifier, sidecar, and raw-Dockerfile images must be pinned by `@sha256:` digest, and `ria run` / `ria test` enforce the strict `ria` task contract unless explicitly opted out with `--dangerously-allow-unpinned-containers`, `--dangerously-allow-raw-dockerfile`, `--dangerously-allow-extra-toml`, `--dangerously-allow-vanilla-tasks`, or `--dangerously-allow-modal-compose`. Agents run as non-root (`agent`), verifiers run in a separate container, stage-scoped `sidecar(...)` services communicate over `127.0.0.1:<port>` with TCP readiness probing and tamper-proof `/sidecar/<name>/` artifact handoff into `out/sidecar/<name>/...`, and task code and configs stay root-only under `/ria/` without baking credentials into build contexts or image layers (verifier runtime secrets are passed through `verifier=stage(env=...)` and `[env]` in `ria.toml`). Before `grade(out)` runs, `ria` strips untrusted loader and Python env vars, sanitizes `PATH`, copies declared `submissions` and sidecar artifacts through pinned directory descriptors into an isolated root-owned directory (failing closed with `reward = 0.0` and `misbehavior = 1.0` on missing sidecar artifacts, symlinks, hardlinks, FIFOs, device files, or cap violations), and writes the reward file last by atomic rename.

`dataset(repo=..., revision=...)` requires a 40-character Hugging Face commit SHA and rejects branches and tags. Heavy files stay out of Docker layers and download during `setup()` using `setup_config(hosts=["huggingface.co", "*.hf.co"])` (Hugging Face LFS/Xet redirects serve blobs from `*.hf.co`). `ria run` and `ria test` discover `ria.toml` and `.env` strictly from `cwd` and its ancestors outside the task directory; pass `--root DIR` when invoking a task from outside your project tree.

`ria run --qa` gives an agent a read-only, secret-stripped copy of the built task alongside `task.qa()` so it can probe the task and grader for reward hacks. The scaffolded `[agent.agy]` preset uses consumer OAuth by default (`AGY_FORCE_OAUTH = "1"`; on macOS sign in once with `AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 agy` to write a portable token file, or switch the preset to `GEMINI_API_KEY` + `generativelanguage.googleapis.com`). See `CALL.md` in the repository for recorded architectural decisions.
