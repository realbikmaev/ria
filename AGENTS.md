# ria

opinionated, hardened typed Python package for generating vanilla Harbor (`0.27.0`) RL task directories (`tasks/<id>/`).

## conventions

- **minimalism / yagni**: only add fields, abstractions, and knobs immediately needed. no speculative flags or plumbing.
- **naming**:
  - lowercase names everywhere; no leading-underscore private-prefix theater (only where framework-mandated, e.g. Pydantic `PrivateAttr`), no `SCREAMING_CAPS` constants.
  - singular names for maintainer-facing internals (`test/`, `budget.py`, `sidecar`, `job/`); vanilla Harbor plurals for customer-facing output (`tasks/`, `tests/`, `solution/`, `task.toml`, `instruction.md`).
  - `phase` = runtime enum (`phase.agent`, `phase.verifier`); `stage` = Harbor config model (`agent=stage(...)`, `verifier=stage(...)`).
- **formatting & aesthetics**:
  - triple-quoted multiline strings only — never paren-concatenated multiline strings.
  - best-effort downward length-sorted fields and parameters so models scan cleanly — keep logically related fields colocated (no dogmatic scattering).
  - methods on classes and CLI commands follow logical execution/lifecycle order (e.g. `init` → `build` → `run` → `test` → `setup` → `grade`).
- **dependencies**:
  - `ria` itself must have zero `harbor` or `modal` dependencies in `pyproject.toml` so container installs stay small.
  - add dependencies only via `uv add <pkg>` (never hand-edit dependencies in `pyproject.toml`).
- **tests**:
  - use Blackwell SDPA kernel examples (`nvfp4`/`fp8`/`bf16`, `mha`/`gqa`/`mqa`, `1k`/`8k`/`32k`), never SP.
- **workflow**:
  - roadmap lives in local `PLAN.md` (gitignored, never `TODO.md`).
  - `just tidy` (`ruff format`, `ruff check`, `ty check`, `basedpyright`, `pytest`) must pass 100% before every commit.
