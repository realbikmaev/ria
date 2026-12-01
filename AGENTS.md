# ria

`ria` is a typed Python compiler that turns a declarative `task` family, defined over axes of variation, into hardened standard Harbor (`0.27.0`) RL task directories (`tasks/<id>/`).

## architecture

Everything in `ria/` falls into four layers: authoring models, grid expansion and codegen, container runtime, and host CLI workflows.

Authoring API (re-exported from `ria/__init__.py`):

- `ria/axis.py`: `axis`, a `StrEnum` base where `member = ...` uses the member name as its slug and rejects invalid Harbor task-id characters.
- `ria/dataset.py`: `dataset(repo, revision)`, a pinned Hugging Face reference requiring a full 40-character lowercase hex commit SHA.
- `ria/container.py`: `image` fluent Dockerfile builder (`from_base`, `apt`, `uv`, `run`, `env`, `copy`) and raw `from_dockerfile` validator requiring `@sha256:<digest>` on every external `FROM` and `COPY --from=` ref, and `container` hardware/resource spec (`cpus`, `memory_mb`, `gpus`, `gpu_types`, `storage_mb`, `venv`).
- `ria/harbor.py`: `harbor`, `stage` (`agent`, `verifier`, with non-root user and safe workdir validation), `setup_config` (setup-time timeout and allowed hosts; verifier runtime secrets belong in `verifier=stage(env=...)` rather than persisted `.env` files), and `submission` custody limits (bytes, file count, depth).
- `ria/task.py`: `task` base Pydantic model (`instruction`, `hints`, `qa`, `build`, `setup`, `grade`, `rng`, `workdir`) and `phase` runtime enum (`phase.agent`, `phase.verifier`).

Expansion and codegen:

- `ria/generator.py`: cartesian expansion across declared `axis` fields in declaration order, filtering invalid combinations via Pydantic validators or pruners and recording rejection counts.
- `ria/codegen.py`: loads a target `task` file or `module:class`, enforces `@sha256:` digest pinning on agent, verifier, sidecar, and raw-Dockerfile images by default (`--allow-unpinned` to opt out), bundles `ria` with root `pyproject.toml`, `uv.lock`, and `install.py` (`uv sync --inexact --frozen --no-install-project --no-dev`) using a digest-pinned `uv` image, copies the task package into the build context, writes `Dockerfile`, `task.toml`, `instruction.md`, optional materialized `environment/ria/qa_notes.txt`, `tests/test.sh` (which strips loader/Python env vars and sanitizes `PATH` before executing `ria`), optional sidecar `docker-compose.yaml` and `solution/solve.sh`, applies `--set` overrides, and runs `harbor lint`.
- `ria/toml.py`: zero-dependency TOML and YAML serializers used by `codegen.py`.
- `ria/fs.py`: stdlib-only leaf module for `dir_fd`-pinned, descriptor-safe file and tree copying (`O_DIRECTORY | O_NOFOLLOW` / `O_NOFOLLOW | O_NONBLOCK`, refusing symlinks, hardlinks, special files, and depth/file/dir/byte cap breaches), `.env` parsing, `task.toml` / `task_id` loading, and executable writes shared by `codegen.py`, `runtime.py`, `qa.py`, `run.py`, `init.py`, and `slop.py`.

Container runtime (executes inside generated Docker/Modal containers):

- `ria/runtime.py`: `run_setup` runs as root from the container healthcheck (`phase.agent`) before the agent boots and from `tests/test.sh` (`phase.verifier`) before grading, using per-phase setup markers (`/ria/.setup.agent` and `/ria/.setup.verifier`), validating non-root UIDs and safe agent workdirs, and preserving read-only `--qa` mirrors during `chown_tree`. `run_grade` strips `LD_*`, `PYTHON*`, `BASH_ENV`, `ENV`, `CDPATH`, `IFS`, `TMPDIR`, `TEMP`, and `TMP`, sets `PYTHONSAFEPATH=1` and `PYTHONNOUSERSITE=1`, drops non-root or world-writable `PATH` entries, copies declared `submissions` through pinned directory descriptors into an isolated root-owned staging directory (rejecting symlinks, hardlinks, FIFOs, device files, or oversized trees with `{"reward": 0.0, "misbehavior": 1.0}` in `/logs/verifier/reward.json` and the reason in `/logs/verifier/misbehavior.txt`), runs `task.grade(out)`, and writes `reward.json` last by atomic rename.

Host CLI and workflows:

- `ria/ria.py`: Cyclopts CLI in lifecycle order (`init`, `build`, `run`, `test`, `setup`, `grade`).
- `ria/init.py`: scaffolds a flat task project (`<pkg>/task.py` with a digest-pinned base image, `<pkg>/test/{pass,fail}/`, `ria.toml`, `pyproject.toml`, `.gitignore`).
- `ria/run.py`: discovers `ria.toml` from `cwd` or strictly above `task_dir` (never inside a task), passes only an allowlisted host runtime/backend env plus explicit `ria.toml` `[env]` and preset `env` entries to `harbor`, blocks host loader/control env vars and unapproved Compose env interpolation, wraps `harbor run` (Docker, Modal, etc.) into `./job/<id>-<timestamp>/`, and runs `ria test` concurrently across `test/{pass,fail}/*.sh` via `harbor run -a oracle` (`-j`, default `4`; `pass/` must score `1.0` and `fail/` must score `0.0` with zero trial exceptions).
- `ria/qa.py`: stages a white-box `--qa` copy of a built task without executing built-task Python, copying the source once via `dir_fd`-pinned tree copy with depth/file/dir/byte caps (refusing symlinks, hardlinks, and special files), then mirroring from the private staged copy while stripping any `.env` files and `COPY ria/.env /ria/.env` directives, failing closed if any `.env` secret literal appears in the snapshot, mounting the mirror read-only at `/home/agent/task/`, injecting materialized `qa_notes.txt` into the prompt, and collecting `/home/agent/qa/` into `./job/`.

Repo checks and tests:

- `ria/slop.py`: AST, token, and `pyproject.toml` convention linter (`uv run python -m ria.slop`), wired into `just tidy`.
- `test/`: unit tests (`test_*.py`) plus live Docker and Harbor e2e tests (`test_docker_e2e.py`, marked `docker`) exercising `test/pass/pass.sh` and 11 exploit probes in `test/fail/*.sh`.

## writing environments

An RL environment comes down to three parts: instructions, the container environment (image, packages, files, datasets, and hardware), and grading. `task.py` is the review surface for external contributors and reviewers. Reading `task.py` alone should give a complete whiteboard model of the task family and how it grades.

Keep `def grade(self, out: Path) -> float` around 10 to 20 lines. Trivial graders can stay inline; once grading has real mechanics, move the implementation details into a sibling `grade.py` module and import several descriptive `snake_case` verb-phrase functions into `task.py`. Never hide the grader behind a single opaque `return grade(out)` wrapper. Compose the top-level flow in story or Elm-style pipeline form (as documented in `~/yaitso/AGENTS.md` and the `code-style` skill) so every guard, anti-hack check, edge case, and scoring transition reads like executable pseudocode.

## conventions

Minimalism and YAGNI: only add fields and knobs needed right now. Do not add speculative flags or plumbing.

Code style:

- Write story-shaped or pipelined orchestration code with descriptive `snake_case` verb phrases; keep terse names for leaf functions only.
- Write no agent code comments; rename or restructure until the code explains itself.
- Use lowercase names everywhere (classes, functions, variables, module constants). No leading-underscore private names except where a framework requires them (Pydantic `PrivateAttr`), no `SCREAMING_CAPS`, no `# type: ignore` or `# noqa` comments, and no `from __future__ import ...`. All of these are checked by `ria.slop`.
- Use singular names for maintainer-facing internals (`test/`, `job/`, `sidecar`) and standard Harbor plurals for generated output (`tasks/`, `tests/`, `solution/`, `task.toml`, `instruction.md`).
- Keep `phase` (`phase.agent`, `phase.verifier`) distinct from `stage` (`agent=stage(...)`, `verifier=stage(...)`).
- Use triple-quoted multiline strings only, never adjacent implicit string concatenation or `+` on string literals (checked by `ria.slop`).
- Sort fields and parameters roughly shortest-to-longest while keeping logically related fields together.
- Order class methods and CLI commands by lifecycle (`init`, `build`, `run`, `test`, `setup`, `grade`).

Dependencies and tests:

- `ria` itself must have zero `harbor` or `modal` dependencies in `pyproject.toml` so container installs stay small (checked by `ria.slop`).
- Add dependencies only with `uv add <pkg>`, never by editing `pyproject.toml` by hand.
- Use Blackwell SDPA kernel examples (`nvfp4`/`fp8`/`bf16`, `mha`/`gqa`/`mqa`, `1k`/`8k`/`32k`) in tests and docs, never SP (checked by `ria.slop`).

## workflow

- `just tidy`: runs `ruff format`, `ruff check --fix`, `ria.slop`, `ty check`, `basedpyright`, and unit `pytest`. Must pass 100% before every commit.
- `just e2e`: runs live Docker and Harbor integration tests (`uv run pytest -m docker -v`).
- `just install`: editable-installs `ria` via `uv tool`.
- Fix and land all real QA and security-scan findings directly in the codebase (with regression tests and `just tidy` green) without pausing to ask whether to fix them.
- Keep the local roadmap in gitignored `PLAN.md`, never `TODO.md` (checked by `ria.slop`).
- Harbor `0.27.0` requires every value in `/logs/verifier/reward.json` to be a finite number; never write string fields into `reward.json` (write human-readable reasons to `/logs/verifier/misbehavior.txt` and stderr instead).
