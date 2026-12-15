# ria

`ria` is a typed Python compiler that turns a declarative `task` family, defined over axes of variation, into hardened standard Harbor (`0.27.0`) RL task directories (`tasks/<id>/`).

## architecture

Everything in `ria/` falls into four layers: authoring models, grid expansion and codegen, container runtime, and host CLI workflows.

Authoring API (re-exported from `ria/__init__.py`):

- `ria/axis.py`: `axis`, a `StrEnum` base where `member = ...` uses the member name as its slug and rejects invalid Harbor task-id characters.
- `ria/dataset.py`: `dataset(repo, revision)`, a pinned Hugging Face reference requiring a full 40-character lowercase hex commit SHA.
- `ria/container.py`: `image` fluent Dockerfile builder (`from_base`, `apt`, `run`, `env`, `copy`, plus zero-arg native agent CLI builders `claude_code`, `codex`, `antigravity`, `terminus_2`) and raw `from_dockerfile` validator requiring `@sha256:<digest>` on every external `# syntax=`, `FROM`, `COPY`/`ADD --from=`, and `RUN --mount=from=` ref (handling BOM, `# escape=`, `ONBUILD`, and BuildKit heredocs); `container` hardware/resource spec (`cpus`, `memory_mb`, `gpus`, `gpu_types`, `storage_mb`, `venv`, `env`); and `sidecar` Compose service model (`image`, `cpus`, `gpus`, `memory_mb`, `gpu_types`, strict non-bool `ports` excluding Harbor's `12345`, `command`, `env`, and `/sidecar/<name>/` `artifacts`).
- `ria/agent.py`: reviewed lock table of pinned native CLI versions and per-target SHA-256 digests (`claude-code`, `codex`, `antigravity-cli`, `terminus-2`), multi-stage `AS ria_agents` fetch layer with pre-extraction `sha256sum -c`, consolidated runtime apt layer, and post-user `$HOME/.local/bin/agy` symlink setup.
- `ria/harbor.py`: `harbor`, `stage` (`agent`, `verifier`, with `sidecars: dict[str, sidecar]`, non-root user/group, `verifier.user == "root"`, safe workdir, global-only host/CIDR allowlist validation, disjoint stage ports, and `/sidecar/<name>/` artifact rules), `setup_config` (setup-time timeout and allowed hosts; verifier runtime secrets belong in `verifier=stage(env=...)` rather than persisted `.env` files), positive `extra_toml` path allowlist (`validate_extra_toml`), and `submission` custody limits (bytes, file count, depth).
- `ria/task.py`: `task` base Pydantic model (`instruction`, `hints`, `qa`, `build`, `setup`, `grade`, `rng`, `workdir`) and `phase` runtime enum (`phase.agent`, `phase.verifier`).

Expansion and codegen:

- `ria/generator.py`: cartesian expansion across declared `axis` fields in declaration order, filtering invalid combinations via Pydantic validators or pruners and recording rejection counts.
- `ria/codegen.py`: loads a target `task` file or `module:class` without mutating `sys.path` for untrusted parent directories, refuses raw `from_dockerfile` images unless `--dangerously-allow-raw-dockerfile` is passed (and appends `USER root` + `/ria` and `/tests/test.sh` hardening layers when opted in), refuses non-empty `harbor.extra_toml` unless `--dangerously-allow-extra-toml` is passed (emitting a loud stderr warning while still enforcing the positive `validate_extra_toml` allowlist), enforces `@sha256:` digest pinning on agent, verifier, sidecar, and raw-Dockerfile images by default (`--dangerously-allow-unpinned-containers` to opt out), bundles `ria` with root `pyproject.toml`, `uv.lock`, and `install.py` (`uv sync --inexact --frozen --no-install-project --no-dev`) using a digest-pinned `uv` image, copies the task package into the build context (excluding `.env*`, `solve.sh`, and `test/`), writes `Dockerfile`, `task.toml` (with `[environment]` and `[verifier.environment]` defaulting to `no-network`, `[metadata.ria].agents` for DSL images, and `[[artifacts]]` with `service` for agent sidecar artifacts), `instruction.md`, optional materialized `environment/ria/qa_notes.txt`, `0o700` `tests/test.sh` (`#!/bin/bash -p`, `builtin cd /`, function/env scrubbing, and `PATH` sanitization), per-stage `docker-compose.yaml` (never emitting `ports:` or `expose:`, building custom sidecars from isolated `sidecar/<name>/` contexts without `/ria`), `tests/Dockerfile` whenever verifier containers differ or either stage declares sidecars, optional `solution/solve.sh`, persists `--set` Harbor overrides in `<id>.json`, and runs `harbor lint`.
- `ria/compose.py`: shared strict Compose YAML/JSON AST parser (rejecting anchors, aliases, merge keys, custom tags, duplicate keys, and escaping build paths) shared by `run.py`, `qa.py`, and `validate.py`.
- `ria/toml.py`: zero-dependency TOML and YAML serializers used by `codegen.py` and `qa.py`.
- `ria/fs.py`: stdlib-only leaf module for source- and destination-`dir_fd`-pinned, descriptor-safe file and tree copying (`O_DIRECTORY | O_NOFOLLOW` / `O_NOFOLLOW | O_NONBLOCK`, lazy `os.scandir` with entry/depth/file/dir/byte caps, refusing symlinks, hardlinks, and special files), `.env` parsing, `task.toml` / `task_id` loading, and executable writes shared by `codegen.py`, `runtime.py`, `qa.py`, `run.py`, `init.py`, `validate.py`, and `slop.py`.

Container runtime (executes inside generated Docker/Modal containers):

- `ria/runtime.py`: `run_setup` runs as root from the container healthcheck (`phase.agent`) before the agent boots and from `tests/test.sh` (`phase.verifier`, at `cwd=/`) before grading, enforcing root-owned `0700`/`0600` non-symlink custody on `/ria` and task configs when `euid == 0`, using per-phase setup markers (`/ria/.setup.agent` and `/ria/.setup.verifier`), validating non-root UIDs and GIDs (including live supplementary gid `0`) and symlink-free workdirs, TCP-probing `127.0.0.1:<port>` for every active-stage sidecar port under one monotonic phase-timeout deadline before `task.setup(...)`, preserving read-only `--qa` mirrors during `chown_tree`, and holding `fcntl.flock` on `/ria` during live container `phase.agent` setup to idempotently wipe `/ria/src`, `/ria/<task_id>.json`, and residual `/ria/runtime` on both initial and marker-hit retry calls (failing closed on unexpected entries; invariant: no root-only secret may remain in the live agent container after `setup(phase.agent)`, because hidden data belongs only in the `separate` verifier stage). `run_grade` runs at `cwd=/`, enforces `/ria` custody, strips untrusted loader, interpreter, shell, TLS, git, and uv env vars (`LD_*`, `PYTHON*`, `BASH_FUNC_*`, `BASH_ENV`, `ENV`, `CDPATH`, `IFS`, `TMPDIR`, `TEMP`, `TMP`, `SHELLOPTS`, `BASHOPTS`, `PS4`, `SSL_CERT_*`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `NODE_OPTIONS`, `PERL5OPT`, `RUBYOPT`, `GIT_*`, `UV_*`, `VIRTUAL_ENV`, etc.), sets `PYTHONSAFEPATH=1` and `PYTHONNOUSERSITE=1`, scrubs untrusted `sys.path` and `PATH` entries (falling back to safe default `PATH`), copies declared `submissions` from `agent.workdir` and declared `agent.sidecars[*].artifacts` from `/sidecar/<name>/...` into `out/sidecar/<name>/...` through pinned directory descriptors into an isolated root-owned staging directory (failing closed with `{"reward": 0.0, "misbehavior": 1.0}` in `/logs/verifier/reward.json` and escaped bounded diagnostics in `/logs/verifier/misbehavior.txt` on missing sidecar artifacts, symlinks, hardlinks, FIFOs, device files, or cap violations), runs `task.grade(out)`, and writes `reward.json` last by atomic rename.

Host CLI and workflows:

- `ria/ria.py`: Cyclopts CLI in lifecycle order (`init`, `build`, `run`, `test`, `setup`, `grade`) with canonical scary opt-out flags (`--dangerously-allow-unpinned-containers`, `--dangerously-allow-raw-dockerfile`, `--dangerously-allow-extra-toml`, `--dangerously-allow-vanilla-tasks`, `--dangerously-allow-modal-compose`, all `negative=""`).
- `ria/init.py`: scaffolds a flat task project (`<pkg>/task.py` splitting `agent_box` with all four baked agent CLIs and `verifier_box` over the same digest-pinned base, `<pkg>/test/{pass,fail}/`, `ria.toml` subscription-first presets `codex`, `claude`, `agy` with consumer OAuth, and `deepseek`, `pyproject.toml`, `.gitignore`) while refusing to follow existing or dangling symlinks.
- `ria/validate.py`: fail-closed `ria run` / `ria test` contract validator (`collect_strict_task_violations`, `validate_task_hard_invariants`, `emit_vanilla_warning_banner`) enforcing closed positive key allowlists across strict `task.toml` (root, `[metadata.ria]`, `[agent]`, `[environment]`, `[environment.healthcheck]`, `[verifier]`, `[verifier.environment]`, and `[[artifacts]]`), exact canonical `[environment.healthcheck]` and `tests/test.sh`, descriptor-pinned bundle structure (including `tests/Dockerfile` whenever agent/verifier Compose exists), and vanilla-mode hard invariants (including non-separate verifier env bans, agent-provider/endpoint/proxy env bans in `[environment].env` and `environment/Dockerfile`, unconditional bans on non-empty `mcp_servers` and all placements outside `[environment]`/`[verifier.environment]`, and orthogonal `@sha256:` pinning).
- `ria/agy_oauth.py`: real typed Harbor consumer-OAuth adapter module (`ria_agy_oauth:AntigravityOAuthCli`, zero top-level `harbor` import so `ria` stays harbor-free until Harbor loads it via `--agent-import-path`), staged with scrubbed upload/run environment and symlink-safe token custody.
- `ria/run.py`: discovers `ria.toml` from owned, non-shared-group-writable directories at `cwd` or explicit `--root DIR` (never `task_dir.parent` or inside a task), rejects built-in preset shadowing, arbitrary agent/backend import paths (with an explicit internal exception only for `ria`'s own `ria_agy_oauth` adapter), and restricted agent `--ak` kwargs, enforces closed per-agent positive allowlists on `preset.agent`, `preset.kwargs`, and `[agent.<preset>].env` in strict mode, enforces `https://`-only hostname-only `getaddrinfo`-checked inference endpoint validation with value-based detection across `[agent.<preset>].env` and `[env]`, runs baked-agent and offline `antigravity-cli` preflight checks, passes only an allowlisted host runtime/backend env plus explicit `ria.toml` `[env]` (scoped to task-referenced keys) and preset `env` entries to `harbor` (in an isolated private `cwd`), blocks host loader/control/TLS env vars, enforces strict `ria` validation by default (or `--dangerously-allow-vanilla-tasks` with a loud stderr violation banner, never combined with `--qa`), validates Compose files through a closed positive allowlist with canonical JSON staging, rejects Compose tasks on `-e modal` unless `--dangerously-allow-modal-compose` is passed (with a loud stderr warning), wraps `harbor run` into `./job/<id>-<timestamp>/`, and runs `ria test` concurrently across descriptor-pinned `test/{pass,fail}/*.sh` via `harbor run -a oracle` (`-j`, default `4`; `pass/` must score `1.0` and `fail/` must score `0.0` with zero trial exceptions).
- `ria/qa.py`: stages a white-box `--qa` copy of a built task without executing built-task Python, rejecting symlinked destinations/ancestors and copying once via `dir_fd`-pinned tree copy with caps, then mirroring from the private staged copy while stripping `.env*` files/dirs and `COPY` directives, redacting literal secrets from `task.toml`, Compose manifests, and verifier `Dockerfile` `ENV` directives (including `sidecar/<name>/` and custom Compose build targets), failing closed via a capped linear-time Aho-Corasick scan if any secret literal remains, mounting the mirror read-only under `USER root` at `/home/agent/task/`, injecting materialized `qa_notes.txt` into the prompt, and collecting `/home/agent/qa/` into `./job/`.

Repo checks and tests:

- `ria/slop.py`: AST, token, and `pyproject.toml` convention linter (`uv run python -m ria.slop`), wired into `just tidy`.
- `CALL.md`: recorded architectural rulings for Calls 1–9 (`sidecars`, airgapped setup + 4 baked agent CLIs, fail-closed runner contract, `cwd`-anchored root discovery, closed Compose allowlist, live agent `/ria` bundle wipe, `https://`-only hostname-only endpoint policy, unconditional `mcp_servers` ban, and unsafe upstream Harbor handling).
- `test/`: unit tests (`test_*.py`, including `test_security_regressions.py`) plus live Docker and Harbor e2e tests (`test_docker_e2e.py`, marked `docker`) exercising baked offline agents, Compose sidecars, `test/pass/pass.sh`, and exploit probes in `test/fail/*.sh`.

## writing environments

An RL environment comes down to three parts: instructions, the container environment (image, packages, files, datasets, and hardware), and grading. `task.py` is the review surface for external contributors and reviewers. Reading `task.py` alone should give a complete whiteboard model of the task family and how it grades.

Keep `def grade(self, out: Path) -> float` around 10 to 20 lines. Trivial graders can stay inline; once grading has real mechanics, move the implementation details into a sibling `grade.py` module and import several descriptive `snake_case` verb-phrase functions into `task.py`. Never hide the grader behind a single opaque `return grade(out)` wrapper. Compose the top-level flow in story or Elm-style pipeline form (as documented in `~/yaitso/AGENTS.md` and the `code-style` skill) so every guard, anti-hack check, edge case, and scoring transition reads like executable pseudocode.

## conventions

Minimalism and YAGNI: only add fields and knobs needed right now. Do not add speculative flags or plumbing.

Upstream Harbor boundaries (Call 9): when Harbor `0.27.0` defaults or behaviors are unsafe (for example, `modal.py:349-354` collapsing passwd-absent `int` `user` in `su` to `uid=0(root)`, post-agent egress reopen, or top-level artifact symlink dereference as `root`), `ria` cannot fix Harbor directly; loudly reject the unsafe surface, narrow to the safe subset where possible (such as requiring a named non-root POSIX username for `agent.user`), and log the upstream bug in `CALL.md`.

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
- Use Blackwell SDPA kernel examples (`nvfp4`/`fp8`/`bf16`, `mha`/`gqa`/`mqa`, `1k`/`8k`/`32k`) in tests and docs.

## workflow

- `just tidy`: runs `ruff format`, `ruff check --fix`, `ria.slop`, `ty check`, `basedpyright`, and unit `pytest`. Must pass 100% before every commit.
- `just bump-agents`: fetches latest release versions and SHA-256 digests for `claude-code`, `codex`, and `antigravity-cli` into `ria/agent.py` (pass `--check` for dry-run).
- `just e2e`: runs live Docker and Harbor integration tests (`uv run pytest -m docker -v`).
- `just install`: editable-installs `ria` via `uv tool`.
- Fix and land all real QA and security-scan findings directly in the codebase (with regression tests and `just tidy` green) without pausing to ask whether to fix them.
- Keep the local roadmap in gitignored `PLAN.md`, never `TODO.md` (checked by `ria.slop`).
- Harbor `0.27.0` requires every value in `/logs/verifier/reward.json` to be a finite number; never write string fields into `reward.json` (write human-readable reasons to `/logs/verifier/misbehavior.txt` and stderr instead).
