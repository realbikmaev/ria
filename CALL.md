# Architectural Calls (`ria`)

3/3 unanimous council rulings (`clone_fable` Opus 5.5 high, `clone_astra` GPT-6.2-Astra xhigh, `clone_carbon` Gemini 4 Carbon high; converged across 4 rounds against Harbor `0.27.0`, `~/deepshit`, and `~/ria@10bdbb97`). Review any **Overrule lever** below to change course after the sprint.

---

## Call 1 — Sidecars and Per-Container Lifecycle (`#5/#6`)

**Question and owner direction.** Support multiple sidecars with explicit per-sidecar lifecycle (`agent`, `verifier`, `both`) while staying secure by default. Owner asked for plural `sidecars` with a phase property, wondered whether a heavy sidecar (such as vLLM) can spawn once at setup and live across agent and verifier phases, and asked whether `ria` needs Harbor Docker Compose.

### 3/3 ruling
- **Lifecycle boundary.** Keep Harbor Docker Compose so generated `tasks/<id>/` stays a standard Harbor task directory that labs ingest without `ria`. Keep `[verifier].environment_mode = "separate"` unconditional in `ria build` (no `shared` mode flag, no host-spawned sidecars in `ria run`).
  - Inside Compose, running a sidecar in both phases creates two isolated container instances (`environment/docker-compose.yaml` and `tests/docker-compose.yaml`), with tamper-proof handoff through sidecar artifacts.
  - A single persistent warm server across phases or trials (such as vLLM without reloading weights) runs as an external service outside Compose via `stage(hosts=[...], env={...})`.
- **Authoring API (`ria/harbor.py`, `ria/container.py`, re-exported in `ria/__init__.py`).**
  - Hard-cut delete `harbor.sidecar`, `container.ports`, and `container.command` with zero migration shims.
  - Attach `sidecars: dict[str, sidecar] = Field(default_factory=dict)` to `stage`. Passing the same dict or `sidecar` object to both `agent` and `verifier` expresses symmetric reuse; passing distinct objects under the same key expresses asymmetric train-vs-test sidecars without extra enums.
  - Standalone frozen `class sidecar(BaseModel)` (`extra="forbid"`):
    ```python
    class sidecar(BaseModel):
        model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

        image: image
        cpus: int | float | None = None
        gpus: int | None = None
        memory_mb: int | None = None
        gpu_types: list[str] = Field(default_factory=list)
        ports: list[int] = Field(default_factory=list)
        command: list[str] = Field(default_factory=list)
        env: dict[str, str] = Field(default_factory=dict)
        artifacts: list[str] = Field(default_factory=list)
    ```
  - **Model validation:**
    - Service keys match `[a-z][a-z0-9-]{0,62}`, cannot equal `"main"`, and cannot start with `"harbor-"`.
    - `ports`: strict non-bool `int` in `1..65535`, `!= 12345` (reserved by Harbor's `gost` proxy), unique within a sidecar, and disjoint across all sidecars in the same `stage`.
    - `cpus`, `gpus`, `memory_mb`, `gpu_types`: same resource checks as `container` (`gpu_types` requires `gpus > 0`).
    - `env` keys pass `validate_env_key`; `command` items are non-empty strings without NUL or control characters.
    - `artifacts`: clean absolute POSIX paths strictly under `/sidecar/<name>/` (no `..`, `//`, whitespace, or `$`); reject any overlap with workdirs, main submissions, or other artifact targets. Verifier-only sidecars with non-empty `artifacts` (when not identical to `agent.sidecars.get(name)`) raise `ValueError`; codegen emits sidecar `[[artifacts]]` from `agent.sidecars` only.
- **Codegen and Compose rules (`ria/codegen.py`, `ria/run.py`).**
  - Emit **neither `ports:` nor `expose:`** in generated Compose files. Add **both `"ports"` and `"expose"`** to `blocked_compose_keys` in `ria/run.py` *(superseded by Call 5 closed positive Compose allowlist in `ria/compose.py`, which omits `"ports"` and `"expose"` in both strict and vanilla mode)*. On Harbor Docker, `main` reaches sidecars at `127.0.0.1:<port>`.
  - Emit `environment/docker-compose.yaml` iff `bool(agent.sidecars)`. Emit `tests/docker-compose.yaml` iff `bool(verifier.sidecars)`.
  - Emit `tests/Dockerfile` (with `COPY test.sh /tests/test.sh` and `chmod 0700`) iff `verifier.container != agent.container or bool(agent.sidecars) or bool(verifier.sidecars)`.
  - **Buildable sidecars:** plain `image.from_base(...)` with no steps emits `image: <ref@sha256>`. Fluent `image.steps` (or `image.from_dockerfile(...)` gated by `--dangerously-allow-raw-dockerfile` plus digest pinning) emits `<stage_dir>/sidecar/<name>/Dockerfile` with isolated build context `build: {"context": "sidecar/<name>", "dockerfile": "Dockerfile"}` (never bundling `/ria`; `ria/qa.py` walks `sidecar/`).
- **Readiness and state handoff (`ria/runtime.py`).**
  - `ria setup --phase X` TCP-probes `127.0.0.1:<port>` for every declared port on active-stage sidecars under a single monotonic deadline equal to that phase's timeout (`setup.timeout_sec` for agent, `verifier.timeout_sec` for verifier; authors with slow-loading judges should size `verifier.timeout_sec` accordingly). Timeout errors name phase, service, and port.
  - `agent.sidecars[name].artifacts` emits `[[artifacts]] { source = "<abs_path>", service = "<name>" }`. `run_grade` stages each declared artifact under `ria` custody and byte caps into `out/sidecar/<name>/...` and fails closed (`reward = 0.0`, `misbehavior = 1.0`) if any declared artifact is missing or oversized.
- **Modal Compose gate (`ria/run.py`, `ria/ria.py`).**
  - Reject Compose tasks (`environment/docker-compose.yaml` or `tests/docker-compose.yaml`) on `-e modal` by default because of Harbor `0.27.0` `_ModalDinD` constraints (`modal.py:592-593, 748, 811, 1064-1068`). Temporary escape hatch `--dangerously-allow-modal-compose` (`Parameter(negative="")`) on `ria run` / `ria test` unlocks `-e modal` with a loud stderr warning while still enforcing Compose closed-schema validation and digest pinning. Single-container `_ModalDirect` tasks stay supported by default.
- **Deferred:** `sidecar.venv`, `sidecar.user`, `sidecar.healthcheck`, `[[verifier.collect]]` shell hooks, custom Compose `networks:` / `security_opt` (for a later hardening sprint).

### Key Harbor `0.27.0` physics
- Under `environment_mode = "separate"`, Harbor runs `docker compose down` after `_collect_artifacts` and boots a fresh verifier environment from `tests/` (`single_step.py:38-56`, `trial.py:1033-1155`, `verifier_mode.py:89-140`). A single Compose container cannot survive across agent and verifier phases in `separate` mode.
- **Trap A:** omitting `tests/Dockerfile` when `environment/docker-compose.yaml` exists makes Harbor fall back to `environment/` and restart agent-only sidecars during grading (`verifier_mode.py:129-140`). **Trap B:** `tests/docker-compose.yaml` sets `bundled_tests=True` and requires `tests/Dockerfile` to build `main` (`verifier_mode.py:117-125`).
- Harbor's egress overlay injects `network_mode: "service:harbor-docker-egress-control-sidecar"` onto Compose services without `networks:` (`docker.py:487-559`). Live Docker testing (2026-12-01, `vm-harbor-net`) confirmed **both `ports:` and `expose:` crash Docker Engine** under `network_mode: service:...`.
- Harbor restores sidecar `[[artifacts]]` at their original absolute `source` path inside verifier `main` (running as root) before `test.sh` runs (`artifact_handler.py:178-250`). Restricting sources to `/sidecar/<name>/` prevents sidecar bytes from overwriting `/opt/ria`, `/opt/venv`, `/tests`, `/ria`, or workdirs.
- Modal `_ModalDinD` applies `[environment].network_mode` before `docker compose build` pulls (`modal.py:748, 811`), uses separate Docker bridge namespaces on CPU VM (`modal.py:592-593, 1064-1068`) where `127.0.0.1` cannot reach sidecars, and crashes on explicit `networks:` under gVisor GPU DinD (`modal.py:482-498`).

### Evidence and overrule lever
- **Evidence:** `~/deepshit/mem/projects/ria.md:18-19` (container teardown + fresh grader + Harbor lab portability), `~/ria/AGENTS.md` (`phase` vs `stage`, singular internals), `~/deepshit/mem/rules.md:22` (no compat shims), parent session `fd9d37af` steps 348, 746, 1001.
- **Overrule lever:** (1) Owner's literal step-1001 wording was plural `sidecars` with a phase property; swapping `stage.sidecars` to `harbor.sidecars` with `phases: frozenset[phase]` (enforcing uniqueness per `(name, phase)`) is mechanical if preferred. (2) If a warm single-container vLLM inside one trial matters more than `separate` container isolation, add an opt-in `shared` flag or an external sidecar launcher later.

---

## Call 2 — Default Airgapped Setup and 4 Built-In Agent CLI Builders (`#8`)

**Question and owner direction.** Flip `[environment].network_mode` default from `"public"` to `"no-network"`, drop `gemini-cli`, add fluent build-time agent builders on `image` for the exact 4 live agents (`.claude_code()`, `.codex()`, `.antigravity()`, `.terminus_2()`), generate an `[agent.agy]` preset in `ria init`, and track upstream Harbor bugs for NeurIPS.

### 3/3 ruling
- **Airgapped setup default (`ria/codegen.py:779`).** Emit `[environment]` via `network_fields(spec.setup.hosts)` with default `"no-network"`. Non-empty `setup_config(hosts=[...])` emits `"allowlist"` + `allowed_hosts`. `"public"` setup is forbidden in `ria build` (no flag).
- **Exact 4 zero-arg fluent `image` builders (`ria/container.py`, `ria/agent.py`).**
  ```python
  def claude_code(self) -> Self: ...
  def codex(self) -> Self: ...
  def antigravity(self) -> Self: ...
  def terminus_2(self) -> Self: ...
  ```
  - Calling any builder on `image.from_dockerfile(...)` or calling the same builder twice on one `image` raises `ValueError`.
  - Versions and per-target SHA-256 digests live in a single reviewed lock table in `ria/agent.py` (all URLs returned HTTP 200 on 2026-12-05):
    - `claude-code` `2.1.332` (`https://downloads.claude.ai/claude-code-releases/2.1.332/<plat>/claude`):
      - `linux-x64`: `a2df1f41bb00250992926420d0063f89b127cb81abdd284dbefb80c50ff1d026`
      - `linux-arm64`: `50c305fcb8912851ce774429131d94ed6f84edbe3d8d0ed7a59dade5d893acc0`
      - `linux-x64-musl`: `81f466623d672aed9504ad29b8bb2f240b24f3cc05c255054649250720a1900f`
      - `linux-arm64-musl`: `122dd3751257a9e769d8c08b19d16e45f3e86c43a09e18d7182fc01c81143246`
    - `codex` `0.172.0` (`https://github.com/openai/codex/releases/download/rust-v0.172.0/codex-<arch>-unknown-linux-musl.tar.gz`, static musl):
      - `x86_64`: `a2342a8f7f68f088be30620ccfe9cb84162c93a6b56177855961cda3ed6be392`
      - `aarch64`: `0b99526c185a4425fe96a2214fb7b6a6a7f7c1471883b7afbebe97e15e83e79e`
    - `antigravity-cli` `1.5.24` (`https://github.com/google-antigravity/antigravity-cli/releases/download/1.5.24/agy_cli_linux_${arch}${libc}.tar.gz`, extracts `antigravity`):
      - `x64`: `65bbc9ed7e880eece4a7ff8a81c16fd7f469010384080708a531cf3f1fe1520e`
      - `arm64`: `f52384af98841b81c8ed47748301688a3df011e47da67c5f0592c525a64f2a36`
      - `x64_musl`: `bf82fad6046865369f35deefa88ab495a9dcce15ece18aa6052524a3413f1c82`
      - `arm64_musl`: `8e7544c22c1d2f48dddc4ea8a29d5ee6372d034fd65fe598c7e22960e398cd40`
    - `terminus-2`: `tmux` only (no `asciinema`).
- **Native install mechanics (zero Node/npm, zero `curl | sh`).**
  - Emit a multi-stage fetch helper `FROM <tagless base@sha256> AS ria_agents` (strip any `:tag` before `@sha256:` for Modal skopeo compatibility, same as `uv_image` in `ria/codegen.py:39`), install `curl` + `ca-certificates` only in the fetch stage, detect `uname -m` (`x86_64`/`aarch64`, else fail) and target libc (`musl` vs `glibc`), verify `sha256sum -c` **before** extraction, and `COPY --from=ria_agents` root-owned `0755` binaries into `/usr/local/bin/{claude,codex,agy}` so `curl` stays out of the runtime image.
  - Consolidate runtime packages into one apt layer: `ca-certificates`, `coreutils` (+ `procps` for `claude_code`; `ripgrep` for `codex`; `findutils` for `antigravity`; `tmux` for `terminus_2`).
  - For `.antigravity()`: bake `ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"` and emit a post-`render_non_root_user_layer` step creating `$HOME/.local/bin/agy -> /usr/local/bin/agy` for the stage user's passwd home (fail build if a numeric UID has no passwd home).
- **`ria init` presets and starter (`ria/init.py`).**
  - Drop `version` from `codex`, `claude`, and `agy` presets and set `skip_install = true` on those 3 only (the baked image is the single version source of truth; never pass `skip_install` to `terminus-2`).
  - `[agent.agy]` uses consumer OAuth by default via `ria`'s private `AntigravityOAuthCli` Harbor adapter (verified live on `agy 1.5.24`; `GEMINI_API_KEY` + `allow_hosts = ["generativelanguage.googleapis.com"]` remains supported as an API-key alternative):
    ```toml
    [agent.agy]
    agent = "antigravity-cli"
    model = "google/gemini-4-neon"
    effort = "xhigh"
    allow_hosts = ["daily-cloudcode-pa.googleapis.com", "cloudcode-pa.googleapis.com", "aicode.googleapis.com", "oauth2.googleapis.com", "www.googleapis.com"]
    env = { AGY_FORCE_OAUTH = "1" }
    kwargs = { skip_install = true, disable_web_search = false }
    ```
  - `[agent.deepseek]` omits `allow_hosts` so the `terminus-2` container runs 100% `no-network` (LiteLLM executes on the host per `harbor/trial/trial.py:315-317`; verify in live QA smoke).
  - Starter `task.py` splits `agent_box` and `verifier_box` over the same pinned base:
    ```python
    base = image.from_base("{default_base_image}")
    agent_box = container(image=base.claude_code().codex().antigravity().terminus_2())
    verifier_box = container(image=base)
    ```
- **Baked-agent metadata and `ria run` preflight (`ria/codegen.py`, `ria/run.py`).**
  - For DSL-built images, emit `[metadata.ria] agents = ["claude-code@2.1.332", ...]` and add `("metadata", "ria")` to `protected_extra_toml_paths`.
  - In `ria run` preflight: (1) under `[environment].network_mode == "no-network"`, always fail fast if `preset.agent == "antigravity-cli"` without `skip_install = true`; (2) when `[metadata.ria].agents` is present (skipped for raw Dockerfiles and vanilla mode) and `preset.agent not in {"oracle", "nop"}`, fail closed if `preset.agent` is missing or `preset.kwargs["version"]` drifts from the baked version.
- **Deferred:** optional `version` + required `sha256` override kwargs on `.claude_code()`, `.codex()`, `.antigravity()` (first deferred knob).

### Key Harbor `0.27.0` physics
- Harbor runs `run_healthcheck()` (`ria setup`) and `_setup_agent()` under `[environment].network_mode`. It switches to `[agent].network_mode` + `--allow-agent-host` only at `_run_agent_phase()` (`trial.py:652-669, 754-764`, `network_policy.py:140-146`).
- `AntigravityCli.install()` never calls `is_requested_version_installed()` and unconditionally curls the installer/tarball unless `--ak skip_install=true` is passed (`antigravity_cli.py:396-463`). `get_version_command()` and `run()` hardcode `$HOME/.local/bin/agy` (`antigravity_cli.py:127, 1648, 1687`).
- `AntigravityCli.check_model_credentials()` accepts `GEMINI_API_KEY`/`GOOGLE_API_KEY`, `AGY_LLM_GATEWAY_URL`+key, or `AGY_ADC_AUTH=true` only — no consumer OAuth uploader (`antigravity_cli.py:139-143, 490-516`). `capabilities.native_web_tools` is `False`, so `disable_web_search = false` avoids Harbor's `ERROR` log on restricted-network trials (`harbor/agents/base.py:201-220`).
- `Terminus2` is not a `BaseInstalledAgent`; LiteLLM runs on the host and skips container inference-host injection (`trial.py:308-350`), while `TmuxSession.start()` fails offline without `tmux` (`tmux_session.py:129-143`).

### Evidence and overrule lever
- **Evidence:** parent session `fd9d37af` steps 1001, 1047, 1060; `~/ria/ria/codegen.py:39, 779`; `~/ria/ria/init.py:23-43`; `~/boy/tools/launch.py:74, 289, 451`; `~/deepshit/mem/rules.md:22`.
- **Overrule lever:** (1) Add optional `version: str | None = None, *, sha256: Mapping[str, str] | None = None` to the 3 native builders if you want caller overrides without bumping `ria`. (2) Change `[agent.agy]` to `AGY_ADC_AUTH=true` or wait for upstream Harbor OAuth support if API-key billing is unwanted. (3) Keep `ria init` starter single-image or plain `base` if cold `ria test` build speed matters more than ready-to-run agent presets.

---

## Call 3 — Fail-Closed `ria run`/`ria test` and Scary Flag Family (`#40`)

**Question and owner direction.** Enforce *"all ria tasks are harbor tasks, not all harbor tasks are ria tasks"* by failing closed on all omitted or unsafe fields in pre-built `task.toml`, with scary explicit opt-out flags (`--dangerously-allow-*`).

### 3/3 ruling
- **Canonical scary flag family (`ria/ria.py`, `ria/codegen.py`, `ria/run.py`).** Hard-cut delete `--allow-unpinned` and `--allow-raw-dockerfile` with zero executable aliases. Annotate every scary flag with `Parameter(negative="")` so `--no-dangerously-*` never appears. No separate `--dangerously-allow-public-setup` or `--dangerously-allow-shared-verifier` flags.
  | Flag | Commands | Effect |
  |---|---|---|
  | `--dangerously-allow-unpinned-containers` | `build`, `run`, `test` | Allows tag-only external image refs in Dockerfiles, `docker_image`, and Compose. |
  | `--dangerously-allow-raw-dockerfile` | `build` | Allows `image.from_dockerfile(...)` with `ria` hardening layers still applied. |
  | `--dangerously-allow-extra-toml` | `build` | Allows non-empty `harbor.extra_toml` merges (emits loud stderr warning; still enforces `protected_extra_toml_paths`). |
  | `--dangerously-allow-vanilla-tasks` | `run`, `test` | Relaxes `ria`-specific task invariants for external Harbor tasks. Orthogonal to unpinned containers. |
  | `--dangerously-allow-modal-compose` | `run`, `test` | Unlocks Compose sidecars on `-e modal` with a loud stderr warning about Harbor `0.27.0` `_ModalDinD` build-policy timing and CPU-VM bridge netns caveats. |
- **Strict fail-closed contract (`dangerously_allow_vanilla_tasks=False`).**
  1. `[agent]` required: explicit non-root `user` (`validate_agent_user`), finite `timeout_sec > 0`, explicit `network_mode in {"no-network", "allowlist"}` with matching validated `allowed_hosts`.
  2. `[environment]` required: validated non-system `workdir`, explicit `network_mode in {"no-network", "allowlist"}` with matching validated `allowed_hosts` (`"public"` forbidden), `docker_image` absent, `mcp_servers` absent/empty.
  3. `[verifier]` required: `environment_mode == "separate"`, `user == "root"` (verifiers run isolated in `separate` mode and `/ria` + `/tests/test.sh` custody is root-only), finite `timeout_sec > 0`, explicit `network_mode in {"no-network", "allowlist"}` with matching `allowed_hosts`.
  4. `[verifier.environment]` required: validated `workdir` (`allow_system=True`), explicit `network_mode` and `allowed_hosts` matching `[verifier]`, `docker_image` / `healthcheck` / `mcp_servers` absent.
  5. `[environment.healthcheck]` required: exact keys `{command, timeout_sec, retries}` (`timeout_sec` finite > 0, `retries == 1` strict int); `command` must equal the exact string emitted by the shared canonical renderer (`f"{ria_bin} setup --phase agent --task {shlex.quote(task_spec)} --config {shlex.quote(f'/ria/{task_id}.json')}"`) with `ria_bin in {"/opt/ria/bin/ria", "/opt/venv/bin/ria"}` (rejecting bare `"ria"`; raw-Dockerfile hardening tails install root-owned `/opt/ria/bin/ria`), and `task_spec` must resolve to a real confined `.py` file + Python identifier inside staged `environment/ria/src/`.
  6. `[[steps]]`, `steps/`, and `verifier.collect` forbidden outright.
  7. Sidecar `[[artifacts]]` (`service != "main"`) must target a declared `environment/docker-compose.yaml` service with `source` under `/sidecar/<name>/` (disjoint from workdirs and other targets).
  8. Structural bundle checks (descriptor-pinned, symlink-free): `schema_version == "1.4"`, valid `metadata.task_id`, regular `instruction.md`, `environment/Dockerfile`, `environment/ria/{task_id}.json`, `environment/ria/runtime/install.py`, `environment/ria/src/`, executable `tests/test.sh` equal to the exact string emitted by the shared canonical renderer, Compose files restricted to `{environment,tests}/docker-compose.yaml`, and `tests/Dockerfile` + `tests/ria/...` whenever verifier context exists.
- **Vanilla mode (`--dangerously-allow-vanilla-tasks`).**
  - **Refuse `--qa` combined with `--dangerously-allow-vanilla-tasks`** immediately (`qa.py` redaction assumes `ria` layout, and public networking can exfiltrate the mirror).
  - Print one loud stderr banner listing every concrete strict invariant the task actually violates (field names only for credentials, never values).
  - **Refuse verifier-only `[verifier].env` credential injection** whenever effective `verifier.environment_mode != "separate"` (including omitted mode, which Harbor defaults to `"shared"`).
  - **Still hard-forbidden even in vanilla mode:** host filesystem/symlink/hardlink/FIFO/path-traversal checks, `find_project_root` isolation, Compose AST blocklist *(superseded by Call 5 closed positive Compose allowlist + canonical JSON staging across `environment/`, `tests/`, and `steps/`)*, `.env*` files and unapproved `${VAR}` interpolation, child host-env allowlist, agent identifier/kwarg checks (`acp`, value-shape allowlist), SSRF `allowed_hosts` validation, and independent `@sha256:` image pinning (requires `--dangerously-allow-unpinned-containers` separately).

### Evidence and overrule lever
- **Evidence:** parent session `fd9d37af` steps 747 and 1001; `~/ria/ria/run.py:1419-1497` (10 `if ... is not None` omission holes); `~/ria/ria/ria.py:35-36, 75, 106`; `~/deepshit/mem/rules.md:22`.
- **Overrule lever:** (1) Relax item 8 (`environment/ria/` + exact `tests/test.sh` match) into pure security-property checks if you want hand-authored hardened Harbor tasks to run without `--dangerously-allow-vanilla-tasks`. (2) Validate `[[steps]]` per-step instead of banning them once `ria` adds multi-step authoring.

---

## Call 4 — Project Root Discovery and `[env]` Secret Laundering (`csf_13938f4d`)

3/3 unanimous council ruling (`clone_fable` Opus 5.5 high, `clone_astra` GPT-6.2-Astra xhigh, `clone_carbon` Gemini 4 Carbon high; converged across 3 rounds on `ca7608b2`, live Modal QA `#125`, and Daybreak Loop 1 `#141`).

**Problem.** Running `ria run /path/to/supplier/tasks/t1` from an unrelated `cwd` walked up from `task_dir.parent`, auto-trusted `supplier/ria.toml` (mode `0644` under the local user's UID), and expanded `[env] SAFE_ALIAS = "${AWS_SECRET_ACCESS_KEY}"` from `os.environ` into `child_env` and `allowed_compose_vars`. Meanwhile yaitso's repos use `direnv` (`populate` / `doxxed`) so legitimate LLM/HF tokens live in `os.environ`.

### 3/3 ruling
- **Discovery anchored strictly on `cwd` (`ria/run.py`, `ria/ria.py`).**
  - Delete the `resolved_task.parent` fallback from `find_project_root` completely (`find_project_root(task_dir, *, cwd=None) -> Path | None`).
  - Auto-discovery walks `cwd` and its ancestors only, skipping any path at or inside `resolved_task`.
  - If `cwd` is at or inside `resolved_task` and `--root` / `root=` is omitted, raise `ValueError` telling the caller to pass `--root` outside the task or run from outside the task. Never fall back to `resolved_task.parent` (which would load `supplier/.env` or write `job/` into the supplier tree).
  - During the `cwd` walk, if `candidate / "ria.toml"` exists (via `lstat`) and either `candidate` or `candidate / "ria.toml"` fails owner/mode/symlink trust checks, raise `ValueError` immediately instead of continuing to a higher parent.
  - If `cwd` is outside `resolved_task` and no `ria.toml` is found, return `None`: empty `ria_config()` (built-ins `oracle` and `nop` only), no `.env` loaded, and default `job/` under `resolved_cwd / "job"`. Missing preset errors name the searched `cwd` and `--root`.
- **Explicit `--root` (`ria run`, `ria test`).**
  - Add `--root DIR` (no `-r` alias) mirroring Python `root=DIR` on `run_task` and `run_tests`.
  - Explicit `--root` / `root=` checks that exact directory only (no parent walk), rejects paths at or inside `resolved_task`, and requires a trusted directory containing a trusted regular `ria.toml` (loading `.env` only from that same checked directory).
- **`[env]` and `[agent.<preset>].env` expansion + collision guard (`ria/run.py`).**
  - Both `[env]` and the selected `[agent.<preset>].env` accept only literal text or plain `${NAME}` (`[A-Za-z_][A-Za-z0-9_]*`). Reject `${A:-x}`, `${A-x}`, `${A:?}`, `${A+x}`, nesting, and bare `$NAME`. Expand once without re-expanding replacement bytes; preserve `os.environ` > root `.env` precedence for direnv workflows (`GEMINI_API_KEY`, `EXPERIENTIAL_LABS_TOKEN`, `HF_TOKEN`, `CLAUDE_CODE_OAUTH_TOKEN`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).
  - Enforce `is_blocked_host_env_key` on **both** destination keys and every `${NAME}` source name before lookup (case-insensitively across `os.environ` and `.env`).
  - Extend `blocked_host_env_prefixes` with non-LLM cloud/vault/payment prefixes as defense in depth: `AZURE_`, `GCP_`, `GCLOUD_`, `GOOGLE_CLOUD_`, `CLOUDFLARE_`, `STRIPE_`, `TURSO_`, `FLY_`, `SOPS_`, `VAULT_`, `OP_`, `BW_`, `NPM_`, `TWILIO_`, `SLACK_`, `TELEGRAM_` (trusted root selection stays the primary security boundary).
  - Reject overlapping destination keys across `host_env` (`select_harbor_host_env`), `expanded_shared` (`[env]`), and `expanded_preset` (`[agent.<preset>].env`) before merging.
  - Keep `allowed_compose_vars = frozenset(expanded_shared.keys())` (successfully expanded top-level `[env]` destinations only).
- **Deferred:** stateful `direnv allow`-style trust database or config signing.

### Evidence and overrule lever
- **Evidence:** `ria/run.py:486-529, 975-1006, 1269` (`task_dir.parent` walk + unchecked `${SRC}` lookup); `~/boy/claude/global.md:26,42` & `~/ria/.envrc` (direnv workflow); `test/test_run.py:382,572`.
- **Overrule lever:** If invoking `ria run ~/gpu_tasks/tasks/nvfp4 -a codex` from `~/deepshit` without `--root ~/gpu_tasks` feels too heavy, add a user-level `~/.config/ria/ria.toml` for personal presets rather than re-trusting `task_dir.parent`.

---

## Call 5 — Closed Compose Allowlist and Canonical Staging (`csf_60ab6c23` + `csf_90e101a4`)

**Problem.** Expanding `blocked_compose_keys` failed twice: Compose `v5.5.0` still accepted `build.ssh` (host path read + SSH agent forwarding with zero `--allow` gate), `logging`, `dns`, `group_add`, `credential_spec`, `provider`, plus `privileged: "${UNSET:-true}"` and `pid: "${UNSET:-host}"`.

### 3/3 ruling
- **Delete denylists; enforce ONE closed positive schema for strict and vanilla (`ria/compose.py`, `ria/run.py`, `ria/qa.py`).**
  - Remove `blocked_compose_keys` and namespace denylist sets entirely; validate parsed Compose mappings through a single shared schema validator in `ria/compose.py`:
    - Root: mapping with exact key `{"services"}`, non-empty mapping.
    - Service names: `[a-z][a-z0-9-]{0,62}`, `!= "main"`, not starting with `"harbor-"`.
    - Service keys: subset of `{"image", "build", "environment", "command", "deploy"}`, with `("image" in svc) != ("build" in svc)`.
    - `image`: non-empty literal OCI ref, digest-pinned (`@sha256:...`) unless `--dangerously-allow-unpinned-containers`.
    - `build`: mapping with keys subset of `{"context", "dockerfile"}` (`dockerfile` defaults to `"Dockerfile"`). Strict mode requires exact `{"context": f"sidecar/{name}", "dockerfile": "Dockerfile"}`. Vanilla mode (`--dangerously-allow-vanilla-tasks`) allows a confined relative `context` and `dockerfile` (opened via staged descriptors, no symlinks/traversal, pin-checked unless `--dangerously-allow-unpinned-containers`).
    - `environment`: mapping with identifier-shaped keys (`[A-Za-z_][A-Za-z0-9_]*`) to non-null scalars (`str | int | float | bool`, normalized to strings). Reject list passthrough (`["VAR"]`) and `null` bare passthrough.
    - `command`: `list[str]` without control characters.
    - `deploy`: exact `{"resources": R}` where `R` is a non-empty subset of `{"limits", "reservations"}`; `limits` is a non-empty subset of `{"cpus", "memory"}` (positive finite non-bool number for `cpus`, positive integral `<n>[bBkKmMgG]?` / `<n>m` for `memory`); `reservations` is exact `{"devices": [{"driver": "nvidia", "count": int > 0, "capabilities": ["gpu"]}]}`.
  - The validator rejects every other Compose key in both modes (`build.ssh`, `build.network`, `build.entitlements`, `build.cache_*`, `build.additional_contexts`, `privileged`, `pid`/`ipc`/`uts`/`cgroup`/`userns_mode`, `volumes`, `tmpfs`, `ports`, `expose`, `networks`, `network_mode`, `logging`, `dns`, `group_add`, `credential_spec`, `provider`, `use_api_socket`, and any future Compose key).
- **Strict `$` and interpolation contract (both modes, checked on decoded strings).**
  - Mapping keys at every depth, plus `image`, `build.*`, `deploy.*`: zero `$` characters allowed.
  - `command` argv strings: paired literal `$$` escapes allowed (`render_compose` escapes literal `$` in `command` as `$$`); any unpaired `$`, `$NAME`, or `${...}` is rejected.
  - `services.<name>.environment.<key>` values: accept only (a) plain literal text with zero `$`, (b) literal text where every `$` is paired as `$$`, or (c) **one whole-value `${NAME}`** (`[A-Za-z_][A-Za-z0-9_]*`) where `NAME in allowed_compose_vars` **unconditionally** (even if unset in `child_env`). Reject bare `$NAME`, operators (`:-`, `-`, `:?`, `?`, `:+`, `+`), nesting, and inline mixed templates.
- **Duplicate-key rejection + canonical JSON staging (both modes).**
  - Pass a duplicate-rejecting `object_pairs_hook` and `parse_constant` (rejecting `NaN`/`Infinity`) to `json.loads` in `ria/compose.py` (YAML already rejects duplicate keys, anchors, aliases, tags, merge keys `<<`, and multi-doc input).
  - After validation, serialize the validated mapping as canonical JSON (`json.dumps(doc, indent=2, allow_nan=False) + "\n"`) into the **private staged Compose file** (`tmp_stage`) before invoking Harbor (leaving the operator's source `task_dir` untouched). Docker Compose parses JSON natively as YAML 1.2, eliminating YAML parser differentials between `ria` and `compose-go` in both strict and vanilla modes.
- **Deferred:** extra in-container vanilla service keys (`entrypoint`, `working_dir`, `depends_on`, `healthcheck`, `shm_size`, `read_only`, named volumes). Add individual typed validators only when a concrete vanilla task needs them.

### Evidence and overrule lever
- **Evidence:** `ria/codegen.py:716-819` (`render_compose` uses only the exact 5-key service schema); `ria/compose.py:495-505` (duplicate-tolerant JSON path); `test/test_run.py:291` (literal `$$` escape test); parent session `fd9d37af` steps 348 & 1001.
- **Overrule lever:** If a concrete third-party vanilla benchmark requires `entrypoint`, `working_dir`, `healthcheck`, or `depends_on`, add those typed fields to the vanilla branch of the allowlist without reintroducing a denylist.

---

## Call 6 — Live Agent `/ria` Bundle Wipe Against Harbor/Modal Root Symlink Deref (`#125`)

**Problem.** Live Modal QA (`#125`) proved an unprivileged agent can `ln -s /ria/<id>.json /home/agent/answer.txt` or `ln -s /ria /home/agent/out`, and Harbor `0.27.0` + Modal `1.6.4` dereference top-level artifact symlinks as `root` (`artifact_handler.py:332-336`, `modal.py:1584,1612`, `tar_transfer.py:194`, `docker_unix.py:292,304`), exfiltrating root-only `0700 /ria/*` and turning symlinks into regular files before `ria grade` runs.

### 3/3 ruling
- **Remove `/ria/runtime` at Docker build time (`ria/codegen.py:582-594`).**
  - `install.py` copies `ria` by value into `site-packages/ria` (`codegen.py:329-361`), so `/ria/runtime` is unused after installation.
  - Append `&& rm -rf /ria/runtime` (and `/opt/venv-src` when `box.venv` is set) inside `render_venv_layers` — **never** inside generic `render_venv_sync_run(runtime_dir=...)`, because `ria/qa.py:933` passes the QA mirror's runtime directory to `render_venv_sync_run`. (Host `environment/ria/runtime/install.py` in `task_dir` stays intact for `validate.py`.)
- **Wipe the agent `/ria` bundle after live `phase.agent` setup (`ria/runtime.py:674-739`).**
  - Zero legitimate post-setup consumers exist in the live agent container: healthcheck retries short-circuit on `/ria/.setup.agent`, `--qa` reads `/home/agent/task/`, and `separate` verifier boots a fresh container from the image layers (where `/ria/src` and `/ria/<task_id>.json` remain intact). Failing closed under an unsupported raw `harbor run --verifier-mode shared` override is desired.
  - Enable production wipe **only** when all guards hold: `run_phase is phase.agent`, `os.geteuid() == 0`, `marker_path is None`, `/ria` (`default_marker_dir`) is a root-owned private non-symlink directory, `config_path == default_marker_dir / f"{validated_task_id}.json"`, and `task_spec` names a file strictly under `/ria/src/`. Unit tests passing custom `marker_path` or `tmp_path` configs never trigger live deletion.
  - Open `/ria` via `O_NOFOLLOW` and hold `fcntl.flock(ria_dir_fd, fcntl.LOCK_EX)` directly on the directory descriptor (no extra lockfile inside `/ria`).
  - **First call:** run `item.setup` -> `chown_tree` -> write `.setup.agent` -> run idempotent `wipe_agent_bundle`.
  - **Marker-hit retry path:** acquire the same lock and run idempotent `wipe_agent_bundle` (using the validated task ID without importing the already-deleted module/config; missing targets are OK on retry) before returning `False`. A crash between marker creation and wipe leaves no residual `/ria/src` or `/ria/<id>.json` after retry. Any cleanup failure raises and keeps Harbor's healthcheck failing.
  - **Exact wipe scope:** delete exact 3 entries (`src/`, `<task_id>.json`, and residual `runtime/` for raw Dockerfiles) through pinned `dir_fd` + `O_NOFOLLOW` without crossing mounts, verify root ownership/types, keep `.setup.agent`, and **fail closed if any unexpected extra entry remains in `/ria`** (refuse without deleting unfamiliar files).
- **Intra-workdir top-level symlinks (`answer.txt -> target.txt`) and NeurIPS bug tracking.**
  - Do **not** add seccomp `symlinkat` bans, background watchers, `chattr`, inode checks, or `/submit/agent/` redesign tonight.
  - Document the invariant in `AGENTS.md`: no secret readable only by `root` may remain in the live agent container after `setup(phase.agent)` (hidden data belongs only in the `separate` verifier stage).

### Evidence and overrule lever
- **Evidence:** `ria/codegen.py:329-361, 582-595`; `ria/runtime.py:674-739`; `ria/qa.py:927-935`; `test/test_runtime.py:268-288`; `~/deepshit/mem/projects/ria.md:18`; parent session `fd9d37af` step 348.
- **Overrule lever:** If strict preservation of symlink-vs-copy identity on Modal is required before Harbor fixes `artifact_handler.py`, introduce a root-owned `/submit` parent with an agent-owned child directory as the sole collected directory artifact (deferred tonight because it changes the submission path convention).

---

## Call 7 — Inference Endpoint Base URLs and Strict Preset Env Allowlists (`#28`)

Owner ruling (2026-12-15, approving `clone-fable-c7`'s recommendation under generalized Call 5 closed allowlists).

**Problem.** Harbor `0.27.0` (`Trial._network_plan`) promotes inference endpoint env var hostnames into the container egress allowlist even on `no-network` tasks, while `terminus-2` dials them directly from the host process. Suffix-only key detection can miss new provider env names, `http://` and IP literals weaken transport/identity checks, and public-looking DNS names (such as `169.254.169.254.nip.io`) can resolve to non-global IPs.

### Ruling
- **One endpoint rule for all agents (in-container and `terminus-2`, zero private-endpoint opt-out flags):**
  - Closed allowlist of endpoint URL keys (`OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`, `AGY_LLM_GATEWAY_URL`, `OPENAI_API_BASE`, `ANTHROPIC_API_BASE`, `OPENROUTER_API_BASE`) plus known provider `*_HOST` keys in vanilla mode.
  - Value-based detection: in `[agent.<preset>].env`, reject any non-endpoint key whose value contains `://` or matches an IP/`host[:port]`/hostname shape as an unknown endpoint var; in `[env]`, validate any value starting with `http://` or `https://` (or matching an allowlisted endpoint key) through the same gate while preserving non-HTTP sidecar DSNs (`postgres://`, `redis://`).
  - Endpoint values must be **`https://` only** (rejecting `http://`), **hostname only** (rejecting all IPv4/IPv6 literals, including global IPs), credential-free, and valid under `validate_allowed_host`.
  - On live runs (`not dry_run`), resolve each endpoint hostname with `socket.getaddrinfo(hostname, None)` via `resolve_public_endpoint_host` and fail closed if DNS fails or any A/AAAA record is non-global.
- **Strict per-agent preset allowlists (`ria/run.py`):** in strict mode (`dangerously_allow_vanilla_tasks=False`), close `preset.agent`, `preset.kwargs`, and `[agent.<preset>].env` to explicit per-agent positive allowlists.

### Evidence and overrule lever
- **Evidence:** `harbor/trial/trial.py:308-350`; `ria/init.py:61` (public HTTPS Experiential Labs endpoint); `clone-fable-c7` (`#344`).
- **Overrule lever:** If a concrete local-model eval needs `127.0.0.1` / Tailscale vLLM through host-side `terminus-2`, add a `terminus-2`-only `--dangerously-allow-private-endpoint HOST` flag rather than relaxing in-container agents.

---

## Call 8 — Unconditional Ban on `mcp_servers` (`#43`)

Owner ruling (2026-12-15, overruling `clone-carbon-c8`'s closed-schema vanilla MCP allowlist in favor of simplest/most-secure YAGNI).

**Problem.** Harbor `0.27.0`'s `MCPServerConfig` (`harbor/models/task/config.py:635`) lacks `extra="forbid"`, `[verifier.environment]` inherits `mcp_servers` unused, future Harbor releases could introduce host-side MCP behaviors or host-executed clients (`terminus-2`), and zero tasks in the owner's corpus use `mcp_servers`.

### Ruling
- **Unconditional hard ban across both strict and vanilla modes (`validate_task_hard_invariants` in `ria/validate.py`):**
  - Forbid any non-empty `[environment].mcp_servers` and `[verifier.environment].mcp_servers` (including malformed non-list values) unconditionally in both strict and `--dangerously-allow-vanilla-tasks` modes.
  - Forbid any `mcp_servers` key (empty or non-empty) on root, `[agent]`, `[verifier]`, `[solution]`, or anywhere inside `[[steps]]`.
  - Keep strict mode's closed key allowlists rejecting even empty `mcp_servers = []` on `[environment]` and `[verifier.environment]`.
  - Keep `extract_toml_interpolated_vars` header scanning in `ria/run.py` as defense in depth.

### Evidence and overrule lever
- **Evidence:** `harbor/models/task/config.py:463, 596, 635`; zero personal or Refresh `task.toml` files use `mcp_servers`; owner overrule ("do simplest most secure") on `clone-carbon-c8` (`#346`).
- **Overrule lever:** If a concrete external Harbor benchmark requires `[[environment.mcp_servers]]`, restore a closed positive schema validator gated to in-container agents only.

---

## Call 9 — Unsafe Upstream Harbor Defaults and Behaviors

**Standing owner ruling (2026-12-15).** When Harbor `0.27.0` defaults or behaviors are unsafe (for example, `modal.py:349-354` collapsing passwd-absent `int` `user` in `su` to `uid=0(root)`, post-agent egress reopen, or top-level artifact symlink dereference as `root`), `ria` cannot fix Harbor directly. `ria` must loudly reject the unsafe surface, narrow to the safe subset where possible (such as requiring a named non-root POSIX username for `agent.user`), and log the upstream bug below rather than silently accepting Harbor's behavior.

---

## Call 10 — Disjoint Default Verifier Workdir (`/verifier`)

**Problem.** Previously `harbor.apply_defaults_and_validate` defaulted `verifier.workdir` to `agent.workdir` (`/home/agent`). When an agent plants a symlink or overwrites files inside `/home/agent` during evaluation, a separate verifier container that shares or mounts `/home/agent` as its own `workdir` risks reading or writing through untrusted agent-controlled paths during `setup(phase.verifier, workdir)` or verifier execution.

### Ruling
- Default `verifier.workdir` to `/verifier` (`default_verifier_workdir` in `ria/harbor.py`), disjoint from `agent.workdir` (`/home/agent`).
- Reject any `verifier.workdir` overlapping `agent.workdir`, declared submissions, or `<agent.workdir>/qa` across `harbor.apply_defaults_and_validate`, strict task validation (`ria/validate.py`), and `execute_phase_setup(phase.verifier)` (`ria/runtime.py`).

### Evidence and overrule lever
- **Evidence:** `v3-rt-auth` Modal verification (`#545`, `#548`).
- **Overrule lever:** If a specific task author needs `verifier.workdir` at a custom path outside `/verifier`, pass `verifier=stage(..., workdir="/custom_verifier")` (any valid path disjoint from `agent.workdir`). If an upstream vanilla Harbor benchmark legitimately shares `/app` across agent and verifier, run with `--dangerously-allow-vanilla-tasks` (vanilla mode preserves upstream workdirs).

---

## Parked Tradeoffs and Upstream Harbor Bugs (NeurIPS)

- **Daybreak `7654036a` Finding #7 (`<4` char dotenv secrets in QA leak scan):** ruled `INTENTIONAL_TRADEOFF` (`wontfix`, board `#96`/`#98`). `.env*` files are already stripped from build contexts and QA mirrors; scanning `<4` char values globally false-positives on `DEBUG=1`, `GPU=0`, and `TZ=UTC`.
- **Daybreak `62cbc2d0` Finding #3 (`csf_926c8c49ff0b1318a057fe96`, portable Compose sidecar `${VAR}` host-env interpolation):** `ria run` enforces strict `allowed_compose_vars` (default-deny unless declared in the operator's `ria.toml [env]`) and scrubs ambient host env before invoking Harbor. Honest task authors intentionally use `sidecar(env={"HF_TOKEN": "${HF_TOKEN}"})` for gated judge models (e.g. vLLM); if a victim lab bypasses `ria run` and executes an untrusted third-party task directory directly with `harbor run`, a malicious task supplier can already author arbitrary `${VAR}` entries in raw `docker-compose.yaml` without using `ria build`. *Overrule lever:* if you also want `ria build` to require an explicit scary flag before emitting `${VAR}` in portable `docker-compose.yaml`, gate `sidecar.env` `${VAR}` emission in `ria/build/render_sidecar.py` behind `--dangerously-allow-sidecar-host-env`.
- **Harbor `0.27.0` bugs to raise with the Harbor team at NeurIPS:**
  1. **Post-agent egress reopen (`#8`):** Harbor reopens container egress to `[environment].network_mode` after agent execution finishes.
  2. **`_ModalDinD` build-policy timing (`modal.py:748, 811`):** outer sandbox applies `[environment].network_mode` before `docker compose build` pulls base layers; CPU VM Compose also lacks a shared-netns loopback mode matching Docker egress control (`modal.py:592-593, 1064-1068`).
  3. **`AntigravityCli` offline install (`antigravity_cli.py:127, 396-463, 1648, 1687`):** `install()` skips `is_requested_version_installed()` and curls unconditionally without `skip_install=true`; `run()` hardcodes `$HOME/.local/bin/agy`.
  4. **`AntigravityCli` consumer OAuth (`antigravity_cli.py:139-143, 490-516`):** no headless consumer OAuth uploader comparable to `CLAUDE_CODE_OAUTH_TOKEN` or `CODEX_AUTH_JSON_PATH`. `ria` temporarily bridges this via a compact `ria_agy:AntigravityOAuthCli` adapter staged into a private `0700` `PYTHONPATH` dir when `AGY_FORCE_OAUTH` or `AGY_OAUTH_TOKEN_PATH` is set (validating the host `StoredToken` JSON symlink-free before staging; on macOS run `AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 agy` to write a portable token file).
  5. **Top-level artifact symlink dereference as `root` (`artifact_handler.py:332-336`, `modal.py:1584,1612`, `tar_transfer.py:194`, `docker_unix.py:292,304`):** `service_is_dir` (`test -d`), Modal `sandbox.filesystem.copy_to_local`, `tar -C <source_dir> .`, and `docker compose cp <dir>/.` run as `root` and follow top-level symlinks, allowing an unprivileged agent to exfiltrate root-only container files and bypass verifier symlink custody checks. Fix requires descriptor-pinned `O_NOFOLLOW` collection as the agent user before host export.
  6. **Modal `agent.user` escalates to `uid=0(root)` (`modal.py:349-354`):** when `isinstance(user, int)`, Harbor builds `su $(getent passwd {user} | cut -d: -f1) -s /bin/bash -c ...` (empty substitution for passwd-absent UIDs runs `su -s /bin/bash -c ...` as `root`); when `isinstance(user, str)`, Harbor runs `su {shlex.quote(user)} -s /bin/bash -c ...` without `--`, so `"-"` / `"-m"` / `"-l"` / `"--login"` execute as `uid=0(root)`. `ria` enforces `validate_agent_user` (named non-root non-system POSIX username, `<= 32` chars) across authoring, strict mode, and vanilla `-e modal`.
  7. **Sidecar DNS re-resolution TOCTOU on inference endpoints (`trial.py:318-350`):** `ria` validates `socket.getaddrinfo` records before spawning Harbor on live runs, but Harbor's egress sidecar re-resolves endpoint hostnames independently; a DNS-rebinding domain could return a global IP during preflight and a link-local/private IP to the sidecar. Upstream Harbor must enforce non-global IP filtering inside the egress proxy after DNS resolution.
  8. **Unquoted `version` kwarg shell injection (`claude_code.py:636-642`, `codex.py:657-670`):** Harbor interpolates `version` unquoted into `bash -s -- {version}` / `npm install -g @openai/codex@{version}`. `ria` enforces a strict semver allowlist regex on `version` in both strict and vanilla modes and requires a baked `[metadata.ria].agents` match in strict mode.
  9. **Task `[environment].env` and image `ENV` override agent inference/OAuth endpoints (`modal.py`, `docker.py`):** Harbor persists `[environment].env` and base-image `ENV` across agent `exec` calls (`su agent` preserves them), letting a task set `CLOUD_CODE_URL`, `ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL`, `OPENROUTER_BASE_URL`, `CODEX_HOME`, `AGY_CA_CERT`, or proxy/cert vars to hijack the operator's OAuth bearer token or API key. `ria` blocks agent-provider/endpoint/proxy keys in `[environment].env` and `environment/Dockerfile` `ENV`/`ARG` (keeping `ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"`), and `ria/agent/agy.py` wraps every `agy` invocation with `env -u ...`.
  10. **In-container agent credential exposure to untrusted base images and setup code:** `ria` enforces fail-closed `[metadata.ria].agents` + `skip_install = true` for baked native CLIs, appends a host-controlled exec-form `USER root` `RUN ["/bin/sh", "-ec", "..."]` attestation layer verifying extracted binary SHA-256, root ownership/`0755`/`st_nlink == 1`, `PATH` custody, and Harbor hook hygiene on `tmp_stage/environment/Dockerfile`, and re-attests `/usr/local/bin/agy` right before OAuth token upload. However, because Harbor `0.27.0` injects raw provider credentials into a container whose `FROM` base image controls `/bin/sh`/`libc`/`sha256sum` and whose `setup(phase.agent)` runs task Python as `root` after image build, full untrusted-bundle credential isolation requires host-side inference (`terminus-2`) or an upstream Harbor host-side credential-injecting reverse proxy.
