import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from ria.fs import (
    load_json_object,
    load_task_toml,
    load_toml_file,
    parse_dotenv,
    read_regular_text,
    task_id_from_toml,
    write_executable,
)
from ria.qa import copy_task_tree_safe, stage_qa_task_in_tempdir

env_var_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
compose_var_re = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)(?:[^}]*)\}|([A-Za-z_][A-Za-z0-9_]*))"
)
compose_filenames = (
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
)
builtin_agents = frozenset({"oracle", "nop"})
default_test_jobs = 4
job_timestamp_format = "%Y%m%d-%H%M%S"
ignored_project_dirs = frozenset({"job", "tasks", "dist", "build"})

host_runtime_env_names = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "COLORTERM",
        "NO_COLOR",
        "FORCE_COLOR",
        "LANG",
        "TZ",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
)
host_runtime_env_prefixes = ("LC_", "XDG_", "HARBOR_")
backend_host_env_names: dict[str, frozenset[str]] = {
    "docker": frozenset(
        {
            "DOCKER_HOST",
            "DOCKER_CONTEXT",
            "DOCKER_CONFIG",
            "DOCKER_TLS_VERIFY",
            "DOCKER_CERT_PATH",
            "DOCKER_API_VERSION",
            "DOCKER_BUILDKIT",
            "COMPOSE_DOCKER_CLI_BUILD",
        }
    ),
    "modal": frozenset(
        {
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "MODAL_ENVIRONMENT",
            "MODAL_PROFILE",
            "MODAL_CONFIG_PATH",
        }
    ),
}

blocked_host_env_prefixes = (
    "LD_",
    "DYLD_",
    "PYTHON",
    "UV_",
    "PIP_",
    "GIT_",
    "DOCKER_",
)
blocked_host_env_names = frozenset(
    {
        "PATH",
        "BASH_ENV",
        "ENV",
        "CDPATH",
        "IFS",
        "PROMPT_COMMAND",
        "ZDOTDIR",
        "NODE_OPTIONS",
        "PERL5OPT",
        "RUBYOPT",
    }
)


def is_blocked_host_env_key(key: str) -> bool:
    return key in blocked_host_env_names or key.startswith(blocked_host_env_prefixes)


class agent_preset(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    agent: str
    model: str | None = None
    effort: str | None = None
    allow_hosts: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    kwargs: dict[str, str | int | float | bool] = Field(default_factory=dict)


class ria_config(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    env: dict[str, str] = Field(default_factory=dict)
    agent: dict[str, agent_preset] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class run_result:
    command: tuple[str, ...]
    job_dir: Path
    env_keys: tuple[str, ...]
    returncode: int
    reward: dict[str, object] | None
    exception: object


@dataclass(frozen=True, slots=True)
class test_case_result:
    kind: Literal["pass", "fail"]
    script: Path
    passed: bool
    reward: float | None
    exception: str | None
    job_dir: Path

    def format_line(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        reward_text = "none" if self.reward is None else f"{self.reward:.1f}"
        suffix = f" ({self.exception})" if self.exception else ""
        return f"{status}  {self.kind}/{self.script.name}  reward={reward_text}{suffix}"


@dataclass(frozen=True, slots=True)
class test_suite_result:
    task_id: str
    job_dir: Path
    cases: tuple[test_case_result, ...]

    @property
    def ok(self) -> bool:
        return all(case.passed for case in self.cases)


def find_project_root(task_dir: Path, *, cwd: Path | None = None) -> Path:
    """Locate repo root containing `ria.toml` from `cwd` or strictly above `task_dir`."""
    resolved_task = task_dir.resolve()
    resolved_cwd = (cwd if cwd is not None else Path.cwd()).resolve()
    for start in (resolved_cwd, resolved_task.parent):
        base = start if start.is_dir() else start.parent
        for candidate in (base, *base.parents):
            if candidate == resolved_task or candidate.is_relative_to(resolved_task):
                continue
            cfg_file = candidate / "ria.toml"
            if not cfg_file.is_symlink() and cfg_file.is_file():
                return candidate
    return resolved_cwd


def load_config(root: Path) -> ria_config:
    """Load root-level `ria.toml` if present."""
    cfg_path = root / "ria.toml"
    if cfg_path.is_symlink() or not cfg_path.is_file():
        return ria_config()
    return ria_config.model_validate(load_toml_file(cfg_path))


def load_dotenv_map(path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env` without mutating `os.environ`."""
    if path.is_symlink() or not path.is_file():
        return {}
    return parse_dotenv(path.read_text(encoding="utf-8"))


def sanitize_dotenv_for_host(dotenv: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value for key, value in dotenv.items() if not is_blocked_host_env_key(key)
    }


def load_env_lookup(project_root: Path) -> dict[str, str]:
    dotenv = sanitize_dotenv_for_host(load_dotenv_map(project_root / ".env"))
    return {**dotenv, **os.environ}


def select_harbor_host_env(
    env_backend: str, host_env: Mapping[str, str]
) -> dict[str, str]:
    backend_names = backend_host_env_names.get(env_backend, frozenset())
    return {
        key: value
        for key, value in host_env.items()
        if key in host_runtime_env_names
        or key in backend_names
        or key.startswith(host_runtime_env_prefixes)
    }


def extract_compose_interpolated_vars(text: str) -> set[str]:
    without_escaped = text.replace("$$", "")
    found: set[str] = set()
    for match in compose_var_re.finditer(without_escaped):
        name = match.group(1) or match.group(2)
        if name:
            found.add(name)
    return found


def reject_compose_env_exposure(
    task_dir: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
) -> None:
    env_dir = task_dir / "environment"
    for filename in compose_filenames:
        compose_path = env_dir / filename
        try:
            _ = os.lstat(compose_path)
        except FileNotFoundError:
            continue
        compose_text = read_regular_text(compose_path, context=filename)
        referenced = extract_compose_interpolated_vars(compose_text)
        exposed = sorted(
            name
            for name in referenced
            if name in child_env and name not in allowed_vars
        )
        if exposed:
            joined = ", ".join(exposed)
            raise ValueError(
                f"{filename} interpolates unapproved host env var(s): {joined}; declare shared sidecar vars under [env] in ria.toml"
            )


def expand_env_value(key: str, template: str, base_env: Mapping[str, str]) -> str:
    if is_blocked_host_env_key(key):
        raise ValueError(
            f"ria.toml env cannot set restricted host control variable: {key!r}"
        )
    missing: list[str] = []

    def replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        val = base_env.get(var_name, "")
        if not val:
            missing.append(var_name)
            return ""
        return val

    result = env_var_re.sub(replace, template)
    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"unset environment variable(s) referenced in ria.toml env[{key!r}]: {joined}"
        )
    return result


def expand_env(
    raw: Mapping[str, str],
    base_env: Mapping[str, str],
) -> dict[str, str]:
    """Expand `${VAR}` references against `base_env`, failing loudly when unset."""
    return {
        key: expand_env_value(key, template, base_env) for key, template in raw.items()
    }


def resolve_preset(name: str, cfg: ria_config) -> agent_preset:
    if name in cfg.agent:
        return cfg.agent[name]
    if name in builtin_agents:
        return agent_preset(agent=name)
    available = sorted({*builtin_agents, *cfg.agent.keys()})
    raise ValueError(
        f"unknown agent preset {name!r}; available: {', '.join(available)}"
    )


def read_task_id(task_dir: Path) -> str:
    return task_id_from_toml(load_task_toml(task_dir), fallback=task_dir.resolve().name)


def format_kwarg(value: str | float | bool) -> str:
    match value:
        case bool():
            return "true" if value else "false"
        case _:
            return str(value)


def base_harbor_command(
    task_dir: Path,
    job_dir: Path,
    *,
    agent: str,
    env_backend: str,
) -> list[str]:
    return [
        "harbor",
        "run",
        "-p",
        str(task_dir),
        "-o",
        str(job_dir),
        "-a",
        agent,
        "-e",
        env_backend,
    ]


def build_harbor_command(
    task_dir: Path,
    job_dir: Path,
    preset: agent_preset,
    *,
    env_backend: str,
    model: str | None,
    effort: str | None,
    lookup_env: Mapping[str, str],
    shared_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str], tuple[str, ...]]:
    cmd = base_harbor_command(
        task_dir, job_dir, agent=preset.agent, env_backend=env_backend
    )
    resolved_model = model if model is not None else preset.model
    if resolved_model is not None:
        cmd.extend(["-m", resolved_model])
    resolved_effort = effort if effort is not None else preset.effort
    if resolved_effort is not None:
        cmd.extend(["--effort", resolved_effort])
    for host in preset.allow_hosts:
        cmd.extend(["--allow-agent-host", host])
    for key, val in preset.kwargs.items():
        cmd.extend(["--ak", f"{key}={format_kwarg(val)}"])

    expanded_shared = expand_env(shared_env or {}, lookup_env)
    expanded_preset = expand_env(preset.env, lookup_env)
    explicit_env = {**expanded_shared, **expanded_preset}
    child_env = {
        **select_harbor_host_env(env_backend, os.environ),
        **explicit_env,
    }
    return cmd, child_env, tuple(sorted(explicit_env.keys()))


def read_trial_outcome(job_dir: Path) -> tuple[dict[str, object] | None, object]:
    trial_results = sorted(job_dir.glob("*/*/result.json"))
    if not trial_results:
        return None, None
    trial_dir = trial_results[-1].parent
    trial = load_json_object(trial_results[-1])
    exc = trial.get("exception_info")
    reward_path = trial_dir / "verifier" / "reward.json"
    if not reward_path.is_file():
        return None, exc
    return load_json_object(reward_path), exc


def resolve_task_context(
    task_dir: Path, *, root: Path | None
) -> tuple[Path, str, Path]:
    resolved_task = task_dir.resolve()
    task_id = read_task_id(resolved_task)
    project_root = (
        root.resolve() if root is not None else find_project_root(resolved_task)
    )
    return resolved_task, task_id, project_root


def resolve_job_dir(
    project_root: Path,
    task_id: str,
    *,
    tag: str,
    into: Path | None,
) -> Path:
    if into is not None:
        return into.resolve()
    stamp = datetime.now(UTC).strftime(job_timestamp_format)
    name = f"{task_id}-{tag}-{stamp}" if tag else f"{task_id}-{stamp}"
    return project_root / "job" / name


def require_harbor_cli() -> None:
    if shutil.which("harbor") is None:
        raise FileNotFoundError("harbor CLI not found on PATH")


def stage_qa_if_requested(
    stack: ExitStack,
    resolved_task: Path,
    task_id: str,
    *,
    qa: bool,
) -> Path:
    if not qa:
        return resolved_task
    tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-qa-"))
    return stage_qa_task_in_tempdir(resolved_task, task_id, tmp_root)


def run_task(
    task_dir: Path,
    *,
    agent: str = "oracle",
    env: str = "docker",
    model: str | None = None,
    effort: str | None = None,
    into: Path | None = None,
    qa: bool = False,
    dry_run: bool = False,
    root: Path | None = None,
) -> run_result:
    """Run a built Harbor task via `harbor run` using a `ria.toml` preset."""
    resolved_task, task_id, project_root = resolve_task_context(task_dir, root=root)
    cfg = load_config(project_root)
    preset = resolve_preset(agent, cfg)
    lookup_env = load_env_lookup(project_root)
    allowed_compose_vars = frozenset(cfg.env.keys())
    job_dir = resolve_job_dir(project_root, task_id, tag="qa" if qa else "", into=into)

    if dry_run:
        if qa:
            with tempfile.TemporaryDirectory(prefix="ria-qa-check-") as tmp_root:
                _ = stage_qa_task_in_tempdir(resolved_task, task_id, tmp_root)
        cmd, child_env, env_keys = build_harbor_command(
            resolved_task,
            job_dir,
            preset,
            env_backend=env,
            model=model,
            effort=effort,
            lookup_env=lookup_env,
            shared_env=cfg.env,
        )
        reject_compose_env_exposure(
            resolved_task, child_env=child_env, allowed_vars=allowed_compose_vars
        )
        return run_result(tuple(cmd), job_dir, env_keys, 0, None, None)

    require_harbor_cli()
    with ExitStack() as stack:
        target = stage_qa_if_requested(stack, resolved_task, task_id, qa=qa)
        cmd, child_env, env_keys = build_harbor_command(
            target,
            job_dir,
            preset,
            env_backend=env,
            model=model,
            effort=effort,
            lookup_env=lookup_env,
            shared_env=cfg.env,
        )
        reject_compose_env_exposure(
            target, child_env=child_env, allowed_vars=allowed_compose_vars
        )
        proc = subprocess.run(cmd, env=child_env, check=False)

    reward, exc = read_trial_outcome(job_dir)
    return run_result(tuple(cmd), job_dir, env_keys, proc.returncode, reward, exc)


def discover_tests_dir(root: Path) -> Path:
    """Find unique `<root>/<pkg>/test` directory containing `pass` or `fail`."""
    candidates: list[Path] = []
    for child in sorted(root.iterdir()):
        if (
            not child.is_dir()
            or child.name.startswith(".")
            or child.name in ignored_project_dirs
        ):
            continue
        test_dir = child / "test"
        if test_dir.is_dir() and (
            (test_dir / "pass").is_dir() or (test_dir / "fail").is_dir()
        ):
            candidates.append(test_dir)
    match candidates:
        case [only]:
            return only
        case []:
            raise FileNotFoundError(
                f"no `<pkg>/test/{{pass,fail}}` directory found under {root}; pass --tests"
            )
        case _:
            joined = ", ".join(str(path) for path in candidates)
            raise ValueError(
                f"multiple test directories found ({joined}); pass --tests"
            )


def collect_test_scripts(
    tests_dir: Path,
) -> list[tuple[Literal["pass", "fail"], Path]]:
    scripts: list[tuple[Literal["pass", "fail"], Path]] = []
    pass_dir = tests_dir / "pass"
    fail_dir = tests_dir / "fail"
    if pass_dir.is_dir():
        scripts.extend(("pass", path) for path in sorted(pass_dir.glob("*.sh")))
    if fail_dir.is_dir():
        scripts.extend(("fail", path) for path in sorted(fail_dir.glob("*.sh")))
    if not scripts:
        raise FileNotFoundError(
            f"no `.sh` scripts found under {pass_dir} or {fail_dir}"
        )
    return scripts


def extract_reward_float(reward: dict[str, object] | None) -> float | None:
    if reward is None:
        return None
    match reward.get("reward"):
        case bool():
            return None
        case int() | float() as value:
            return float(value)
        case _:
            return None


def format_exception(exc: object) -> str | None:
    match exc:
        case None:
            return None
        case dict():
            exc_dict = cast(dict[str, object], exc)
            exc_type = exc_dict.get("exception_type")
            exc_msg = exc_dict.get("exception_message")
            if exc_type is not None:
                return f"{exc_type}: {exc_msg}" if exc_msg else str(exc_type)
            return str(exc_dict)
        case _:
            return str(exc)


def stage_oracle_script_into_task(resolved_task: Path, dst: Path, script: Path) -> None:
    copy_task_tree_safe(resolved_task, dst)
    write_executable(dst / "solution" / "solve.sh", script.read_text(encoding="utf-8"))


def run_harbor_with_optional_log(
    cmd: Sequence[str],
    child_env: Mapping[str, str],
    *,
    log_path: Path | None,
) -> int:
    if log_path is None:
        return subprocess.run(cmd, env=child_env, check=False).returncode
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            env=child_env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return proc.returncode


def score_test_case_outcome(
    kind: Literal["pass", "fail"],
    script: Path,
    case_job_dir: Path,
    returncode: int,
) -> test_case_result:
    reward_payload, exc = read_trial_outcome(case_job_dir)
    score = extract_reward_float(reward_payload)
    exc_text = format_exception(exc)
    if returncode != 0 and exc_text is None:
        exc_text = f"harbor exited with code {returncode}"
    expected = 1.0 if kind == "pass" else 0.0
    passed = returncode == 0 and exc is None and score == expected
    return test_case_result(
        kind=kind,
        script=script,
        passed=passed,
        reward=score,
        exception=exc_text,
        job_dir=case_job_dir,
    )


def run_one_test_case(
    idx: int,
    kind: Literal["pass", "fail"],
    script: Path,
    *,
    resolved_task: Path,
    tmp_base: Path,
    suite_job_dir: Path,
    env: str,
    child_env: Mapping[str, str],
    allowed_compose_vars: frozenset[str],
    capture_log: bool,
) -> test_case_result:
    staged_task = tmp_base / f"{idx:02d}-{kind}-{script.stem}"
    stage_oracle_script_into_task(resolved_task, staged_task, script)
    reject_compose_env_exposure(
        staged_task, child_env=child_env, allowed_vars=allowed_compose_vars
    )
    case_job_dir = suite_job_dir / f"{kind}-{script.stem}"
    cmd = base_harbor_command(
        staged_task, case_job_dir, agent="oracle", env_backend=env
    )
    returncode = run_harbor_with_optional_log(
        cmd,
        child_env,
        log_path=case_job_dir / "harbor.log" if capture_log else None,
    )
    return score_test_case_outcome(kind, script, case_job_dir, returncode)


def execute_test_cases(
    scripts: Sequence[tuple[Literal["pass", "fail"], Path]],
    *,
    resolved_task: Path,
    suite_job_dir: Path,
    env: str,
    child_env: Mapping[str, str],
    allowed_compose_vars: frozenset[str],
    workers: int,
) -> tuple[test_case_result, ...]:
    capture_log = workers > 1
    with tempfile.TemporaryDirectory(prefix="ria-test-") as tmp_root:
        tmp_base = Path(tmp_root)
        indexed = list(enumerate(scripts))
        if workers == 1:
            return tuple(
                run_one_test_case(
                    idx,
                    kind,
                    script,
                    resolved_task=resolved_task,
                    tmp_base=tmp_base,
                    suite_job_dir=suite_job_dir,
                    env=env,
                    child_env=child_env,
                    allowed_compose_vars=allowed_compose_vars,
                    capture_log=capture_log,
                )
                for idx, (kind, script) in indexed
            )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    run_one_test_case,
                    idx,
                    kind,
                    script,
                    resolved_task=resolved_task,
                    tmp_base=tmp_base,
                    suite_job_dir=suite_job_dir,
                    env=env,
                    child_env=child_env,
                    allowed_compose_vars=allowed_compose_vars,
                    capture_log=capture_log,
                )
                for idx, (kind, script) in indexed
            ]
            return tuple(future.result() for future in futures)


def run_tests(
    task_dir: Path,
    *,
    tests: Path | None = None,
    env: str = "docker",
    into: Path | None = None,
    root: Path | None = None,
    jobs: int = default_test_jobs,
) -> test_suite_result:
    """Run `<pkg>/test/{pass,fail}/*.sh` scripts via `harbor run -a oracle`."""
    if jobs <= 0:
        raise ValueError(f"jobs must be >= 1, got {jobs}")

    resolved_task, task_id, project_root = resolve_task_context(task_dir, root=root)
    cfg = load_config(project_root)
    lookup_env = load_env_lookup(project_root)
    allowed_compose_vars = frozenset(cfg.env.keys())
    expanded_shared = expand_env(cfg.env, lookup_env)
    child_env = {**select_harbor_host_env(env, os.environ), **expanded_shared}

    tests_dir = (
        tests.resolve() if tests is not None else discover_tests_dir(project_root)
    )
    scripts = collect_test_scripts(tests_dir)
    require_harbor_cli()

    suite_job_dir = resolve_job_dir(project_root, task_id, tag="test", into=into)
    cases = execute_test_cases(
        scripts,
        resolved_task=resolved_task,
        suite_job_dir=suite_job_dir,
        env=env,
        child_env=child_env,
        allowed_compose_vars=allowed_compose_vars,
        workers=min(jobs, len(scripts)),
    )
    return test_suite_result(task_id=task_id, job_dir=suite_job_dir, cases=cases)
