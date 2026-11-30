import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from ria.qa import stage_qa_task

env_var_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
task_id_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
builtin_agents = frozenset({"oracle", "nop"})
default_test_jobs = 4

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


def validate_task_id(task_id: str) -> str:
    cleaned = task_id.strip()
    if not cleaned or cleaned != task_id or not task_id_re.fullmatch(cleaned):
        raise ValueError(
            f"invalid task_id {task_id!r}: must match {task_id_re.pattern}"
        )
    return cleaned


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

    agent: dict[str, agent_preset] = Field(default_factory=dict)


@dataclass(frozen=True)
class run_result:
    command: tuple[str, ...]
    job_dir: Path
    env_keys: tuple[str, ...]
    returncode: int
    reward: dict[str, object] | None
    exception: object


@dataclass(frozen=True)
class test_case_result:
    kind: Literal["pass", "fail"]
    script: Path
    passed: bool
    reward: float | None
    exception: str | None
    job_dir: Path


@dataclass(frozen=True)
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
    start_points = [resolved_cwd, resolved_task.parent]
    for start in start_points:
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
    raw = cast(dict[str, object], tomllib.loads(cfg_path.read_text(encoding="utf-8")))
    return ria_config.model_validate(raw)


def load_dotenv_map(path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env` without mutating `os.environ`."""
    if path.is_symlink() or not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        try:
            parsed = cast(object, json.loads(raw_value))
            value = parsed if isinstance(parsed, str) else raw_value
        except json.JSONDecodeError:
            value = raw_value
        out[key] = value
    return out


def sanitize_dotenv_for_host(dotenv: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value for key, value in dotenv.items() if not is_blocked_host_env_key(key)
    }


def expand_env(
    raw: Mapping[str, str],
    base_env: Mapping[str, str],
) -> dict[str, str]:
    """Expand `${VAR}` references against `base_env`, failing loudly when unset."""
    expanded: dict[str, str] = {}
    for key, template in raw.items():
        if is_blocked_host_env_key(key):
            raise ValueError(
                f"ria.toml env cannot set restricted host control variable: {key!r}"
            )
        missing: list[str] = []

        def replace(match: re.Match[str], missing_ref: list[str] = missing) -> str:
            var_name = match.group(1)
            val = base_env.get(var_name, "")
            if not val:
                missing_ref.append(var_name)
                return ""
            return val

        result = env_var_re.sub(replace, template)
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                f"unset environment variable(s) referenced in ria.toml env[{key!r}]: {joined}"
            )
        expanded[key] = result
    return expanded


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
    task_toml = task_dir / "task.toml"
    if not task_toml.is_file():
        raise FileNotFoundError(f"not a Harbor task directory (missing {task_toml})")
    data = cast(dict[str, object], tomllib.loads(task_toml.read_text(encoding="utf-8")))
    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        task_id = cast(dict[str, object], metadata).get("task_id")
        if isinstance(task_id, str) and task_id.strip():
            return validate_task_id(task_id)
    return validate_task_id(task_dir.resolve().name)


def format_kwarg(value: str | float | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_harbor_command(
    task_dir: Path,
    job_dir: Path,
    preset: agent_preset,
    *,
    env_backend: str,
    model: str | None,
    effort: str | None,
    base_env: Mapping[str, str],
) -> tuple[list[str], dict[str, str], tuple[str, ...]]:
    cmd = [
        "harbor",
        "run",
        "-p",
        str(task_dir),
        "-o",
        str(job_dir),
        "-a",
        preset.agent,
        "-e",
        env_backend,
    ]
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

    expanded = expand_env(preset.env, base_env)
    child_env = {**base_env, **expanded}
    return cmd, child_env, tuple(sorted(expanded.keys()))


def read_trial_outcome(job_dir: Path) -> tuple[dict[str, object] | None, object]:
    trial_results = sorted(job_dir.glob("*/*/result.json"))
    if not trial_results:
        return None, None
    trial_dir = trial_results[-1].parent
    trial = cast(
        dict[str, object],
        json.loads(trial_results[-1].read_text(encoding="utf-8")),
    )
    exc = trial.get("exception_info")
    reward_path = trial_dir / "verifier" / "reward.json"
    if not reward_path.is_file():
        return None, exc
    reward = cast(
        dict[str, object],
        json.loads(reward_path.read_text(encoding="utf-8")),
    )
    return reward, exc


def safe_staged_qa_dst(tmp_root: str, task_id: str) -> Path:
    root_path = Path(tmp_root).resolve()
    safe_id = validate_task_id(task_id)
    dst = (root_path / safe_id).resolve()
    if dst.parent != root_path:
        raise ValueError(f"QA staging path escaped temporary directory: {dst}")
    return dst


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
    resolved_task = task_dir.resolve()
    task_id = read_task_id(resolved_task)
    project_root = (
        root.resolve() if root is not None else find_project_root(resolved_task)
    )
    cfg = load_config(project_root)
    preset = resolve_preset(agent, cfg)

    dotenv = sanitize_dotenv_for_host(load_dotenv_map(project_root / ".env"))
    base_env = {**dotenv, **os.environ}

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    default_name = f"{task_id}-qa-{stamp}" if qa else f"{task_id}-{stamp}"
    job_dir = (
        into.resolve() if into is not None else project_root / "job" / default_name
    )

    if dry_run:
        target = resolved_task
        if qa:
            with tempfile.TemporaryDirectory(prefix="ria-qa-check-") as tmp_root:
                _ = stage_qa_task(resolved_task, safe_staged_qa_dst(tmp_root, task_id))
        cmd, _, env_keys = build_harbor_command(
            target,
            job_dir,
            preset,
            env_backend=env,
            model=model,
            effort=effort,
            base_env=base_env,
        )
        return run_result(
            command=tuple(cmd),
            job_dir=job_dir,
            env_keys=env_keys,
            returncode=0,
            reward=None,
            exception=None,
        )

    if shutil.which("harbor") is None:
        raise FileNotFoundError("harbor CLI not found on PATH")

    if qa:
        with tempfile.TemporaryDirectory(prefix="ria-qa-") as tmp_root:
            staged_task = stage_qa_task(
                resolved_task, safe_staged_qa_dst(tmp_root, task_id)
            )
            cmd, child_env, env_keys = build_harbor_command(
                staged_task,
                job_dir,
                preset,
                env_backend=env,
                model=model,
                effort=effort,
                base_env=base_env,
            )
            proc = subprocess.run(cmd, env=child_env, check=False)
    else:
        cmd, child_env, env_keys = build_harbor_command(
            resolved_task,
            job_dir,
            preset,
            env_backend=env,
            model=model,
            effort=effort,
            base_env=base_env,
        )
        proc = subprocess.run(cmd, env=child_env, check=False)

    reward, exc = read_trial_outcome(job_dir)
    return run_result(
        command=tuple(cmd),
        job_dir=job_dir,
        env_keys=env_keys,
        returncode=proc.returncode,
        reward=reward,
        exception=exc,
    )


def discover_tests_dir(root: Path) -> Path:
    """Find unique `<root>/<pkg>/test` directory containing `pass` or `fail`."""
    candidates: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name in ("job", "tasks", "dist", "build"):
            continue
        test_dir = child / "test"
        if test_dir.is_dir() and (
            (test_dir / "pass").is_dir() or (test_dir / "fail").is_dir()
        ):
            candidates.append(test_dir)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"no `<pkg>/test/{{pass,fail}}` directory found under {root}; pass --tests"
        )
    joined = ", ".join(str(path) for path in candidates)
    raise ValueError(f"multiple test directories found ({joined}); pass --tests")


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
    raw = reward.get("reward")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    return float(raw)


def format_exception(exc: object) -> str | None:
    if exc is None:
        return None
    if isinstance(exc, dict):
        exc_dict = cast(dict[str, object], exc)
        exc_type = exc_dict.get("exception_type")
        exc_msg = exc_dict.get("exception_message")
        if exc_type is not None:
            return f"{exc_type}: {exc_msg}" if exc_msg else str(exc_type)
        return str(exc_dict)
    return str(exc)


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
    capture_log: bool,
) -> test_case_result:
    staged_task = tmp_base / f"{idx:02d}-{kind}-{script.stem}"
    _ = shutil.copytree(resolved_task, staged_task)
    solve_path = staged_task / "solution" / "solve.sh"
    solve_path.parent.mkdir(parents=True, exist_ok=True)
    _ = solve_path.write_text(
        script.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    solve_path.chmod(0o755)

    case_job_dir = suite_job_dir / f"{kind}-{script.stem}"
    cmd = [
        "harbor",
        "run",
        "-p",
        str(staged_task),
        "-o",
        str(case_job_dir),
        "-a",
        "oracle",
        "-e",
        env,
    ]
    if capture_log:
        case_job_dir.mkdir(parents=True, exist_ok=True)
        with (case_job_dir / "harbor.log").open("w", encoding="utf-8") as log_file:
            proc = subprocess.run(
                cmd,
                env=child_env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
    else:
        proc = subprocess.run(cmd, env=child_env, check=False)

    reward_payload, exc = read_trial_outcome(case_job_dir)
    score = extract_reward_float(reward_payload)
    exc_text = format_exception(exc)
    if proc.returncode != 0 and exc_text is None:
        exc_text = f"harbor exited with code {proc.returncode}"

    expected = 1.0 if kind == "pass" else 0.0
    passed = proc.returncode == 0 and exc is None and score == expected
    return test_case_result(
        kind=kind,
        script=script,
        passed=passed,
        reward=score,
        exception=exc_text,
        job_dir=case_job_dir,
    )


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

    resolved_task = task_dir.resolve()
    task_id = read_task_id(resolved_task)
    project_root = (
        root.resolve() if root is not None else find_project_root(resolved_task)
    )
    tests_dir = (
        tests.resolve() if tests is not None else discover_tests_dir(project_root)
    )
    scripts = collect_test_scripts(tests_dir)

    if shutil.which("harbor") is None:
        raise FileNotFoundError("harbor CLI not found on PATH")

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    suite_job_dir = (
        into.resolve()
        if into is not None
        else project_root / "job" / f"{task_id}-test-{stamp}"
    )

    dotenv = sanitize_dotenv_for_host(load_dotenv_map(project_root / ".env"))
    child_env = {**dotenv, **os.environ}
    workers = min(jobs, len(scripts))
    capture_log = workers > 1

    with tempfile.TemporaryDirectory(prefix="ria-test-") as tmp_root:
        tmp_base = Path(tmp_root)

        def execute(
            entry: tuple[int, tuple[Literal["pass", "fail"], Path]],
        ) -> test_case_result:
            idx, (kind, script) = entry
            return run_one_test_case(
                idx,
                kind,
                script,
                resolved_task=resolved_task,
                tmp_base=tmp_base,
                suite_job_dir=suite_job_dir,
                env=env,
                child_env=child_env,
                capture_log=capture_log,
            )

        indexed = list(enumerate(scripts))
        if workers == 1:
            cases = [execute(entry) for entry in indexed]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                cases = list(pool.map(execute, indexed))

    return test_suite_result(
        task_id=task_id,
        job_dir=suite_job_dir,
        cases=tuple(cases),
    )
