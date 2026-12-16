import os
import stat
import tomllib
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import (
    ClassVar,
    Literal,
    Self,
    cast,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from ria.core.dotenv import parse_dotenv
from ria.core.file_io import (
    open_regular_file_checked,
    read_bounded_text,
)
from ria.core.json_toml import (
    load_task_toml,
    task_id_from_toml,
)
from ria.core.terminal import sanitize_terminal_text
from ria.core.trust import (
    has_unsafe_write_mode,
    max_metadata_file_bytes,
    open_dir_no_symlinks,
    safe_dir_open_flags,
    safe_open_flags,
)
from ria.parse.dockerfile_ref import validate_env_key
from ria.parse.env_policy import is_blocked_host_env_key
from ria.parse.network import validate_allowed_hosts
from ria.run.endpoint import validate_endpoint_env_templates
from ria.run.preset_policy import (
    validate_agent_identifier,
    validate_agent_kwarg,
    validate_effort_value,
    validate_model_name,
)

allowed_env_backends = frozenset({"docker", "modal"})

builtin_agents = frozenset({"oracle", "nop"})

ignored_project_dirs = frozenset({"job", "tasks", "dist", "build"})


class agent_preset(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    agent: str
    model: str | None = None
    effort: str | None = None
    allow_hosts: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    kwargs: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_preset(self) -> Self:
        _ = validate_agent_identifier(self.agent)
        model = self.model
        if model is not None:
            _ = validate_model_name(model)
        effort = self.effort
        if effort is not None:
            _ = validate_effort_value(effort)
        _ = validate_allowed_hosts(self.allow_hosts)
        for key in self.env:
            _ = validate_env_key(key, label="agent preset env var")
        validate_endpoint_env_templates(self.env, label=f"[agent.{self.agent}].env")
        for key, value in self.kwargs.items():
            validate_agent_kwarg(
                self.agent,
                key,
                value,
            )
        return self


class ria_config(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    env: dict[str, str] = Field(default_factory=dict)
    agent: dict[str, agent_preset] = Field(default_factory=dict)

    @model_validator(mode="after")
    def reject_builtin_agent_overrides(self) -> Self:
        for key in self.env:
            _ = validate_env_key(key, label="ria.toml [env] var")
        validate_endpoint_env_templates(self.env, label="ria.toml [env]")
        shadowed = sorted(name for name in self.agent if name in builtin_agents)
        if shadowed:
            joined = ", ".join(shadowed)
            raise ValueError(
                f"ria.toml cannot override built-in agent preset(s): {joined}"
            )
        return self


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
        safe_name = sanitize_terminal_text(self.script.name)
        suffix = (
            f" ({sanitize_terminal_text(self.exception, max_chars=512)})"
            if self.exception
            else ""
        )
        return f"{status}  {self.kind}/{safe_name}  reward={reward_text}{suffix}"


@dataclass(frozen=True, slots=True)
class test_suite_result:
    task_id: str
    job_dir: Path
    cases: tuple[test_case_result, ...]

    @property
    def ok(self) -> bool:
        return all(case.passed for case in self.cases)


@dataclass(frozen=True, slots=True)
class test_script:
    kind: Literal["pass", "fail"]
    path: Path
    content: str


def is_untrusted_ancestor_error(err: BaseException) -> bool:
    return isinstance(err, ValueError) and "untrusted ancestor config" in str(err)


def open_trusted_config_dir_fd(directory: Path, *, context: str) -> tuple[int, Path]:
    if ".." in directory.parts:
        raise ValueError(f"{context} path cannot contain '..': {directory}")
    raw_abs = directory if directory.is_absolute() else (Path.cwd() / directory)
    try:
        dir_fd, canonical = open_dir_no_symlinks(
            raw_abs,
            context=context,
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=True,
        )
    except ValueError as err:
        msg = str(err)
        if "symlink" in msg:
            raise ValueError(
                f"{context} cannot be a symlink or traverse symlinks: {directory} ({msg})"
            ) from err
        if "untrusted" in msg:
            raise ValueError(
                f"untrusted config directory refused: {directory} ({msg})"
            ) from err
        raise
    try:
        if not is_trusted_config_dir_stat(os.fstat(dir_fd), fd=dir_fd):
            raise ValueError(f"untrusted config directory refused: {canonical}")
    except BaseException:
        os.close(dir_fd)
        raise
    return dir_fd, canonical


def is_within_path(candidate: Path, ancestor: Path) -> bool:
    return candidate == ancestor or candidate.is_relative_to(ancestor)


def open_project_root_fd(
    canonical_task: Path, *, cwd: Path | None = None
) -> tuple[int, Path] | None:
    raw_cwd = cwd if cwd is not None else Path.cwd()
    resolved_cwd = raw_cwd.resolve()
    if is_within_path(resolved_cwd, canonical_task):
        raise ValueError(
            f"refusing to run from inside task directory {canonical_task}; pass --root outside the task or run from outside the task"
        )
    base = resolved_cwd if resolved_cwd.is_dir() else resolved_cwd.parent
    for candidate in (base, *base.parents):
        if is_within_path(candidate, canonical_task):
            continue
        cfg_file = candidate / "ria.toml"
        try:
            _ = os.lstat(cfg_file)
        except FileNotFoundError:
            continue
        except OSError as err:
            raise ValueError(f"unreadable ancestor config: {cfg_file}") from err
        try:
            dir_fd, canonical = open_trusted_config_dir_fd(
                candidate, context="ancestor config"
            )
        except (ValueError, OSError) as err:
            raise ValueError(
                f"untrusted ancestor config refused: {cfg_file}; fix owner/permissions or pass --root ({err})"
            ) from err
        try:
            with open_regular_file_checked(
                "ria.toml",
                max_bytes=max_metadata_file_bytes,
                label=str(canonical / "ria.toml"),
                context="ancestor config",
                dir_fd=dir_fd,
            ) as (reader, file_st):
                if not is_trusted_config_file_stat(file_st, fd=reader.fileno()):
                    raise ValueError(
                        f"untrusted ancestor config refused: {cfg_file}; fix owner/permissions or pass --root"
                    )
        except (ValueError, OSError) as err:
            os.close(dir_fd)
            if is_untrusted_ancestor_error(err):
                raise
            raise ValueError(
                f"untrusted ancestor config refused: {cfg_file}; fix owner/permissions or pass --root ({err})"
            ) from err
        except BaseException:
            os.close(dir_fd)
            raise
        return dir_fd, canonical
    return None


def open_explicit_project_root_fd(
    root: Path, *, resolved_task: Path
) -> tuple[int, Path]:
    if root.is_symlink():
        raise ValueError(f"--root cannot be a symlink: {root}")
    dir_fd, canonical = open_trusted_config_dir_fd(root, context="--root")
    try:
        if is_within_path(canonical, resolved_task):
            raise ValueError(f"--root cannot be at or inside task directory: {root}")
        cfg_file = canonical / "ria.toml"
        try:
            with open_regular_file_checked(
                "ria.toml",
                max_bytes=max_metadata_file_bytes,
                label=str(cfg_file),
                context="--root",
                dir_fd=dir_fd,
            ) as (reader, file_st):
                if not is_trusted_config_file_stat(file_st, fd=reader.fileno()):
                    raise ValueError(
                        f"--root must contain a trusted regular ria.toml: {cfg_file}"
                    )
        except FileNotFoundError as err:
            raise ValueError(
                f"--root must contain a trusted regular ria.toml: {cfg_file}"
            ) from err
    except BaseException:
        os.close(dir_fd)
        raise
    return dir_fd, canonical


def sanitize_dotenv_for_host(dotenv: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value for key, value in dotenv.items() if not is_blocked_host_env_key(key)
    }


def read_trusted_config_text_at_fd(
    dir_fd: int,
    directory: Path,
    filename: str,
    *,
    context: str,
) -> str | None:
    if not is_trusted_config_dir_stat(os.fstat(dir_fd), fd=dir_fd):
        raise ValueError(f"untrusted config directory refused: {directory}")
    label = str(directory / filename)
    try:
        with open_regular_file_checked(
            filename,
            max_bytes=max_metadata_file_bytes,
            label=label,
            context=context,
            dir_fd=dir_fd,
        ) as (reader, file_st):
            if not is_trusted_config_file_stat(file_st, fd=reader.fileno()):
                raise ValueError(f"untrusted config file refused: {label}")
            return read_bounded_text(
                reader,
                max_bytes=max_metadata_file_bytes,
                label=label,
                context=context,
            )
    except FileNotFoundError:
        return None


def find_project_root(task_dir: Path, *, cwd: Path | None = None) -> Path | None:
    """Locate repo root containing `ria.toml` strictly from `cwd` and its ancestors."""
    resolved_task = task_dir.resolve()
    opened = open_project_root_fd(resolved_task, cwd=cwd)
    if opened is None:
        return None
    dir_fd, canonical = opened
    os.close(dir_fd)
    return canonical


def validate_explicit_project_root(root: Path, *, resolved_task: Path) -> Path:
    dir_fd, canonical = open_explicit_project_root_fd(root, resolved_task=resolved_task)
    os.close(dir_fd)
    return canonical


def read_trusted_config_text(
    directory: Path,
    filename: str,
    *,
    context: str,
) -> str | None:
    try:
        dir_fd, canonical = open_trusted_config_dir_fd(directory, context=context)
    except FileNotFoundError:
        return None
    try:
        return read_trusted_config_text_at_fd(
            dir_fd,
            canonical,
            filename,
            context=context,
        )
    finally:
        os.close(dir_fd)


def load_dotenv_map(path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env` without mutating `os.environ`."""
    parent_dir = path.parent
    filename = path.name
    text = read_trusted_config_text(
        parent_dir,
        filename,
        context="dotenv",
    )
    if text is None:
        return {}
    return parse_dotenv(text)


def validate_backend_identifier(env_backend: str) -> str:
    if env_backend not in allowed_env_backends:
        allowed = ", ".join(sorted(allowed_env_backends))
        raise ValueError(
            f"invalid Harbor environment backend {env_backend!r}: allowed backends are {allowed}"
        )
    return env_backend


def read_task_id(task_dir: Path) -> str:
    return task_id_from_toml(load_task_toml(task_dir), fallback=task_dir.resolve().name)


def open_task_dir_fd(task_dir: Path) -> tuple[int, Path]:
    if ".." in task_dir.parts:
        raise ValueError(f"task directory path cannot contain '..': {task_dir}")
    raw_abs = task_dir if task_dir.is_absolute() else (Path.cwd() / task_dir)
    try:
        return open_dir_no_symlinks(
            raw_abs,
            context="task directory",
            allow_create=False,
        )
    except FileNotFoundError as err:
        raise FileNotFoundError(
            f"task.toml not found in missing task directory: {task_dir / 'task.toml'}"
        ) from err


def open_config_context(
    stack: ExitStack,
    canonical_task: Path,
    *,
    root: Path | None,
) -> tuple[int | None, Path | None, Path]:
    if root is not None:
        config_fd, config_root = open_explicit_project_root_fd(
            root, resolved_task=canonical_task
        )
        _ = stack.callback(os.close, config_fd)
        return config_fd, config_root, config_root
    opened = open_project_root_fd(canonical_task)
    if opened is not None:
        config_fd, config_root = opened
        _ = stack.callback(os.close, config_fd)
        return config_fd, config_root, config_root
    return None, None, Path.cwd().resolve()


def load_env_lookup_from_fd(
    dir_fd: int | None, project_root: Path | None
) -> dict[str, str]:
    match (dir_fd, project_root):
        case (int() as fd, Path() as root_path):
            raw_dotenv = read_trusted_config_text_at_fd(
                fd,
                root_path,
                ".env",
                context="dotenv",
            )
            dotenv = (
                sanitize_dotenv_for_host(parse_dotenv(raw_dotenv))
                if raw_dotenv is not None
                else {}
            )
        case _:
            dotenv = {}
    safe_os_env = {
        key: value
        for key, value in os.environ.items()
        if not is_blocked_host_env_key(key)
    }
    return {**dotenv, **safe_os_env}


def load_config_from_fd(dir_fd: int, root: Path) -> ria_config:
    text = read_trusted_config_text_at_fd(
        dir_fd,
        root,
        "ria.toml",
        context="toml file",
    )
    if text is None:
        return ria_config()
    return ria_config.model_validate(cast(dict[str, object], tomllib.loads(text)))


def is_trusted_config_file_stat(st: os.stat_result, *, fd: int | None = None) -> bool:
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_nlink == 1
        and not has_unsafe_write_mode(st, fd=fd)
        and st.st_uid == os.geteuid()
    )


def is_trusted_config_dir_stat(st: os.stat_result, *, fd: int | None = None) -> bool:
    return (
        stat.S_ISDIR(st.st_mode)
        and not has_unsafe_write_mode(st, fd=fd)
        and st.st_uid == os.geteuid()
    )


def is_trusted_config_dir(directory: Path) -> bool:
    try:
        fd = os.open(directory, safe_dir_open_flags)
    except OSError:
        return False
    try:
        return is_trusted_config_dir_stat(os.fstat(fd), fd=fd)
    finally:
        os.close(fd)


def resolve_preset(
    name: str,
    cfg: ria_config,
    *,
    searched_cwd: Path | None = None,
) -> agent_preset:
    if name in builtin_agents:
        return agent_preset(agent=name)
    if name in cfg.agent:
        return cfg.agent[name]
    available = sorted({*builtin_agents, *cfg.agent.keys()})
    suffix = (
        f" (no ria.toml found from {searched_cwd}; pass --root DIR)"
        if searched_cwd is not None
        else ""
    )
    raise ValueError(
        f"unknown agent preset {name!r}; available: {', '.join(available)}{suffix}"
    )


def resolve_task_context(
    task_dir: Path, *, root: Path | None
) -> tuple[Path, str, Path | None, Path]:
    task_fd, canonical_task = open_task_dir_fd(task_dir)
    os.close(task_fd)
    task_id = read_task_id(canonical_task)
    if root is not None:
        config_root = validate_explicit_project_root(root, resolved_task=canonical_task)
        return canonical_task, task_id, config_root, config_root
    config_root = find_project_root(canonical_task)
    job_base = config_root if config_root is not None else Path.cwd().resolve()
    return canonical_task, task_id, config_root, job_base


def load_env_lookup(project_root: Path | None) -> dict[str, str]:
    dotenv = (
        sanitize_dotenv_for_host(load_dotenv_map(project_root / ".env"))
        if project_root is not None
        else {}
    )
    safe_os_env = {
        key: value
        for key, value in os.environ.items()
        if not is_blocked_host_env_key(key)
    }
    return {**dotenv, **safe_os_env}


def load_config(root: Path) -> ria_config:
    """Load root-level `ria.toml` if present in a trusted directory."""
    text = read_trusted_config_text(
        root,
        "ria.toml",
        context="toml file",
    )
    if text is None:
        return ria_config()
    return ria_config.model_validate(cast(dict[str, object], tomllib.loads(text)))


def is_trusted_config_file(path: Path) -> bool:
    try:
        fd = os.open(path, safe_open_flags)
    except OSError:
        return False
    try:
        return is_trusted_config_file_stat(os.fstat(fd), fd=fd)
    finally:
        os.close(fd)
