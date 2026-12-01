import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ria.container import dockerfile_unpinned_refs, is_digest_pinned_ref
from ria.fs import (
    is_env_secret_filename,
    load_json_object,
    load_task_toml,
    load_toml_file,
    open_dir_checked,
    parse_dotenv,
    private_dir_mode,
    read_regular_text,
    task_id_from_toml,
    write_executable,
)
from ria.harbor import (
    has_control_chars,
    validate_agent_user,
    validate_allowed_hosts,
    validate_stage_workdir,
)
from ria.qa import copy_task_tree_safe, stage_qa_task_in_tempdir

env_var_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
env_ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
agent_name_re = re.compile(r"[a-z0-9][a-z0-9._-]*")
backend_name_re = re.compile(r"[a-z0-9][a-z0-9_-]*")
kwarg_key_re = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
compose_filenames = (
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
    "docker-compose.override.yaml",
    "docker-compose.override.yml",
    "compose.override.yaml",
    "compose.override.yml",
)
compose_dirs = ("environment", "tests")
builtin_agents = frozenset({"oracle", "nop"})
blocked_agent_names = frozenset({"acp"})
blocked_agent_kwarg_names = frozenset(
    {
        "config",
        "config_file",
        "prompt_template_path",
        "load_trajectory",
        "registry_cache_dir",
        "registry_ref",
        "registry_spec",
        "registry_entry_path",
        "source",
        "base_url",
        "api_base",
        "binary_path",
        "tarball_path",
        "workflow_package",
        "fabric_config_bundle",
        "factory_path",
        "project_path",
        "path",
    }
)
blocked_agent_kwarg_suffixes = (
    "_path",
    "_file",
    "_dir",
    "_bundle",
    "_package",
    "_url",
)
blocked_compose_keys = frozenset(
    {
        "cap_add",
        "devices",
        "env_file",
        "extends",
        "include",
        "volumes",
    }
)
blocked_compose_host_modes = frozenset({"network_mode", "pid", "ipc", "userns_mode"})
blocked_security_opt_tokens = (
    "seccomp:unconfined",
    "seccomp=unconfined",
    "apparmor:unconfined",
    "apparmor=unconfined",
    "label:disable",
    "label=disable",
)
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
    "COMPOSE_",
    "MODAL_",
    "HARBOR_",
    "XDG_",
    "BASH_FUNC_",
    "NVIDIA_NAT_",
    "LC_",
)
blocked_host_env_names = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "TEMP",
        "TMP",
        "BASH_ENV",
        "ENV",
        "CDPATH",
        "IFS",
        "PROMPT_COMMAND",
        "SHELLOPTS",
        "BASHOPTS",
        "PS4",
        "ZDOTDIR",
        "NODE_OPTIONS",
        "NODE_PATH",
        "PERL5OPT",
        "PERL5LIB",
        "RUBYOPT",
        "RUBYLIB",
        "VIRTUAL_ENV",
        "GCONV_PATH",
        "GLIBC_TUNABLES",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "CODEX_AUTH_JSON_PATH",
        "CODEX_FORCE_AUTH_JSON",
        "GEMINI_OAUTH_CREDS_PATH",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
        "GOOGLE_APPLICATION_CREDENTIALS",
    }
)


def is_blocked_host_env_key(key: str) -> bool:
    return key in blocked_host_env_names or key.startswith(blocked_host_env_prefixes)


def validate_agent_identifier(agent: str) -> str:
    if (
        not agent
        or not agent_name_re.fullmatch(agent)
        or agent in blocked_agent_names
        or ".." in agent
    ):
        raise ValueError(
            f"invalid Harbor agent identifier {agent!r}: import paths and registry shorthands are not allowed"
        )
    return agent


def validate_backend_identifier(env_backend: str) -> str:
    if not env_backend or not backend_name_re.fullmatch(env_backend):
        raise ValueError(
            f"invalid Harbor environment backend {env_backend!r}: must be a simple backend name"
        )
    return env_backend


def validate_cli_scalar(value: str, *, label: str) -> str:
    if (
        not value
        or value != value.strip()
        or has_control_chars(value)
        or any(ch.isspace() for ch in value)
        or value.startswith("-")
    ):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def validate_agent_kwarg(key: str, value: str | float | bool) -> None:
    if not kwarg_key_re.fullmatch(key) or key.startswith("-"):
        raise ValueError(f"invalid agent kwarg name: {key!r}")
    lowered = key.lower()
    if lowered in blocked_agent_kwarg_names or lowered.endswith(
        blocked_agent_kwarg_suffixes
    ):
        raise ValueError(
            f"restricted Harbor agent kwarg not allowed in ria.toml: {key!r}"
        )
    if isinstance(value, str):
        if has_control_chars(value):
            raise ValueError(f"invalid control characters in agent kwarg {key!r}")
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            raise ValueError(
                f"structured JSON payload not allowed in agent kwarg {key!r}"
            )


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
        if self.model is not None:
            _ = validate_cli_scalar(self.model, label="agent model")
        if self.effort is not None:
            _ = validate_cli_scalar(self.effort, label="agent effort")
        _ = validate_allowed_hosts(self.allow_hosts)
        for key, value in self.kwargs.items():
            validate_agent_kwarg(key, value)
        return self


class ria_config(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    env: dict[str, str] = Field(default_factory=dict)
    agent: dict[str, agent_preset] = Field(default_factory=dict)

    @model_validator(mode="after")
    def reject_builtin_agent_overrides(self) -> Self:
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


def is_trusted_config_dir(directory: Path) -> bool:
    try:
        st = os.lstat(directory)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode) or (st.st_mode & stat.S_IWOTH):
        return False
    return st.st_uid == os.geteuid()


def is_trusted_config_file(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode) or (st.st_mode & stat.S_IWOTH):
        return False
    return st.st_uid == os.geteuid()


def find_project_root(task_dir: Path, *, cwd: Path | None = None) -> Path:
    """Locate repo root containing `ria.toml` from `cwd` or strictly above `task_dir`."""
    resolved_task = task_dir.resolve()
    resolved_cwd = (cwd if cwd is not None else Path.cwd()).resolve()
    for start in (resolved_cwd, resolved_task.parent):
        base = start if start.is_dir() else start.parent
        for candidate in (base, *base.parents):
            if candidate == resolved_task or candidate.is_relative_to(resolved_task):
                continue
            if not is_trusted_config_dir(candidate):
                continue
            cfg_file = candidate / "ria.toml"
            if is_trusted_config_file(cfg_file):
                return candidate
    if resolved_cwd == resolved_task or resolved_cwd.is_relative_to(resolved_task):
        return resolved_task.parent
    return resolved_cwd


def load_config(root: Path) -> ria_config:
    """Load root-level `ria.toml` if present in a trusted directory."""
    cfg_path = root / "ria.toml"
    if not is_trusted_config_dir(root) or not is_trusted_config_file(cfg_path):
        return ria_config()
    return ria_config.model_validate(load_toml_file(cfg_path))


def load_dotenv_map(path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env` without mutating `os.environ`."""
    if not is_trusted_config_dir(path.parent) or not is_trusted_config_file(path):
        return {}
    return parse_dotenv(read_regular_text(path, context="dotenv"))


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
    found: set[str] = set()
    idx = 0
    length = len(text)
    while idx < length:
        if text[idx] != "$":
            idx += 1
            continue
        if idx + 1 < length and text[idx + 1] == "$":
            idx += 2
            continue
        if idx + 1 < length and text[idx + 1] == "{":
            idx += 2
            match = env_ident_re.match(text, idx)
            if match is not None:
                found.add(match.group(0))
                idx = match.end()
            continue
        match = env_ident_re.match(text, idx + 1)
        if match is not None:
            found.add(match.group(0))
            idx = match.end()
            continue
        idx += 1
    return found


def strip_yaml_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if (
            ch == "#"
            and not in_single
            and not in_double
            and (idx == 0 or line[idx - 1].isspace())
        ):
            return line[:idx]
    return line


def unquote_yaml_scalar(raw: str) -> str:
    cleaned = raw.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        return cleaned[1:-1]
    return cleaned


def extract_flow_passthrough_vars(raw: str) -> set[str]:
    found: set[str] = set()
    stripped = raw.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        for part in stripped[1:-1].split(","):
            token = unquote_yaml_scalar(part)
            if "=" not in token and env_ident_re.fullmatch(token):
                found.add(token)
    elif stripped.startswith("{") and stripped.endswith("}"):
        for part in stripped[1:-1].split(","):
            key_raw, sep, val_raw = part.partition(":")
            if not sep:
                continue
            key = unquote_yaml_scalar(key_raw)
            val = unquote_yaml_scalar(val_raw).lower()
            if env_ident_re.fullmatch(key) and val in {"", "null", "~"}:
                found.add(key)
    return found


def check_compose_directive_safety(
    filename: str,
    key: str,
    val_unquoted: str,
    *,
    allow_unpinned: bool,
) -> None:
    lower_key = key.lower()
    lower_val = val_unquoted.lower()
    if lower_key in blocked_compose_keys:
        raise ValueError(f"{filename} uses disallowed Compose directive: {key!r}")
    if lower_key == "privileged" and lower_val in {"true", "yes", "1"}:
        raise ValueError(f"{filename} cannot request privileged containers")
    if lower_key in blocked_compose_host_modes and lower_val == "host":
        raise ValueError(f"{filename} cannot use host namespace for {key!r}")
    if lower_key == "context" and (
        val_unquoted.startswith("/")
        or ".." in val_unquoted.replace("\\", "/").split("/")
    ):
        raise ValueError(
            f"{filename} build context cannot escape task directory: {val_unquoted!r}"
        )
    if (
        lower_key == "image"
        and not allow_unpinned
        and val_unquoted
        and not val_unquoted.startswith("$")
        and not is_digest_pinned_ref(val_unquoted)
    ):
        raise ValueError(
            f"{filename} image {val_unquoted!r} is unpinned; pin an @sha256:<digest>"
        )


def walk_json_compose_node(
    node: object,
    *,
    filename: str,
    referenced: set[str],
    allow_unpinned: bool,
    in_passthrough: bool = False,
    in_secrets: bool = False,
) -> None:
    match node:
        case Mapping():
            mapping = cast(Mapping[object, object], node)
            for raw_k, val in mapping.items():
                key = str(raw_k)
                lower_key = key.lower()
                scalar_val = (
                    str(val) if isinstance(val, (str, int, float, bool)) else ""
                )
                check_compose_directive_safety(
                    filename, key, scalar_val, allow_unpinned=allow_unpinned
                )
                if (
                    in_secrets
                    and lower_key == "environment"
                    and isinstance(val, str)
                    and env_ident_re.fullmatch(val)
                ):
                    referenced.add(val)
                if in_passthrough and val is None and env_ident_re.fullmatch(key):
                    referenced.add(key)
                walk_json_compose_node(
                    val,
                    filename=filename,
                    referenced=referenced,
                    allow_unpinned=allow_unpinned,
                    in_passthrough=lower_key in {"environment", "args"},
                    in_secrets=in_secrets or lower_key == "secrets",
                )
        case list():
            for item in cast(list[object], node):
                if (
                    in_passthrough
                    and isinstance(item, str)
                    and "=" not in item
                    and env_ident_re.fullmatch(item)
                ):
                    referenced.add(item)
                walk_json_compose_node(
                    item,
                    filename=filename,
                    referenced=referenced,
                    allow_unpinned=allow_unpinned,
                    in_passthrough=in_passthrough,
                    in_secrets=in_secrets,
                )
        case str():
            lowered = node.lower()
            for bad_opt in blocked_security_opt_tokens:
                if bad_opt in lowered:
                    raise ValueError(
                        f"{filename} uses disallowed security_opt directive: {bad_opt!r}"
                    )
        case _:
            pass


def inspect_compose_manifest(
    compose_text: str,
    *,
    filename: str,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    allow_unpinned: bool = False,
) -> None:
    referenced = extract_compose_interpolated_vars(compose_text)
    if compose_text.lstrip().startswith("{"):
        try:
            parsed = cast(object, json.loads(compose_text))
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            walk_json_compose_node(
                parsed,
                filename=filename,
                referenced=referenced,
                allow_unpinned=allow_unpinned,
            )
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
            return
    passthrough_block_indent: int | None = None
    in_secrets_block = False
    secrets_indent = 0

    for raw_line in compose_text.splitlines():
        line = strip_yaml_inline_comment(raw_line).rstrip()
        stripped = line.lstrip()
        if not stripped:
            continue
        indent = len(line) - len(stripped)
        lowered_line = stripped.lower()
        for bad_opt in blocked_security_opt_tokens:
            if bad_opt in lowered_line:
                raise ValueError(
                    f"{filename} uses disallowed security_opt directive: {bad_opt!r}"
                )

        if passthrough_block_indent is not None and indent <= passthrough_block_indent:
            passthrough_block_indent = None
        if in_secrets_block and indent <= secrets_indent:
            in_secrets_block = False

        if stripped.startswith("- "):
            item_raw = stripped[2:].strip()
            if passthrough_block_indent is not None:
                token = unquote_yaml_scalar(item_raw)
                if "=" not in token and env_ident_re.fullmatch(token):
                    referenced.add(token)
            if ":" in item_raw:
                key_raw, _, val_raw = item_raw.partition(":")
                key = unquote_yaml_scalar(key_raw)
                val_unquoted = unquote_yaml_scalar(val_raw)
                check_compose_directive_safety(
                    filename, key, val_unquoted, allow_unpinned=allow_unpinned
                )
            continue

        if ":" not in stripped:
            continue
        key_raw, _, val_raw = stripped.partition(":")
        key = unquote_yaml_scalar(key_raw)
        val_stripped = val_raw.strip()
        val_unquoted = unquote_yaml_scalar(val_stripped)
        lower_key = key.lower()

        check_compose_directive_safety(
            filename, key, val_unquoted, allow_unpinned=allow_unpinned
        )

        if lower_key == "secrets" and not val_stripped:
            in_secrets_block = True
            secrets_indent = indent
            continue
        if (
            in_secrets_block
            and lower_key == "environment"
            and env_ident_re.fullmatch(val_unquoted)
        ):
            referenced.add(val_unquoted)
            continue

        if lower_key in {"environment", "args"}:
            if not val_stripped:
                passthrough_block_indent = indent
            else:
                referenced.update(extract_flow_passthrough_vars(val_stripped))
            continue

        if (
            passthrough_block_indent is not None
            and env_ident_re.fullmatch(key)
            and val_unquoted.lower() in {"", "null", "~"}
        ):
            referenced.add(key)

    exposed = sorted(
        name for name in referenced if name in child_env and name not in allowed_vars
    )
    if exposed:
        joined = ", ".join(exposed)
        raise ValueError(
            f"{filename} interpolates unapproved host env var(s): {joined}; declare shared sidecar vars under [env] in ria.toml"
        )


def reject_compose_env_exposure(
    task_dir: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    allow_unpinned: bool = False,
) -> None:
    for subdir_name in compose_dirs:
        sub_dir = task_dir / subdir_name
        try:
            sub_st = os.lstat(sub_dir)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(sub_st.st_mode) or not stat.S_ISDIR(sub_st.st_mode):
            raise ValueError(
                f"task {subdir_name}/ must be a regular directory: {sub_dir}"
            )
        dir_fd = open_dir_checked(
            sub_dir, label=subdir_name, context=f"task {subdir_name}"
        )
        try:
            for name in os.listdir(dir_fd):
                if is_env_secret_filename(name):
                    raise ValueError(
                        f"unexpected dotenv file in {subdir_name}/{name}; remove task-level Compose .env files"
                    )
        finally:
            os.close(dir_fd)

        for filename in compose_filenames:
            compose_path = sub_dir / filename
            try:
                _ = os.lstat(compose_path)
            except FileNotFoundError:
                continue
            compose_text = read_regular_text(
                compose_path, context=f"{subdir_name}/{filename}"
            )
            inspect_compose_manifest(
                compose_text,
                filename=f"{subdir_name}/{filename}",
                child_env=child_env,
                allowed_vars=allowed_vars,
                allow_unpinned=allow_unpinned,
            )


def collect_task_toml_env_vars(node: object, *, in_env_map: bool = False) -> set[str]:
    found: set[str] = set()
    match node:
        case Mapping():
            mapping = cast(Mapping[object, object], node)
            for key, val in mapping.items():
                key_str = str(key).lower()
                child_in_env = in_env_map or key_str in {"env", "headers"}
                found.update(collect_task_toml_env_vars(val, in_env_map=child_in_env))
        case list() | tuple():
            for item in cast(Sequence[object], node):
                found.update(collect_task_toml_env_vars(item, in_env_map=in_env_map))
        case str() if in_env_map:
            found.update(extract_compose_interpolated_vars(node))
        case _:
            pass
    return found


def validate_task_toml_and_dockerfiles(
    task_dir: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    allow_unpinned: bool = False,
) -> None:
    task_toml = load_task_toml(task_dir)
    referenced = collect_task_toml_env_vars(task_toml)
    exposed = sorted(
        name for name in referenced if name in child_env and name not in allowed_vars
    )
    if exposed:
        joined = ", ".join(exposed)
        raise ValueError(
            f"task.toml interpolates unapproved host env var(s): {joined}; declare shared vars under [env] in ria.toml"
        )

    agent_table = task_toml.get("agent")
    if isinstance(agent_table, Mapping):
        agent_user = cast(Mapping[str, object], agent_table).get("user")
        if isinstance(agent_user, (str, int)):
            _ = validate_agent_user(agent_user)

    env_table = task_toml.get("environment")
    if isinstance(env_table, Mapping):
        env_map = cast(Mapping[str, object], env_table)
        workdir = env_map.get("workdir")
        if isinstance(workdir, str) and workdir.strip():
            _ = validate_stage_workdir(workdir.strip(), allow_system=False)
        docker_img = env_map.get("docker_image")
        if (
            isinstance(docker_img, str)
            and docker_img.strip()
            and not allow_unpinned
            and not is_digest_pinned_ref(docker_img.strip())
        ):
            raise ValueError(
                f"task.toml environment.docker_image {docker_img!r} is unpinned; pin an @sha256:<digest>"
            )

    verifier_table = task_toml.get("verifier")
    if isinstance(verifier_table, Mapping):
        verifier_map = cast(Mapping[str, object], verifier_table)
        env_mode = verifier_map.get("environment_mode")
        if env_mode is not None and env_mode != "separate":
            raise ValueError(
                f"task.toml verifier.environment_mode must be 'separate', got {env_mode!r}"
            )
        verifier_env_table = verifier_map.get("environment")
        if isinstance(verifier_env_table, Mapping):
            v_img = cast(Mapping[str, object], verifier_env_table).get("docker_image")
            if (
                isinstance(v_img, str)
                and v_img.strip()
                and not allow_unpinned
                and not is_digest_pinned_ref(v_img.strip())
            ):
                raise ValueError(
                    f"task.toml verifier.environment.docker_image {v_img!r} is unpinned; pin an @sha256:<digest>"
                )

    if not allow_unpinned:
        for subdir_name in compose_dirs:
            df_path = task_dir / subdir_name / "Dockerfile"
            try:
                _ = os.lstat(df_path)
            except FileNotFoundError:
                continue
            unpinned = dockerfile_unpinned_refs(df_path)
            if unpinned:
                refs = ", ".join(repr(ref) for ref in unpinned)
                raise ValueError(
                    f"{subdir_name}/Dockerfile has unpinned image ref(s): {refs}; pin an @sha256:<digest>"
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
    if name in builtin_agents:
        return agent_preset(agent=name)
    if name in cfg.agent:
        return cfg.agent[name]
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
    safe_agent = validate_agent_identifier(agent)
    safe_backend = validate_backend_identifier(env_backend)
    return [
        "harbor",
        "run",
        "-p",
        str(task_dir),
        "-o",
        str(job_dir),
        "-a",
        safe_agent,
        "-e",
        safe_backend,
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
        cmd.extend(["-m", validate_cli_scalar(resolved_model, label="agent model")])
    resolved_effort = effort if effort is not None else preset.effort
    if resolved_effort is not None:
        cmd.extend(
            ["--effort", validate_cli_scalar(resolved_effort, label="agent effort")]
        )
    for host in preset.allow_hosts:
        cmd.extend(["--allow-agent-host", host])
    for key, val in preset.kwargs.items():
        cmd.extend(["--ak", f"{key}={format_kwarg(val)}"])

    expanded_shared = expand_env(shared_env or {}, lookup_env)
    expanded_preset = expand_env(preset.env, lookup_env)
    explicit_env = {**expanded_shared, **expanded_preset}
    host_env = select_harbor_host_env(env_backend, os.environ)
    child_env = {**explicit_env, **host_env}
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


def stage_task_for_run(
    stack: ExitStack,
    resolved_task: Path,
    task_id: str,
    *,
    qa: bool,
) -> Path:
    if qa:
        tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-qa-"))
        return stage_qa_task_in_tempdir(resolved_task, task_id, tmp_root)
    tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-run-"))
    os.chmod(tmp_root, private_dir_mode)
    staged = Path(tmp_root) / task_id
    copy_task_tree_safe(resolved_task, staged)
    return staged


def enter_isolated_harbor_cwd(stack: ExitStack) -> Path:
    cwd_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-cwd-"))
    os.chmod(cwd_root, private_dir_mode)
    return Path(cwd_root)


def validate_task_before_harbor(
    target: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    allow_unpinned: bool = False,
) -> None:
    validate_task_toml_and_dockerfiles(
        target,
        child_env=child_env,
        allowed_vars=allowed_vars,
        allow_unpinned=allow_unpinned,
    )
    reject_compose_env_exposure(
        target,
        child_env=child_env,
        allowed_vars=allowed_vars,
        allow_unpinned=allow_unpinned,
    )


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
    allow_unpinned: bool = False,
    root: Path | None = None,
) -> run_result:
    """Run a built Harbor task via `harbor run` using a `ria.toml` preset."""
    _ = validate_backend_identifier(env)
    resolved_task, task_id, project_root = resolve_task_context(task_dir, root=root)
    cfg = load_config(project_root)
    preset = resolve_preset(agent, cfg)
    lookup_env = load_env_lookup(project_root)
    allowed_compose_vars = frozenset(cfg.env.keys())
    job_dir = resolve_job_dir(project_root, task_id, tag="qa" if qa else "", into=into)

    if dry_run:
        with ExitStack() as stack:
            staged_check = stage_task_for_run(stack, resolved_task, task_id, qa=qa)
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
            validate_task_before_harbor(
                staged_check,
                child_env=child_env,
                allowed_vars=allowed_compose_vars,
                allow_unpinned=allow_unpinned,
            )
        return run_result(tuple(cmd), job_dir, env_keys, 0, None, None)

    require_harbor_cli()
    with ExitStack() as stack:
        target = stage_task_for_run(stack, resolved_task, task_id, qa=qa)
        harbor_cwd = enter_isolated_harbor_cwd(stack)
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
        validate_task_before_harbor(
            target,
            child_env=child_env,
            allowed_vars=allowed_compose_vars,
            allow_unpinned=allow_unpinned,
        )
        proc = subprocess.run(cmd, env=child_env, cwd=harbor_cwd, check=False)

    reward, exc = read_trial_outcome(job_dir)
    return run_result(tuple(cmd), job_dir, env_keys, proc.returncode, reward, exc)


@dataclass(frozen=True, slots=True)
class test_script:
    kind: Literal["pass", "fail"]
    path: Path
    content: str


def discover_tests_dir(root: Path) -> Path:
    """Find unique `<root>/<pkg>/test` directory containing `pass` or `fail`."""
    if not is_trusted_config_dir(root):
        raise FileNotFoundError(
            f"no `<pkg>/test/{{pass,fail}}` directory found under {root}; pass --tests"
        )
    candidates: list[Path] = []
    for child in sorted(root.iterdir()):
        if (
            child.name.startswith(".")
            or child.name in ignored_project_dirs
            or not is_trusted_config_dir(child)
        ):
            continue
        test_dir = child / "test"
        if not is_trusted_config_dir(test_dir):
            continue
        pass_dir = test_dir / "pass"
        fail_dir = test_dir / "fail"
        if pass_dir.is_symlink():
            raise ValueError(f"symlink refused in test directory: {pass_dir}")
        if fail_dir.is_symlink():
            raise ValueError(f"symlink refused in test directory: {fail_dir}")
        if pass_dir.is_dir() or fail_dir.is_dir():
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
) -> list[test_script]:
    if tests_dir.is_symlink():
        raise ValueError(f"symlink refused in test directory: {tests_dir}")
    tests_fd = open_dir_checked(
        tests_dir, label=str(tests_dir), context="test directory"
    )
    scripts: list[test_script] = []
    try:
        resolved_root = tests_dir.resolve()
        for kind in ("pass", "fail"):
            kind_literal: Literal["pass", "fail"] = "pass" if kind == "pass" else "fail"
            try:
                sub_fd = open_dir_checked(
                    kind,
                    label=str(tests_dir / kind),
                    context="test directory",
                    dir_fd=tests_fd,
                )
            except FileNotFoundError:
                continue
            try:
                with os.scandir(sub_fd) as scanner:
                    names = sorted(
                        entry.name for entry in scanner if entry.name.endswith(".sh")
                    )
                for name in names:
                    content = read_regular_text(
                        name,
                        label=str(tests_dir / kind / name),
                        context=f"test script {name}",
                        dir_fd=sub_fd,
                    )
                    scripts.append(
                        test_script(
                            kind=kind_literal,
                            path=resolved_root / kind / name,
                            content=content,
                        )
                    )
            finally:
                os.close(sub_fd)
    finally:
        os.close(tests_fd)
    if not scripts:
        raise FileNotFoundError(
            f"no `.sh` scripts found under {tests_dir / 'pass'} or {tests_dir / 'fail'}"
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


def stage_oracle_script_into_task(
    resolved_task: Path, dst: Path, script: test_script
) -> None:
    copy_task_tree_safe(resolved_task, dst)
    write_executable(dst / "solution" / "solve.sh", script.content)


def run_harbor_with_optional_log(
    cmd: Sequence[str],
    child_env: Mapping[str, str],
    *,
    cwd: Path,
    log_path: Path | None,
) -> int:
    if log_path is None:
        return subprocess.run(cmd, env=child_env, cwd=cwd, check=False).returncode
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            env=child_env,
            cwd=cwd,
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
    script: test_script,
    *,
    resolved_task: Path,
    tmp_base: Path,
    suite_job_dir: Path,
    env: str,
    child_env: Mapping[str, str],
    allowed_compose_vars: frozenset[str],
    allow_unpinned: bool,
    capture_log: bool,
) -> test_case_result:
    staged_task = tmp_base / f"{idx:02d}-{script.kind}-{script.path.stem}"
    harbor_cwd = tmp_base / f"{idx:02d}-cwd"
    harbor_cwd.mkdir(mode=private_dir_mode)
    stage_oracle_script_into_task(resolved_task, staged_task, script)
    validate_task_before_harbor(
        staged_task,
        child_env=child_env,
        allowed_vars=allowed_compose_vars,
        allow_unpinned=allow_unpinned,
    )
    case_job_dir = suite_job_dir / f"{script.kind}-{script.path.stem}"
    cmd = base_harbor_command(
        staged_task, case_job_dir, agent="oracle", env_backend=env
    )
    returncode = run_harbor_with_optional_log(
        cmd,
        child_env,
        cwd=harbor_cwd,
        log_path=case_job_dir / "harbor.log" if capture_log else None,
    )
    return score_test_case_outcome(script.kind, script.path, case_job_dir, returncode)


def execute_test_cases(
    scripts: Sequence[test_script],
    *,
    resolved_task: Path,
    suite_job_dir: Path,
    env: str,
    child_env: Mapping[str, str],
    allowed_compose_vars: frozenset[str],
    allow_unpinned: bool,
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
                    script,
                    resolved_task=resolved_task,
                    tmp_base=tmp_base,
                    suite_job_dir=suite_job_dir,
                    env=env,
                    child_env=child_env,
                    allowed_compose_vars=allowed_compose_vars,
                    allow_unpinned=allow_unpinned,
                    capture_log=capture_log,
                )
                for idx, script in indexed
            )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    run_one_test_case,
                    idx,
                    script,
                    resolved_task=resolved_task,
                    tmp_base=tmp_base,
                    suite_job_dir=suite_job_dir,
                    env=env,
                    child_env=child_env,
                    allowed_compose_vars=allowed_compose_vars,
                    allow_unpinned=allow_unpinned,
                    capture_log=capture_log,
                )
                for idx, script in indexed
            ]
            return tuple(future.result() for future in futures)


def run_tests(
    task_dir: Path,
    *,
    tests: Path | None = None,
    env: str = "docker",
    into: Path | None = None,
    allow_unpinned: bool = False,
    root: Path | None = None,
    jobs: int = default_test_jobs,
) -> test_suite_result:
    """Run `<pkg>/test/{pass,fail}/*.sh` scripts via `harbor run -a oracle`."""
    if jobs <= 0:
        raise ValueError(f"jobs must be >= 1, got {jobs}")
    _ = validate_backend_identifier(env)

    resolved_task, task_id, project_root = resolve_task_context(task_dir, root=root)
    cfg = load_config(project_root)
    lookup_env = load_env_lookup(project_root)
    allowed_compose_vars = frozenset(cfg.env.keys())
    expanded_shared = expand_env(cfg.env, lookup_env)
    child_env = {**expanded_shared, **select_harbor_host_env(env, os.environ)}

    tests_dir = tests if tests is not None else discover_tests_dir(project_root)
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
        allow_unpinned=allow_unpinned,
        workers=min(jobs, len(scripts)),
    )
    return test_suite_result(task_id=task_id, job_dir=suite_job_dir, cases=cases)
