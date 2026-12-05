import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import ClassVar, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ria.container import (
    dockerfile_unpinned_refs,
    dockerfile_unpinned_refs_text,
    is_digest_pinned_ref,
)
from ria.fs import (
    has_unsafe_write_mode,
    is_env_secret_filename,
    load_json_object,
    load_task_toml,
    max_metadata_file_bytes,
    open_dir_checked,
    open_regular_file_checked,
    parse_dotenv,
    private_dir_mode,
    read_bounded_text,
    read_regular_text,
    task_id_from_toml,
    write_executable,
)
from ria.harbor import (
    default_agent_workdir,
    has_control_chars,
    validate_agent_user,
    validate_allowed_hosts,
    validate_stage_user,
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
        "dangerously_bypass_hook_trust",
        "fabric_python",
        "fabric_model_api_key_env",
    }
)
blocked_agent_kwarg_suffixes = (
    "_path",
    "_paths",
    "_file",
    "_dir",
    "_bundle",
    "_package",
    "_url",
    "_source",
    "_repo",
    "_command",
    "_descriptor",
    "_api_key_env",
)
blocked_compose_keys = frozenset(
    {
        "cap_add",
        "cgroup_parent",
        "configs",
        "device_cgroup_rules",
        "env_file",
        "extends",
        "extra_hosts",
        "include",
        "network_mode",
        "networks",
        "post_start",
        "pre_stop",
        "runtime",
        "secrets",
        "security_opt",
        "sysctls",
        "use_api_socket",
        "volumes",
        "volumes_from",
    }
)
blocked_compose_namespace_keys = frozenset(
    {"pid", "ipc", "uts", "cgroup", "userns_mode"}
)
service_ports_path_depth = 3
min_compose_port = 1
max_compose_port = 65_535
compose_loopback_ips = frozenset({"127.0.0.1", "::1"})
compose_port_protocols = frozenset({"tcp", "udp"})
allowed_compose_port_keys = frozenset({"host_ip", "published", "target", "protocol"})
compose_port_digits_re = re.compile(r"[1-9][0-9]*")
compose_loopback_port_re = re.compile(
    r"^(?:127\.0\.0\.1|\[::1\]):([1-9][0-9]*):([1-9][0-9]*)(?:/(tcp|udp))?$"
)
yaml_forbidden_leading_chars = frozenset("&*!%@`|>")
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
    "AWS_",
    "SSH_",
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
        "NODE_EXTRA_CA_CERTS",
        "PERL5OPT",
        "PERL5LIB",
        "RUBYOPT",
        "RUBYLIB",
        "JAVA_TOOL_OPTIONS",
        "_JAVA_OPTIONS",
        "JDK_JAVA_OPTIONS",
        "VIRTUAL_ENV",
        "GCONV_PATH",
        "GLIBC_TUNABLES",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "SSLKEYLOGFILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "CURL_HOME",
        "NETRC",
        "HOSTALIASES",
        "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH",
        "KUBECONFIG",
        "SBX_TOKEN_FILE",
        "RUNTA_CONFIG",
        "SWEAGENT_CONFIG",
        "VIBE_API_KEY_ENV",
        "ANTIGRAVITY_SDK_WHEEL_PATH",
        "CODEX_AUTH_JSON_PATH",
        "CODEX_FORCE_AUTH_JSON",
        "GEMINI_OAUTH_CREDS_PATH",
        "GEMINI_FORCE_OAUTH",
        "CLAUDE_FORCE_OAUTH",
        "CLAUDE_CONFIG_DIR",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GOOGLE_APPLICATION_CREDENTIALS",
    }
)


def is_blocked_host_env_key(key: str) -> bool:
    upper = key.upper()
    return (
        key in blocked_host_env_names
        or upper in blocked_host_env_names
        or key.startswith(blocked_host_env_prefixes)
        or upper.startswith(blocked_host_env_prefixes)
    )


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
    normalized = key.lower().replace("-", "_")
    if normalized in blocked_agent_kwarg_names or normalized.endswith(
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


def is_trusted_config_dir_stat(st: os.stat_result) -> bool:
    return (
        stat.S_ISDIR(st.st_mode)
        and not has_unsafe_write_mode(st)
        and st.st_uid == os.geteuid()
    )


def is_trusted_config_file_stat(st: os.stat_result) -> bool:
    return (
        stat.S_ISREG(st.st_mode)
        and not has_unsafe_write_mode(st)
        and st.st_uid == os.geteuid()
    )


def is_trusted_config_dir(directory: Path) -> bool:
    try:
        st = os.lstat(directory)
    except OSError:
        return False
    return is_trusted_config_dir_stat(st)


def is_trusted_config_file(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return is_trusted_config_file_stat(st)


def read_trusted_config_text(
    directory: Path,
    filename: str,
    *,
    context: str,
) -> str | None:
    try:
        dir_fd = open_dir_checked(directory, label=str(directory), context=context)
    except (FileNotFoundError, ValueError, OSError):
        return None
    try:
        if not is_trusted_config_dir_stat(os.fstat(dir_fd)):
            return None
        label = str(directory / filename)
        try:
            with open_regular_file_checked(
                filename,
                max_bytes=max_metadata_file_bytes,
                label=label,
                context=context,
                dir_fd=dir_fd,
            ) as (reader, file_st):
                if not is_trusted_config_file_stat(file_st):
                    return None
                return read_bounded_text(
                    reader,
                    max_bytes=max_metadata_file_bytes,
                    label=label,
                    context=context,
                )
        except FileNotFoundError:
            return None
        except ValueError as err:
            msg = str(err)
            if (
                "symlink refused" in msg
                or "special file refused" in msg
                or "hardlink refused" in msg
            ):
                return None
            raise
    finally:
        os.close(dir_fd)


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
    text = read_trusted_config_text(root, "ria.toml", context="toml file")
    if text is None:
        return ria_config()
    return ria_config.model_validate(cast(dict[str, object], tomllib.loads(text)))


def load_dotenv_map(path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env` without mutating `os.environ`."""
    text = read_trusted_config_text(path.parent, path.name, context="dotenv")
    if text is None:
        return {}
    return parse_dotenv(text)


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


def strip_yaml_inline_comment(line: str, *, filename: str) -> str:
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
    if in_single or in_double or escaped:
        raise ValueError(f"{filename} contains unterminated quoted string")
    return line


def split_yaml_flow_items(inner: str, *, filename: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == "'":
            in_single = True
            buf.append(ch)
        elif ch in {"[", "]", "{", "}"}:
            raise ValueError(f"{filename} uses unsupported nested YAML flow syntax")
        elif ch == ",":
            items.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if in_single or in_double or escaped:
        raise ValueError(f"{filename} contains unterminated quoted string in flow list")
    if buf:
        items.append("".join(buf))
    return items


def find_yaml_mapping_colon(text: str) -> int | None:
    in_single = False
    in_double = False
    escaped = False
    n = len(text)
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == ":" and (idx + 1 == n or text[idx + 1].isspace()):
            return idx
    return None


def parse_yaml_single_quoted(raw: str, *, filename: str) -> str:
    if len(raw) < 2 or not raw.endswith("'"):
        raise ValueError(f"{filename} has invalid single-quoted YAML string: {raw!r}")
    inner = raw[1:-1]
    out: list[str] = []
    idx = 0
    while idx < len(inner):
        if inner[idx] == "'":
            if idx + 1 < len(inner) and inner[idx + 1] == "'":
                out.append("'")
                idx += 2
                continue
            raise ValueError(
                f"{filename} has unescaped quote in single-quoted YAML string: {raw!r}"
            )
        out.append(inner[idx])
        idx += 1
    return "".join(out)


def parse_yaml_scalar(
    raw: str, *, filename: str, allow_flow_list: bool = True
) -> object:
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned == "{}":
        return {}
    if cleaned.startswith('"'):
        try:
            decoded = cast(object, json.loads(cleaned))
        except json.JSONDecodeError as err:
            raise ValueError(
                f"{filename} uses unsupported YAML double-quoted string syntax: {cleaned!r}"
            ) from err
        if not isinstance(decoded, str):
            raise ValueError(f"{filename} invalid quoted YAML scalar: {cleaned!r}")
        return decoded
    if cleaned.startswith("'"):
        return parse_yaml_single_quoted(cleaned, filename=filename)
    if cleaned.startswith("["):
        if not allow_flow_list or not cleaned.endswith("]"):
            raise ValueError(
                f"{filename} uses unsupported multiline or nested YAML flow list"
            )
        inner = cleaned[1:-1].strip()
        if not inner:
            return []
        return [
            parse_yaml_scalar(part, filename=filename, allow_flow_list=False)
            for part in split_yaml_flow_items(inner, filename=filename)
        ]
    if any(ch in cleaned for ch in ("{", "}", "[", "]")):
        raise ValueError(f"{filename} uses unsupported YAML flow syntax: {cleaned!r}")
    if cleaned[0] in yaml_forbidden_leading_chars:
        raise ValueError(
            f"{filename} uses unsupported YAML anchor/alias/tag/block syntax: {cleaned!r}"
        )
    if cleaned in {"---", "..."}:
        raise ValueError(f"{filename} uses unsupported multi-document YAML marker")
    lowered = cleaned.lower()
    if lowered in {"null", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if cleaned.isdigit() or (cleaned.startswith("-") and cleaned[1:].isdigit()):
        return int(cleaned)
    return cleaned


def preprocess_yaml_lines(text: str, *, filename: str) -> list[tuple[int, str]]:
    clean_text = text.removeprefix("\ufeff")
    raw_lines = clean_text.splitlines()
    lines: list[tuple[int, str]] = []
    seen_content = False
    for raw_line in raw_lines:
        stripped_no_comment = strip_yaml_inline_comment(
            raw_line, filename=filename
        ).rstrip()
        if not stripped_no_comment.strip():
            continue
        lead_len = len(stripped_no_comment) - len(stripped_no_comment.lstrip(" "))
        if "\t" in stripped_no_comment[:lead_len] or stripped_no_comment[
            lead_len:
        ].startswith("\t"):
            raise ValueError(f"{filename} uses tabs in YAML indentation")
        content = stripped_no_comment[lead_len:]
        if not seen_content and lead_len == 0 and content == "---":
            seen_content = True
            continue
        seen_content = True
        if content in {"---", "..."}:
            raise ValueError(f"{filename} uses unsupported multi-document YAML marker")
        if content == "?" or content.startswith("? "):
            raise ValueError(f"{filename} uses unsupported explicit YAML mapping key")
        lines.append((lead_len, content))
    return lines


def parse_yaml_key(raw_key: str, *, filename: str) -> str:
    parsed = parse_yaml_scalar(raw_key, filename=filename, allow_flow_list=False)
    if not isinstance(parsed, str) or not parsed:
        raise ValueError(f"{filename} has invalid YAML mapping key: {raw_key!r}")
    if parsed == "<<":
        raise ValueError(f"{filename} uses unsupported YAML merge key '<<'")
    return parsed


def parse_yaml_sequence(
    lines: list[tuple[int, str]],
    idx: int,
    seq_indent: int,
    *,
    filename: str,
) -> tuple[list[object], int]:
    items: list[object] = []
    n = len(lines)
    while idx < n:
        indent, content = lines[idx]
        if indent < seq_indent:
            break
        if indent > seq_indent:
            raise ValueError(f"{filename} has unexpected YAML sequence indentation")
        if content != "-" and not content.startswith("- "):
            break
        rest = content[1:]
        if not rest.strip():
            idx += 1
            if idx < n and lines[idx][0] > seq_indent:
                child, idx = parse_yaml_block(
                    lines, idx, lines[idx][0], filename=filename
                )
                items.append(child)
            else:
                items.append(None)
            continue
        pad_after_dash = len(rest) - len(rest.lstrip(" "))
        item_text = rest[pad_after_dash:]
        item_indent = seq_indent + 1 + pad_after_dash
        colon = find_yaml_mapping_colon(item_text)
        if colon is not None:
            key = parse_yaml_key(item_text[:colon], filename=filename)
            val_raw = item_text[colon + 1 :].strip()
            idx += 1
            entry_map: dict[str, object] = {}
            if val_raw:
                entry_map[key] = parse_yaml_scalar(val_raw, filename=filename)
            elif idx < n and lines[idx][0] > item_indent:
                entry_map[key], idx = parse_yaml_block(
                    lines, idx, lines[idx][0], filename=filename
                )
            elif (
                idx < n
                and lines[idx][0] == item_indent
                and (lines[idx][1] == "-" or lines[idx][1].startswith("- "))
            ):
                entry_map[key], idx = parse_yaml_sequence(
                    lines, idx, item_indent, filename=filename
                )
            else:
                entry_map[key] = None
            if (
                idx < n
                and lines[idx][0] == item_indent
                and not (lines[idx][1] == "-" or lines[idx][1].startswith("- "))
            ):
                more, idx = parse_yaml_mapping(
                    lines, idx, item_indent, filename=filename
                )
                for mk, mv in more.items():
                    if mk in entry_map:
                        raise ValueError(f"{filename} has duplicate YAML key: {mk!r}")
                    entry_map[mk] = mv
            items.append(entry_map)
            continue
        items.append(parse_yaml_scalar(item_text, filename=filename))
        idx += 1
    return items, idx


def parse_yaml_mapping(
    lines: list[tuple[int, str]],
    idx: int,
    map_indent: int,
    *,
    filename: str,
) -> tuple[dict[str, object], int]:
    mapping: dict[str, object] = {}
    n = len(lines)
    while idx < n:
        indent, content = lines[idx]
        if indent < map_indent:
            break
        if indent > map_indent:
            raise ValueError(f"{filename} has unexpected YAML mapping indentation")
        if content == "-" or content.startswith("- "):
            break
        colon = find_yaml_mapping_colon(content)
        if colon is None:
            raise ValueError(
                f"{filename} uses unsupported YAML syntax (expected key: value): {content!r}"
            )
        key = parse_yaml_key(content[:colon], filename=filename)
        if key in mapping:
            raise ValueError(f"{filename} has duplicate YAML key: {key!r}")
        val_raw = content[colon + 1 :].strip()
        idx += 1
        if val_raw:
            mapping[key] = parse_yaml_scalar(val_raw, filename=filename)
        elif idx < n and lines[idx][0] > map_indent:
            mapping[key], idx = parse_yaml_block(
                lines, idx, lines[idx][0], filename=filename
            )
        elif (
            idx < n
            and lines[idx][0] == map_indent
            and (lines[idx][1] == "-" or lines[idx][1].startswith("- "))
        ):
            mapping[key], idx = parse_yaml_sequence(
                lines, idx, map_indent, filename=filename
            )
        else:
            mapping[key] = None
    return mapping, idx


def parse_yaml_block(
    lines: list[tuple[int, str]],
    idx: int,
    block_indent: int,
    *,
    filename: str,
) -> tuple[object, int]:
    _, content = lines[idx]
    if content == "-" or content.startswith("- "):
        return parse_yaml_sequence(lines, idx, block_indent, filename=filename)
    return parse_yaml_mapping(lines, idx, block_indent, filename=filename)


def try_extract_json_compose_body(text: str) -> str | None:
    clean_text = text.removeprefix("\ufeff")
    raw_lines = clean_text.splitlines()
    idx = 0
    seen_doc_marker = False
    while idx < len(raw_lines):
        stripped = raw_lines[idx].strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if not seen_doc_marker and stripped == "---":
            seen_doc_marker = True
            idx += 1
            continue
        break
    rest = "\n".join(raw_lines[idx:]).strip()
    if rest.startswith("{"):
        return rest
    return None


def parse_compose_manifest(compose_text: str, *, filename: str) -> dict[str, object]:
    json_body = try_extract_json_compose_body(compose_text)
    if json_body is not None:
        try:
            parsed = cast(object, json.loads(json_body))
        except json.JSONDecodeError as err:
            raise ValueError(f"{filename} is not valid JSON Compose manifest") from err
        if not isinstance(parsed, dict):
            raise ValueError(f"{filename} root must be a mapping")
        return cast(dict[str, object], parsed)

    lines = preprocess_yaml_lines(compose_text, filename=filename)
    if not lines:
        return {}
    root_indent = lines[0][0]
    root, next_idx = parse_yaml_block(lines, 0, root_indent, filename=filename)
    if next_idx != len(lines):
        raise ValueError(f"{filename} contains unexpected trailing YAML content")
    if not isinstance(root, dict):
        raise TypeError(f"{filename} root must be a mapping")
    return cast(dict[str, object], root)


def validate_compose_local_path(raw: str, *, filename: str, label: str) -> str:
    cleaned = raw.strip()
    if (
        not cleaned
        or cleaned != raw
        or has_control_chars(cleaned)
        or cleaned.startswith(("/", "git@"))
        or "\\" in cleaned
        or "://" in cleaned
        or "$" in cleaned
    ):
        raise ValueError(f"{filename} {label} must stay inside task directory: {raw!r}")
    parts = cleaned.split("/")
    if ".." in parts:
        raise ValueError(f"{filename} {label} cannot escape task directory: {raw!r}")
    return cleaned


gpu_devices_path_depth = 6


def is_gpu_reservation_devices_path(path: tuple[str, ...]) -> bool:
    return (
        len(path) == gpu_devices_path_depth
        and path[0] == "services"
        and path[2:] == ("deploy", "resources", "reservations", "devices")
    )


def is_service_ports_path(path: tuple[str, ...]) -> bool:
    return (
        len(path) == service_ports_path_depth
        and path[0] == "services"
        and path[2] == "ports"
    )


def validate_compose_port_number(raw: object, *, filename: str, field: str) -> int:
    match raw:
        case bool():
            pass
        case int() as port if min_compose_port <= port <= max_compose_port:
            return port
        case str() as text if compose_port_digits_re.fullmatch(text):
            port = int(text)
            if min_compose_port <= port <= max_compose_port:
                return port
        case _:
            pass
    raise ValueError(
        f"{filename} ports {field} must be a single numeric port in {min_compose_port}..{max_compose_port}: {raw!r}"
    )


def validate_compose_port_entry(entry: object, *, filename: str) -> None:
    match entry:
        case str() as spec:
            matched = compose_loopback_port_re.fullmatch(spec)
            if matched is None:
                raise ValueError(
                    f"{filename} ports entry must bind explicit loopback host_ip with single numeric ports: {spec!r}"
                )
            _ = validate_compose_port_number(
                matched.group(1), filename=filename, field="published"
            )
            _ = validate_compose_port_number(
                matched.group(2), filename=filename, field="target"
            )
        case Mapping():
            port_map = cast(Mapping[object, object], entry)
            for raw_key in port_map:
                if (
                    not isinstance(raw_key, str)
                    or raw_key not in allowed_compose_port_keys
                ):
                    raise ValueError(
                        f"{filename} ports entry uses disallowed field: {raw_key!r}"
                    )
            host_ip = port_map.get("host_ip")
            if not isinstance(host_ip, str) or host_ip not in compose_loopback_ips:
                raise ValueError(
                    f"{filename} ports entry must bind explicit loopback host_ip: {host_ip!r}"
                )
            _ = validate_compose_port_number(
                port_map.get("published"), filename=filename, field="published"
            )
            _ = validate_compose_port_number(
                port_map.get("target"), filename=filename, field="target"
            )
            protocol = port_map.get("protocol")
            if protocol is not None and (
                not isinstance(protocol, str) or protocol not in compose_port_protocols
            ):
                raise ValueError(
                    f"{filename} ports entry has unsupported protocol: {protocol!r}"
                )
        case _:
            raise ValueError(
                f"{filename} ports entry must be explicit loopback string or mapping: {entry!r}"
            )


def validate_compose_ports(
    val: object, *, filename: str, path: tuple[str, ...]
) -> None:
    if not is_service_ports_path(path):
        raise ValueError(f"{filename} uses disallowed Compose directive: 'ports'")
    if not isinstance(val, list):
        raise TypeError(f"{filename} ports must be a list")
    for entry in cast(list[object], val):
        validate_compose_port_entry(entry, filename=filename)


def inspect_compose_build_value(
    val: object,
    *,
    filename: str,
    allow_unpinned: bool,
    custom_dockerfiles: list[tuple[str, str]],
) -> None:
    if isinstance(val, str):
        ctx = validate_compose_local_path(val, filename=filename, label="build context")
        if ctx != ".":
            custom_dockerfiles.append((ctx, "Dockerfile"))
        return
    if not isinstance(val, Mapping):
        raise TypeError(f"{filename} build directive must be a path or mapping")
    build_map = cast(Mapping[object, object], val)
    raw_ctx = build_map.get("context", ".")
    if not isinstance(raw_ctx, str):
        raise TypeError(f"{filename} build.context must be a string path")
    ctx = validate_compose_local_path(raw_ctx, filename=filename, label="build.context")
    raw_df = build_map.get("dockerfile")
    if raw_df is not None:
        if not isinstance(raw_df, str):
            raise TypeError(f"{filename} build.dockerfile must be a string path")
        df_rel = validate_compose_local_path(
            raw_df, filename=filename, label="build.dockerfile"
        )
        custom_dockerfiles.append((ctx, df_rel))
    elif ctx != ".":
        custom_dockerfiles.append((ctx, "Dockerfile"))
    raw_inline = build_map.get("dockerfile_inline")
    if raw_inline is not None:
        if not isinstance(raw_inline, str):
            raise TypeError(f"{filename} build.dockerfile_inline must be a string")
        if not allow_unpinned:
            unpinned = dockerfile_unpinned_refs_text(raw_inline)
            if unpinned:
                refs = ", ".join(repr(ref) for ref in unpinned)
                raise ValueError(
                    f"{filename} build.dockerfile_inline has unpinned image ref(s): {refs}; pin an @sha256:<digest>"
                )
    raw_extra_ctx = build_map.get("additional_contexts")
    if raw_extra_ctx is not None:
        if isinstance(raw_extra_ctx, Mapping):
            for target in cast(Mapping[object, object], raw_extra_ctx).values():
                if not isinstance(target, str):
                    raise TypeError(
                        f"{filename} build.additional_contexts entries must be local paths"
                    )
                _ = validate_compose_local_path(
                    target, filename=filename, label="build.additional_contexts"
                )
        elif isinstance(raw_extra_ctx, list):
            for entry in cast(list[object], raw_extra_ctx):
                if not isinstance(entry, str) or "=" not in entry:
                    raise ValueError(
                        f"{filename} build.additional_contexts entries must be name=path"
                    )
                _, target = entry.split("=", 1)
                _ = validate_compose_local_path(
                    target, filename=filename, label="build.additional_contexts"
                )
        else:
            raise TypeError(
                f"{filename} build.additional_contexts must be a mapping or list"
            )


def walk_compose_ast(
    node: object,
    *,
    filename: str,
    referenced: set[str],
    custom_dockerfiles: list[tuple[str, str]],
    allow_unpinned: bool,
    path: tuple[str, ...] = (),
    in_passthrough: bool = False,
) -> None:
    match node:
        case Mapping():
            mapping = cast(Mapping[object, object], node)
            if path == ("services",) and any(str(k).lower() == "main" for k in mapping):
                raise ValueError(
                    f"{filename} cannot override reserved Harbor service 'main'"
                )
            for raw_k, val in mapping.items():
                key = str(raw_k)
                lower_key = key.lower()
                child_path = (*path, lower_key)
                referenced.update(extract_compose_interpolated_vars(key))

                if lower_key in blocked_compose_keys:
                    raise ValueError(
                        f"{filename} uses disallowed Compose directive: {key!r}"
                    )
                if lower_key == "devices" and not is_gpu_reservation_devices_path(
                    child_path
                ):
                    raise ValueError(
                        f"{filename} uses disallowed Compose directive: {key!r}"
                    )
                if lower_key == "ports":
                    validate_compose_ports(val, filename=filename, path=child_path)
                if lower_key == "privileged" and (
                    val is True
                    or (
                        isinstance(val, (str, int))
                        and str(val).strip().lower() in {"true", "yes", "1"}
                    )
                ):
                    raise ValueError(f"{filename} cannot request privileged containers")
                if lower_key in blocked_compose_namespace_keys and val is not None:
                    val_str = str(val).strip().lower()
                    if val_str == "host" or val_str.startswith(
                        ("service:", "container:")
                    ):
                        raise ValueError(
                            f"{filename} cannot share host or container namespace for {key!r}: {val!r}"
                        )
                if lower_key == "build":
                    inspect_compose_build_value(
                        val,
                        filename=filename,
                        allow_unpinned=allow_unpinned,
                        custom_dockerfiles=custom_dockerfiles,
                    )
                if lower_key == "image" and not allow_unpinned:
                    if not isinstance(val, str) or not val.strip():
                        raise ValueError(
                            f"{filename} image must be a pinned string ref"
                        )
                    img_ref = val.strip()
                    if "$" in img_ref or not is_digest_pinned_ref(img_ref):
                        raise ValueError(
                            f"{filename} image {img_ref!r} is unpinned; pin an @sha256:<digest>"
                        )
                if in_passthrough and val is None and env_ident_re.fullmatch(key):
                    referenced.add(key)

                walk_compose_ast(
                    val,
                    filename=filename,
                    referenced=referenced,
                    custom_dockerfiles=custom_dockerfiles,
                    allow_unpinned=allow_unpinned,
                    path=child_path,
                    in_passthrough=lower_key in {"environment", "args"},
                )
        case list():
            for item in cast(list[object], node):
                if (
                    in_passthrough
                    and isinstance(item, str)
                    and "=" not in item
                    and env_ident_re.fullmatch(item.strip())
                ):
                    referenced.add(item.strip())
                walk_compose_ast(
                    item,
                    filename=filename,
                    referenced=referenced,
                    custom_dockerfiles=custom_dockerfiles,
                    allow_unpinned=allow_unpinned,
                    path=path,
                    in_passthrough=in_passthrough,
                )
        case str():
            referenced.update(extract_compose_interpolated_vars(node))
        case _:
            pass


def inspect_compose_manifest(
    compose_text: str,
    *,
    filename: str,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    allow_unpinned: bool = False,
) -> list[tuple[str, str]]:
    referenced = extract_compose_interpolated_vars(compose_text)
    parsed = parse_compose_manifest(compose_text, filename=filename)
    custom_dockerfiles: list[tuple[str, str]] = []
    walk_compose_ast(
        parsed,
        filename=filename,
        referenced=referenced,
        custom_dockerfiles=custom_dockerfiles,
        allow_unpinned=allow_unpinned,
    )
    exposed = sorted(
        name for name in referenced if name in child_env and name not in allowed_vars
    )
    if exposed:
        joined = ", ".join(exposed)
        raise ValueError(
            f"{filename} interpolates unapproved host env var(s): {joined}; declare shared sidecar vars under [env] in ria.toml"
        )
    return custom_dockerfiles


def discover_compose_dirs(task_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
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
        found.append((subdir_name, sub_dir))

    steps_dir = task_dir / "steps"
    try:
        steps_st = os.lstat(steps_dir)
    except FileNotFoundError:
        return found
    if stat.S_ISLNK(steps_st.st_mode) or not stat.S_ISDIR(steps_st.st_mode):
        raise ValueError(f"task steps/ must be a regular directory: {steps_dir}")
    steps_fd = open_dir_checked(steps_dir, label="steps", context="task steps")
    try:
        with os.scandir(steps_fd) as scanner:
            step_names = sorted(entry.name for entry in scanner)
        for step_name in step_names:
            step_path = steps_dir / step_name
            step_st = os.stat(step_name, dir_fd=steps_fd, follow_symlinks=False)
            if stat.S_ISLNK(step_st.st_mode):
                raise ValueError(f"symlink refused in task steps/: {step_path}")
            if not stat.S_ISDIR(step_st.st_mode):
                continue
            step_fd = open_dir_checked(
                step_name,
                label=f"steps/{step_name}",
                context="task steps",
                dir_fd=steps_fd,
            )
            try:
                for sub_name in ("tests", "environment"):
                    try:
                        sub_st = os.stat(
                            sub_name, dir_fd=step_fd, follow_symlinks=False
                        )
                    except FileNotFoundError:
                        continue
                    rel_label = f"steps/{step_name}/{sub_name}"
                    if stat.S_ISLNK(sub_st.st_mode) or not stat.S_ISDIR(sub_st.st_mode):
                        raise ValueError(
                            f"task {rel_label}/ must be a regular directory: {step_path / sub_name}"
                        )
                    found.append((rel_label, step_path / sub_name))
            finally:
                os.close(step_fd)
    finally:
        os.close(steps_fd)
    return found


def check_custom_compose_dockerfile_pinned(
    base_dir_fd: int,
    *,
    subdir_label: str,
    context_rel: str,
    dockerfile_rel: str,
) -> None:
    rel_path = PurePosixPath(context_rel) / PurePosixPath(dockerfile_rel)
    parts = [part for part in rel_path.parts if part not in {"", "."}]
    if not parts or ".." in parts:
        raise ValueError(
            f"{subdir_label} custom Dockerfile path cannot escape directory: {rel_path.as_posix()!r}"
        )
    opened_fds: list[int] = []
    cur_fd = base_dir_fd
    try:
        for segment in parts[:-1]:
            cur_fd = open_dir_checked(
                segment,
                label=f"{subdir_label}/{rel_path.as_posix()}",
                context="compose build context",
                dir_fd=cur_fd,
            )
            opened_fds.append(cur_fd)
        df_text = read_regular_text(
            parts[-1],
            label=f"{subdir_label}/{rel_path.as_posix()}",
            context="Dockerfile",
            dir_fd=cur_fd,
        )
    finally:
        for fd in reversed(opened_fds):
            os.close(fd)
    unpinned = dockerfile_unpinned_refs_text(df_text)
    if unpinned:
        refs = ", ".join(repr(ref) for ref in unpinned)
        raise ValueError(
            f"{subdir_label}/{rel_path.as_posix()} has unpinned image ref(s): {refs}; pin an @sha256:<digest>"
        )


def reject_compose_env_exposure(
    task_dir: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    allow_unpinned: bool = False,
) -> None:
    for subdir_label, sub_dir in discover_compose_dirs(task_dir):
        dir_fd = open_dir_checked(
            sub_dir, label=subdir_label, context=f"task {subdir_label}"
        )
        try:
            for name in os.listdir(dir_fd):
                if is_env_secret_filename(name):
                    raise ValueError(
                        f"unexpected dotenv file in {subdir_label}/{name}; remove task-level Compose .env files"
                    )
            for filename in compose_filenames:
                try:
                    _ = os.stat(filename, dir_fd=dir_fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                compose_text = read_regular_text(
                    filename,
                    label=f"{subdir_label}/{filename}",
                    context=f"{subdir_label}/{filename}",
                    dir_fd=dir_fd,
                )
                custom_dfs = inspect_compose_manifest(
                    compose_text,
                    filename=f"{subdir_label}/{filename}",
                    child_env=child_env,
                    allowed_vars=allowed_vars,
                    allow_unpinned=allow_unpinned,
                )
                if not allow_unpinned:
                    for ctx_rel, df_rel in custom_dfs:
                        check_custom_compose_dockerfile_pinned(
                            dir_fd,
                            subdir_label=subdir_label,
                            context_rel=ctx_rel,
                            dockerfile_rel=df_rel,
                        )
        finally:
            os.close(dir_fd)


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


def validate_stage_network_policy(
    table: Mapping[str, object],
    *,
    label: str,
    forbid_public: bool,
) -> None:
    network_mode = table.get("network_mode")
    if network_mode is not None:
        if not isinstance(network_mode, str):
            raise ValueError(f"task.toml {label}.network_mode must be a string")
        if forbid_public and network_mode.strip().lower() == "public":
            raise ValueError(f"task.toml {label}.network_mode cannot be 'public'")
    allowed_hosts = table.get("allowed_hosts")
    if allowed_hosts is not None:
        if not isinstance(allowed_hosts, list) or not all(
            isinstance(item, str) for item in cast(list[object], allowed_hosts)
        ):
            raise ValueError(
                f"task.toml {label}.allowed_hosts must be a list of host strings"
            )
        _ = validate_allowed_hosts(cast(list[str], allowed_hosts))


def validate_docker_image_field(
    table: Mapping[str, object],
    *,
    label: str,
    allow_unpinned: bool,
) -> None:
    docker_img = table.get("docker_image")
    if (
        isinstance(docker_img, str)
        and docker_img.strip()
        and not allow_unpinned
        and not is_digest_pinned_ref(docker_img.strip())
    ):
        raise ValueError(
            f"task.toml {label}.docker_image {docker_img!r} is unpinned; pin an @sha256:<digest>"
        )


def validate_task_artifacts(
    task_toml: Mapping[str, object],
    *,
    agent_workdir: PurePosixPath,
) -> None:
    raw_artifacts = task_toml.get("artifacts")
    if raw_artifacts is None:
        return
    if not isinstance(raw_artifacts, list):
        raise TypeError("task.toml artifacts must be a list")
    for entry in cast(list[object], raw_artifacts):
        if isinstance(entry, str):
            raw_source = entry
        elif isinstance(entry, Mapping):
            source_obj = cast(Mapping[str, object], entry).get("source")
            if not isinstance(source_obj, str):
                raise TypeError(
                    "task.toml artifact mapping entry must specify string 'source'"
                )
            raw_source = source_obj
        else:
            raise TypeError(
                f"task.toml artifact entry must be string or mapping, got {type(entry).__name__}"
            )
        clean_source = validate_stage_workdir(raw_source, allow_system=True)
        parsed = PurePosixPath(clean_source)
        if parsed != agent_workdir and not parsed.is_relative_to(agent_workdir):
            raise ValueError(
                f"task.toml artifact {raw_source!r} must stay under agent workdir {agent_workdir.as_posix()!r}"
            )


def validate_verifier_table(
    verifier_map: Mapping[str, object],
    *,
    label: str,
    allow_unpinned: bool,
) -> None:
    env_mode = verifier_map.get("environment_mode")
    if env_mode is not None and env_mode != "separate":
        raise ValueError(
            f"task.toml {label}.environment_mode must be 'separate', got {env_mode!r}"
        )
    verifier_user = verifier_map.get("user")
    if verifier_user is not None:
        if not isinstance(verifier_user, (str, int)):
            raise ValueError(f"task.toml {label}.user must be a string or int")
        _ = validate_stage_user(verifier_user, allow_root=True)
    validate_stage_network_policy(verifier_map, label=label, forbid_public=True)
    verifier_env_table = verifier_map.get("environment")
    if isinstance(verifier_env_table, Mapping):
        v_env_map = cast(Mapping[str, object], verifier_env_table)
        v_workdir = v_env_map.get("workdir")
        if v_workdir is not None:
            if not isinstance(v_workdir, str):
                raise ValueError(
                    f"task.toml {label}.environment.workdir must be a string"
                )
            _ = validate_stage_workdir(v_workdir.strip(), allow_system=True)
        validate_stage_network_policy(
            v_env_map, label=f"{label}.environment", forbid_public=True
        )
        validate_docker_image_field(
            v_env_map, label=f"{label}.environment", allow_unpinned=allow_unpinned
        )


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

    agent_workdir = PurePosixPath(default_agent_workdir)

    agent_table = task_toml.get("agent")
    if isinstance(agent_table, Mapping):
        agent_map = cast(Mapping[str, object], agent_table)
        agent_user = agent_map.get("user")
        if isinstance(agent_user, (str, int)):
            _ = validate_agent_user(agent_user)
        validate_stage_network_policy(agent_map, label="agent", forbid_public=True)

    env_table = task_toml.get("environment")
    if isinstance(env_table, Mapping):
        env_map = cast(Mapping[str, object], env_table)
        workdir = env_map.get("workdir")
        if isinstance(workdir, str) and workdir.strip():
            agent_workdir = PurePosixPath(
                validate_stage_workdir(workdir.strip(), allow_system=False)
            )
        validate_stage_network_policy(env_map, label="environment", forbid_public=False)
        validate_docker_image_field(
            env_map, label="environment", allow_unpinned=allow_unpinned
        )

    validate_task_artifacts(task_toml, agent_workdir=agent_workdir)

    verifier_table = task_toml.get("verifier")
    if isinstance(verifier_table, Mapping):
        validate_verifier_table(
            cast(Mapping[str, object], verifier_table),
            label="verifier",
            allow_unpinned=allow_unpinned,
        )

    raw_steps = task_toml.get("steps")
    if isinstance(raw_steps, list):
        for idx, step_obj in enumerate(cast(list[object], raw_steps)):
            if not isinstance(step_obj, Mapping):
                continue
            step_map = cast(Mapping[str, object], step_obj)
            step_workdir = agent_workdir
            step_agent = step_map.get("agent")
            if isinstance(step_agent, Mapping):
                step_agent_map = cast(Mapping[str, object], step_agent)
                step_agent_user = step_agent_map.get("user")
                if step_agent_user is not None:
                    if not isinstance(step_agent_user, (str, int)):
                        raise TypeError(
                            f"task.toml steps[{idx}].agent.user must be a string or int"
                        )
                    _ = validate_agent_user(step_agent_user)
                validate_stage_network_policy(
                    step_agent_map,
                    label=f"steps[{idx}].agent",
                    forbid_public=True,
                )
            step_env = step_map.get("environment")
            if isinstance(step_env, Mapping):
                step_env_map = cast(Mapping[str, object], step_env)
                step_wd = step_env_map.get("workdir")
                if isinstance(step_wd, str) and step_wd.strip():
                    step_workdir = PurePosixPath(
                        validate_stage_workdir(step_wd.strip(), allow_system=False)
                    )
                validate_stage_network_policy(
                    step_env_map,
                    label=f"steps[{idx}].environment",
                    forbid_public=False,
                )
                validate_docker_image_field(
                    step_env_map,
                    label=f"steps[{idx}].environment",
                    allow_unpinned=allow_unpinned,
                )
            validate_task_artifacts(step_map, agent_workdir=step_workdir)
            step_verifier = step_map.get("verifier")
            if isinstance(step_verifier, Mapping):
                validate_verifier_table(
                    cast(Mapping[str, object], step_verifier),
                    label=f"steps[{idx}].verifier",
                    allow_unpinned=allow_unpinned,
                )

    if not allow_unpinned:
        for subdir_label, sub_dir in discover_compose_dirs(task_dir):
            df_path = sub_dir / "Dockerfile"
            try:
                _ = os.lstat(df_path)
            except FileNotFoundError:
                continue
            unpinned = dockerfile_unpinned_refs(df_path)
            if unpinned:
                refs = ", ".join(repr(ref) for ref in unpinned)
                raise ValueError(
                    f"{subdir_label}/Dockerfile has unpinned image ref(s): {refs}; pin an @sha256:<digest>"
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
