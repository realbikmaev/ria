import errno
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import tomllib
import urllib.parse
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import ClassVar, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ria.agent import (
    agent_lock,
    agent_name,
    agent_spec,
    antigravity_binary_sha256,
    parse_baked_agent_specs,
    render_agent_attestation_dockerfile_layers,
)
from ria.compose import (
    canonical_compose_filename,
    compose_filenames,
    parse_compose_manifest,
    read_compose_relative_text,
    validate_compose_manifest,
)
from ria.container import (
    dockerfile_remote_add_sources_text,
    dockerfile_unpinned_refs_text,
    ensure_no_remote_add_sources,
    ensure_refs_pinned,
    max_port,
    min_port,
    parse_dockerfile,
    parsed_dockerfile,
    validate_env_key,
)
from ria.fs import (
    check_json_nesting_depth,
    ensure_no_dotenv_entries_in_tree,
    has_unsafe_write_mode,
    is_env_secret_filename,
    is_trusted_dir_stat,
    load_json_object,
    load_task_toml,
    max_metadata_file_bytes,
    open_dir_checked,
    open_dir_no_symlinks,
    open_regular_file_checked,
    parse_dotenv,
    private_dir_mode,
    private_file_mode,
    read_bounded_text,
    read_regular_text,
    safe_dir_open_flags,
    safe_open_flags,
    safe_write_flags,
    sanitize_terminal_text,
    task_id_from_toml,
    write_executable,
    write_regular_text_pinned,
)
from ria.harbor import (
    blocked_allowlist_hosts,
    blocked_allowlist_suffixes,
    has_control_chars,
    hostname_label_re,
    is_blocked_host_env_key,
    is_restricted_ip_address,
    min_hostname_labels,
    resolve_allowed_hosts_dns,
    tld_label_re,
    validate_allowed_host,
    validate_allowed_hosts,
)
from ria.qa import (
    copy_task_tree_from_fd,
    copy_task_tree_safe,
    stage_qa_task_in_tempdir,
)
from ria.validate import (
    collect_strict_task_violations,
    emit_vanilla_warning_banner,
    parse_canonical_healthcheck_command,
    validate_task_hard_invariants,
)

env_var_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
toml_braced_env_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}${}]*)?\}")
env_ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
agent_name_re = re.compile(r"[a-z0-9][a-z0-9._-]*")
allowed_env_backends = frozenset({"docker", "modal"})
kwarg_key_re = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
compose_dirs = ("environment", "tests")
builtin_agents = frozenset({"oracle", "nop"})
kwarg_kind = Literal["bool", "pos_int", "version", "effort", "parser", "scalar"]
strict_version_re = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}(?:[-+][0-9A-Za-z.]{1,32})?")
vanilla_kwarg_str_re = re.compile(r"[A-Za-z0-9_.+-]{1,128}")
scheme_prefix_re = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
url_strip_ws_table = str.maketrans(
    "",
    "",
    "\t\r\n",
)
leading_c0_space_chars = "".join(chr(code) for code in range(33))
allowed_shared_dsn_schemes = frozenset(
    {"postgres", "postgresql", "redis", "rediss", "mysql", "mongodb", "mongodb+srv"}
)
allowed_reasoning_efforts = frozenset(
    {"minimal", "low", "medium", "high", "xhigh", "max"}
)
allowed_parser_names = frozenset({"json", "xml"})


@dataclass(frozen=True, slots=True)
class agent_policy:
    kwargs: Mapping[str, kwarg_kind]
    env: frozenset[str]
    model_providers: frozenset[str]


strict_agent_policy: dict[str, agent_policy] = {
    "oracle": agent_policy(
        kwargs={},
        env=frozenset(),
        model_providers=frozenset(),
    ),
    "nop": agent_policy(
        kwargs={},
        env=frozenset(),
        model_providers=frozenset(),
    ),
    "claude-code": agent_policy(
        kwargs={
            "skip_install": "bool",
            "version": "version",
            "reasoning_effort": "effort",
            "disable_web_search": "bool",
            "max_turns": "pos_int",
        },
        env=frozenset(
            {
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_AUTH_TOKEN",
                "CLAUDE_CODE_OAUTH_TOKEN",
                "ANTHROPIC_BASE_URL",
                "ANTHROPIC_API_BASE",
            }
        ),
        model_providers=frozenset({"anthropic"}),
    ),
    "codex": agent_policy(
        kwargs={
            "skip_install": "bool",
            "version": "version",
            "reasoning_effort": "effort",
            "disable_web_search": "bool",
        },
        env=frozenset(
            {
                "OPENAI_API_KEY",
                "CODEX_API_KEY",
                "OPENAI_ORG_ID",
                "OPENAI_PROJECT_ID",
                "OPENAI_BASE_URL",
                "OPENAI_API_BASE",
            }
        ),
        model_providers=frozenset({"openai"}),
    ),
    "antigravity-cli": agent_policy(
        kwargs={
            "skip_install": "bool",
            "version": "version",
            "reasoning_effort": "effort",
            "disable_web_search": "bool",
        },
        env=frozenset(
            {
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
                "GOOGLE_GEMINI_BASE_URL",
                "AGY_ADC_AUTH",
                "AGY_OAUTH_TOKEN_PATH",
                "AGY_FORCE_OAUTH",
                "AGY_LLM_GATEWAY_URL",
                "AGY_LLM_GATEWAY_API_KEY",
                "AGY_LLM_GATEWAY_KEY",
            }
        ),
        model_providers=frozenset({"google", "gemini"}),
    ),
    "terminus-2": agent_policy(
        kwargs={
            "record_terminal_session": "bool",
            "max_episodes": "pos_int",
            "parser_name": "parser",
            "disable_web_search": "bool",
            "collect_rollout_details": "bool",
        },
        env=frozenset(
            {
                "OPENAI_API_KEY",
                "OPENAI_BASE_URL",
                "OPENAI_API_BASE",
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_BASE_URL",
                "ANTHROPIC_API_BASE",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
                "GOOGLE_GEMINI_BASE_URL",
                "OPENROUTER_API_KEY",
                "OPENROUTER_API_BASE",
                "DEEPSEEK_API_KEY",
                "EXPERIENTIAL_LABS_TOKEN",
                "HF_TOKEN",
            }
        ),
        model_providers=frozenset(
            {"openai", "anthropic", "google", "gemini", "openrouter", "deepseek"}
        ),
    ),
}
vanilla_allowed_kwargs: dict[str, kwarg_kind] = {
    "skip_install": "bool",
    "version": "version",
    "reasoning_effort": "effort",
    "disable_web_search": "bool",
    "max_turns": "pos_int",
    "record_terminal_session": "bool",
    "max_episodes": "pos_int",
    "parser_name": "parser",
    "collect_rollout_details": "bool",
    "max_steps": "pos_int",
    "temperature": "scalar",
    "timeout": "pos_int",
    "verbose": "bool",
}
agy_oauth_agent_import = "ria_agy_oauth:AntigravityOAuthCli"
agy_oauth_env_keys = frozenset({"AGY_OAUTH_TOKEN_PATH", "AGY_FORCE_OAUTH"})
agy_oauth_conflict_keys = frozenset(
    {
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AGY_ADC_AUTH",
        "AGY_LLM_GATEWAY_URL",
        "AGY_LLM_GATEWAY_API_KEY",
        "AGY_LLM_GATEWAY_KEY",
    }
)
agy_oauth_truthy_values = frozenset({"1", "true"})
agy_oauth_falsy_values = frozenset({"0", "false", ""})
native_locked_binary_agents = frozenset({"claude-code", "codex", "antigravity-cli"})
strict_model_name_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/-]{0,127}$")
vanilla_allowed_agents = frozenset(
    {
        "oracle",
        "nop",
        "claude-code",
        "cline-cli",
        "cortex-code",
        "terminus-2",
        "aider",
        "codex",
        "cursor-cli",
        "gemini-cli",
        "antigravity-cli",
        "rovodev-cli",
        "goose",
        "grok-build",
        "hermes",
        "junie",
        "mini-swe-agent",
        "nemo-agent",
        "swe-agent",
        "opencode",
        "openclaw",
        "openhands",
        "openhands-sdk",
        "antigravity-sdk",
        "kimi-code",
        "kimi-cli",
        "langgraph",
        "deerflow",
        "mimo",
        "mcode",
        "pi",
        "qwen-coder",
        "copilot-cli",
        "code-puppy",
        "devin",
        "trae-agent",
        "computer-1",
        "eve",
        "fx",
        "fx-dev",
        "vibe",
        "muse-code",
        "strands",
        "fabric",
        "opencode-v2",
    }
)
endpoint_env_url_names = frozenset(
    {
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_BASE_URL",
        "GEMINI_API_BASE",
        "GOOGLE_VERTEX_BASE_URL",
        "AGY_LLM_GATEWAY_URL",
        "OPENAI_API_BASE",
        "ANTHROPIC_API_BASE",
        "OPENROUTER_API_BASE",
        "OPENROUTER_BASE_URL",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_API_BASE",
        "LLM_BASE_URL",
        "HOSTED_VLLM_API_BASE",
        "VLLM_API_BASE",
        "OLLAMA_BASE_URL",
        "OLLAMA_API_BASE",
        "GDC_BASE_URL",
        "GLM_BASE_URL",
        "KIMI_BASE_URL",
        "MINIMAX_BASE_URL",
        "MINIMAX_CN_BASE_URL",
        "FX_BASE_URL",
        "FX_GATEWAY_BASE_URL",
        "FX_GATEWAY_CHAT_URL",
        "FX_E2E_GATEWAY_CHAT_URL",
        "HF_ENDPOINT",
        "HF_ENDPOINT_URL",
        "MCP_SSE_URL",
        "AZURE_API_BASE",
        "AZURE_OPENAI_ENDPOINT",
        "COHERE_API_BASE",
        "MISTRAL_API_BASE",
        "GROQ_API_BASE",
        "TOGETHER_API_BASE",
        "TOGETHERAI_API_BASE",
        "FIREWORKS_API_BASE",
        "FIREWORKS_AI_API_BASE",
        "PERPLEXITY_API_BASE",
        "CEREBRAS_API_BASE",
        "DASHSCOPE_API_BASE",
        "DASHSCOPE_BASE_URL",
        "BEDROCK_API_BASE",
        "VERTEXAI_BASE_URL",
        "REPLICATE_API_BASE",
        "XAI_API_BASE",
        "NEBIUS_API_BASE",
        "DEEPINFRA_API_BASE",
        "MOONSHOT_API_BASE",
        "MOONSHOT_BASE_URL",
        "SAMBANOVA_API_BASE",
        "WATSONX_URL",
        "WATSONX_API_BASE",
    }
)
endpoint_env_url_suffixes = (
    "_BASE_URL",
    "_API_BASE",
    "_API_URL",
    "_ENDPOINT",
    "_ENDPOINT_URL",
)
endpoint_env_host_names = frozenset(
    {
        "DATABRICKS_HOST",
        "TETRATE_HOST",
        "OPENAI_HOST",
        "ANTHROPIC_HOST",
        "GOOGLE_HOST",
        "OPENROUTER_HOST",
        "OLLAMA_HOST",
        "SNOWFLAKE_HOST",
        "LANGFUSE_HOST",
        "EVE_HOST",
    }
)
non_canonical_ipv4_part_re = re.compile(r"^(?:0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*)$")
min_ipv4_parts = 1
max_ipv4_parts = 4
min_octal_len = 2
min_title_tld_len = 2
jwt_label_count = 3
min_uint32_ipv4_int = 1 << 24
max_uint32_ipv4_int = (1 << 32) - 1
default_test_jobs = 4
max_test_jobs = 16
max_test_dir_entries = 1024
max_test_scripts = 128
max_total_test_script_bytes = 4 * 1024 * 1024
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


def is_unexplained_nonzero_exit(returncode: int, exc_text: str | None) -> bool:
    return returncode != 0 and exc_text is None


def format_exception(exc: object) -> str | None:
    match exc:
        case None:
            return None
        case dict():
            exc_dict = cast(dict[str, object], exc)
            exc_type = exc_dict.get("exception_type")
            exc_msg = exc_dict.get("exception_message")
            raw = (
                f"{exc_type}: {exc_msg}"
                if exc_type is not None and exc_msg
                else str(exc_type)
                if exc_type is not None
                else str(exc_dict)
            )
            return sanitize_terminal_text(raw, max_chars=512)
        case _:
            return sanitize_terminal_text(str(exc), max_chars=512)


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


def is_regular_dir_stat(st: os.stat_result) -> bool:
    return not stat.S_ISLNK(st.st_mode) and stat.S_ISDIR(st.st_mode)


def is_regular_file_stat(st: os.stat_result) -> bool:
    return not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode)


def is_trusted_config_dir_stat(st: os.stat_result, *, fd: int | None = None) -> bool:
    return (
        stat.S_ISDIR(st.st_mode)
        and not has_unsafe_write_mode(st, fd=fd)
        and st.st_uid == os.geteuid()
    )


def read_trial_outcome(job_dir: Path) -> tuple[dict[str, object] | None, object]:
    try:
        job_fd, _ = open_dir_no_symlinks(
            job_dir,
            context="trial outcome",
            allow_create=False,
        )
    except FileNotFoundError:
        return None, None
    except (ValueError, OSError) as err:
        return (
            None,
            sanitize_terminal_text(f"invalid trial outcome: {err}", max_chars=512),
        )

    try:
        if not is_trusted_config_dir_stat(os.fstat(job_fd), fd=job_fd):
            return None, "invalid trial outcome: untrusted job directory"
        candidates: list[tuple[str, str]] = []
        with os.scandir(job_fd) as run_scanner:
            run_names = sorted(entry.name for entry in run_scanner)
        for run_name in run_names:
            safe_run = sanitize_terminal_text(run_name, max_chars=128)
            try:
                run_st = os.stat(
                    run_name,
                    dir_fd=job_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(run_st.st_mode):
                return (
                    None,
                    f"invalid trial outcome: symlink refused in job dir: {safe_run}",
                )
            if not stat.S_ISDIR(run_st.st_mode):
                continue
            run_fd = open_dir_checked(
                run_name,
                label=safe_run,
                context="trial outcome",
                dir_fd=job_fd,
            )
            try:
                if not is_trusted_config_dir_stat(os.fstat(run_fd), fd=run_fd):
                    return (
                        None,
                        f"invalid trial outcome: untrusted run directory: {safe_run}",
                    )
                with os.scandir(run_fd) as trial_scanner:
                    trial_names = sorted(entry.name for entry in trial_scanner)
                for trial_name in trial_names:
                    safe_trial = sanitize_terminal_text(trial_name, max_chars=128)
                    try:
                        trial_st = os.stat(
                            trial_name,
                            dir_fd=run_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        continue
                    if stat.S_ISLNK(trial_st.st_mode):
                        return (
                            None,
                            f"invalid trial outcome: symlink refused in run dir: {safe_run}/{safe_trial}",
                        )
                    if not stat.S_ISDIR(trial_st.st_mode):
                        continue
                    trial_fd = open_dir_checked(
                        trial_name,
                        label=f"{safe_run}/{safe_trial}",
                        context="trial outcome",
                        dir_fd=run_fd,
                    )
                    try:
                        if not is_trusted_config_dir_stat(
                            os.fstat(trial_fd), fd=trial_fd
                        ):
                            return (
                                None,
                                f"invalid trial outcome: untrusted trial directory: {safe_run}/{safe_trial}",
                            )
                        try:
                            res_st = os.stat(
                                "result.json",
                                dir_fd=trial_fd,
                                follow_symlinks=False,
                            )
                        except FileNotFoundError:
                            continue
                        if not is_regular_file_stat(res_st):
                            return (
                                None,
                                f"invalid trial outcome: unsafe result.json in {safe_run}/{safe_trial}",
                            )
                        candidates.append((run_name, trial_name))
                    finally:
                        os.close(trial_fd)
            finally:
                os.close(run_fd)

        if not candidates:
            return None, None
        run_name, trial_name = candidates[-1]
        safe_run = sanitize_terminal_text(run_name, max_chars=128)
        safe_trial = sanitize_terminal_text(trial_name, max_chars=128)
        run_fd = open_dir_checked(
            run_name,
            label=safe_run,
            context="trial outcome",
            dir_fd=job_fd,
        )
        try:
            trial_fd = open_dir_checked(
                trial_name,
                label=f"{safe_run}/{safe_trial}",
                context="trial outcome",
                dir_fd=run_fd,
            )
            try:
                trial = load_json_object(
                    "result.json",
                    label=f"{safe_run}/{safe_trial}/result.json",
                    context="trial result",
                    dir_fd=trial_fd,
                )
                exc = trial.get("exception_info")
                try:
                    ver_st = os.stat(
                        "verifier",
                        dir_fd=trial_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    return None, exc
                if not is_regular_dir_stat(ver_st):
                    return (
                        None,
                        f"invalid trial outcome: unsafe verifier dir in {safe_run}/{safe_trial}",
                    )
                ver_fd = open_dir_checked(
                    "verifier",
                    label=f"{safe_run}/{safe_trial}/verifier",
                    context="trial outcome",
                    dir_fd=trial_fd,
                )
                try:
                    if not is_trusted_config_dir_stat(os.fstat(ver_fd), fd=ver_fd):
                        return (
                            None,
                            f"invalid trial outcome: untrusted verifier dir in {safe_run}/{safe_trial}",
                        )
                    try:
                        _ = os.stat(
                            "reward.json",
                            dir_fd=ver_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        return None, exc
                    reward = load_json_object(
                        "reward.json",
                        label=f"{safe_run}/{safe_trial}/verifier/reward.json",
                        context="trial reward",
                        dir_fd=ver_fd,
                    )
                    return reward, exc
                finally:
                    os.close(ver_fd)
            finally:
                os.close(trial_fd)
        finally:
            os.close(run_fd)
    except (
        ValueError,
        TypeError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        OSError,
    ) as err:
        return (
            None,
            sanitize_terminal_text(f"invalid trial outcome: {err}", max_chars=512),
        )
    finally:
        os.close(job_fd)


def score_test_case_outcome(
    script: test_script,
    case_job_dir: Path,
    returncode: int,
) -> test_case_result:
    reward_payload, exc = read_trial_outcome(case_job_dir)
    score = extract_reward_float(reward_payload)
    exc_text = format_exception(exc)
    if is_unexplained_nonzero_exit(returncode, exc_text):
        exc_text = f"harbor exited with code {returncode}"
    expected = 1.0 if script.kind == "pass" else 0.0
    passed = returncode == 0 and exc is None and score == expected
    return test_case_result(
        kind=script.kind,
        script=script.path,
        passed=passed,
        reward=score,
        exception=exc_text,
        job_dir=case_job_dir,
    )


def is_eloop_error(err: OSError) -> bool:
    return err.errno == errno.ELOOP


def run_harbor_with_optional_log(
    cmd: Sequence[str],
    child_env: Mapping[str, str],
    *,
    cwd: Path,
    log_path: Path | None,
) -> int:
    if log_path is None:
        return subprocess.run(
            cmd,
            env=child_env,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            check=False,
        ).returncode
    case_fd, canonical_case = open_dir_no_symlinks(
        log_path.parent,
        context="harbor log",
        allow_create=True,
        create_mode=private_dir_mode,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    log_fd = -1
    try:
        os.fchmod(case_fd, private_dir_mode)
        try:
            log_fd = os.open(
                log_path.name,
                safe_write_flags,
                private_file_mode,
                dir_fd=case_fd,
            )
        except OSError as err:
            if is_eloop_error(err):
                raise ValueError(
                    f"symlink refused in harbor log: {canonical_case / log_path.name}"
                ) from err
            raise
        os.fchmod(log_fd, private_file_mode)
        with os.fdopen(
            log_fd,
            "w",
            encoding="utf-8",
        ) as log_file:
            log_fd = -1
            proc = subprocess.run(
                cmd,
                env=child_env,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return proc.returncode
    finally:
        if log_fd >= 0:
            os.close(log_fd)
        os.close(case_fd)


def validate_backend_identifier(env_backend: str) -> str:
    if env_backend not in allowed_env_backends:
        allowed = ", ".join(sorted(allowed_env_backends))
        raise ValueError(
            f"invalid Harbor environment backend {env_backend!r}: allowed backends are {allowed}"
        )
    return env_backend


def is_valid_agent_identifier(agent: str) -> bool:
    return (
        bool(agent)
        and agent_name_re.fullmatch(agent) is not None
        and agent in vanilla_allowed_agents
        and ".." not in agent
    )


def validate_agent_identifier(agent: str) -> str:
    if not is_valid_agent_identifier(agent):
        raise ValueError(
            f"invalid Harbor agent identifier {agent!r}: only audited container-isolated Harbor agents are allowed"
        )
    return agent


def base_harbor_command(
    task_dir: Path,
    job_dir: Path,
    *,
    agent: str,
    env_backend: str,
    agent_import_override: str | None = None,
) -> list[str]:
    safe_agent = (
        agent_import_override
        if agent_import_override is not None
        else validate_agent_identifier(agent)
    )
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
        "--yes",
    ]


def ensure_private_job_dir(job_dir: Path) -> Path:
    dir_fd, canonical = open_dir_no_symlinks(
        job_dir,
        context="job output",
        allow_create=True,
        create_mode=private_dir_mode,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        os.fchmod(dir_fd, private_dir_mode)
    finally:
        os.close(dir_fd)
    return canonical


def stage_oracle_script_into_task(
    resolved_task: Path,
    dst: Path,
    script: test_script,
) -> None:
    copy_task_tree_safe(resolved_task, dst)
    write_executable(
        dst / "solution" / "solve.sh",
        script.content,
        overwrite=True,
    )


def run_one_test_case(
    idx: int,
    script: test_script,
    *,
    verified_snapshot: Path,
    tmp_base: Path,
    suite_job_dir: Path,
    env: str,
    child_env: Mapping[str, str],
    capture_log: bool,
    abort_event: threading.Event,
) -> test_case_result:
    if abort_event.is_set():
        raise RuntimeError("test suite cancelled after prior case failure")
    staged_task = tmp_base / f"{idx:02d}-{script.kind}-{script.path.stem}"
    harbor_cwd = tmp_base / f"{idx:02d}-cwd"
    try:
        harbor_cwd.mkdir(mode=private_dir_mode)
        stage_oracle_script_into_task(
            verified_snapshot,
            staged_task,
            script,
        )
        case_job_dir = ensure_private_job_dir(
            suite_job_dir / f"{script.kind}-{script.path.stem}"
        )
        cmd = base_harbor_command(
            staged_task,
            case_job_dir,
            agent="oracle",
            env_backend=env,
        )
        returncode = run_harbor_with_optional_log(
            cmd,
            child_env,
            cwd=harbor_cwd,
            log_path=case_job_dir / "harbor.log" if capture_log else None,
        )
        return score_test_case_outcome(
            script,
            case_job_dir,
            returncode,
        )
    except BaseException:
        abort_event.set()
        raise
    finally:
        if staged_task.exists():
            shutil.rmtree(staged_task, ignore_errors=True)
        if harbor_cwd.exists():
            shutil.rmtree(harbor_cwd, ignore_errors=True)


def write_canonical_compose_pinned(
    dir_fd: int,
    filename: str,
    canonical_doc: Mapping[str, object],
    *,
    label: str,
) -> None:
    rendered = (
        json.dumps(
            canonical_doc,
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
        )
        + "\n"
    )
    write_regular_text_pinned(
        dir_fd,
        filename,
        rendered,
        overwrite=True,
        label=label,
        context="canonical Compose",
    )


def check_custom_compose_dockerfile_pinned(
    base_dir_fd: int,
    *,
    subdir_label: str,
    context_rel: str,
    dockerfile_rel: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    df_text = read_compose_relative_text(
        base_dir_fd,
        subdir_label=subdir_label,
        context_rel=context_rel,
        dockerfile_rel=dockerfile_rel,
    )
    rel_path = PurePosixPath(context_rel) / PurePosixPath(dockerfile_rel)
    df_label = f"{subdir_label}/{rel_path.as_posix()}"
    ensure_no_remote_add_sources(
        dockerfile_remote_add_sources_text(df_text),
        label=df_label,
    )
    ensure_refs_pinned(
        dockerfile_unpinned_refs_text(df_text),
        label=df_label,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )


def discover_compose_dirs(task_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for subdir_name in compose_dirs:
        sub_dir = task_dir / subdir_name
        try:
            sub_st = os.lstat(sub_dir)
        except FileNotFoundError:
            continue
        if not is_regular_dir_stat(sub_st):
            raise ValueError(
                f"task {subdir_name}/ must be a regular directory: {sub_dir}"
            )
        found.append((subdir_name, sub_dir))

    steps_dir = task_dir / "steps"
    try:
        steps_st = os.lstat(steps_dir)
    except FileNotFoundError:
        return found
    if not is_regular_dir_stat(steps_st):
        raise ValueError(
            f"task steps/ must be a regular directory: {sanitize_terminal_text(str(steps_dir))}"
        )
    steps_fd = open_dir_checked(
        steps_dir,
        label="steps",
        context="task steps",
    )
    try:
        with os.scandir(steps_fd) as scanner:
            step_names = sorted(entry.name for entry in scanner)
        for step_name in step_names:
            step_path = steps_dir / step_name
            step_st = os.stat(
                step_name,
                dir_fd=steps_fd,
                follow_symlinks=False,
            )
            if stat.S_ISLNK(step_st.st_mode):
                raise ValueError(
                    f"symlink refused in task steps/: {sanitize_terminal_text(str(step_path))}"
                )
            if not stat.S_ISDIR(step_st.st_mode):
                continue
            step_fd = open_dir_checked(
                step_name,
                label=sanitize_terminal_text(f"steps/{step_name}"),
                context="task steps",
                dir_fd=steps_fd,
            )
            try:
                for sub_name in ("tests", "environment"):
                    try:
                        sub_st = os.stat(
                            sub_name,
                            dir_fd=step_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        continue
                    rel_label = f"steps/{step_name}/{sub_name}"
                    if not is_regular_dir_stat(sub_st):
                        raise ValueError(
                            f"task {sanitize_terminal_text(rel_label)}/ must be a regular directory: {sanitize_terminal_text(str(step_path / sub_name))}"
                        )
                    found.append((rel_label, step_path / sub_name))
            finally:
                os.close(step_fd)
    finally:
        os.close(steps_fd)
    return found


def validate_and_stage_canonical_compose_manifests(
    task_dir: Path,
    *,
    allowed_vars: frozenset[str],
    env_backend: str = "docker",
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    dangerously_allow_modal_compose: bool = False,
) -> None:
    if not dangerously_allow_vanilla_tasks:
        ensure_no_dotenv_entries_in_tree(task_dir, context="task bundle")
    warned_modal_compose = False
    for subdir_label, sub_dir in discover_compose_dirs(task_dir):
        dir_fd = open_dir_checked(
            sub_dir,
            label=subdir_label,
            context=f"task {subdir_label}",
        )
        try:
            for name in os.listdir(dir_fd):
                if is_env_secret_filename(name):
                    safe_rel = sanitize_terminal_text(f"{subdir_label}/{name}")
                    raise ValueError(
                        f"unexpected dotenv file in {safe_rel}; remove task-level Compose .env files"
                    )
            for filename in compose_filenames:
                try:
                    _ = os.stat(
                        filename,
                        dir_fd=dir_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                safe_compose_label = sanitize_terminal_text(
                    f"{subdir_label}/{filename}"
                )
                if env_backend == "modal":
                    if not dangerously_allow_modal_compose:
                        raise ValueError(
                            f"Compose sidecars ({safe_compose_label}) are not supported on -e modal; use -e docker, external stage(hosts=..., env=...), or pass --dangerously-allow-modal-compose"
                        )
                    if not warned_modal_compose:
                        print(
                            f"WARNING: --dangerously-allow-modal-compose enabled for {safe_compose_label}; Harbor 0.27.0 _ModalDinD applies [environment].network_mode before docker compose build/pull (breaking no-network pulls) and uses separate bridge netns on CPU VMs (breaking 127.0.0.1 sidecar probes).",
                            file=sys.stderr,
                        )
                        warned_modal_compose = True
                rel_label = safe_compose_label
                compose_text = read_regular_text(
                    filename,
                    label=rel_label,
                    context=rel_label,
                    dir_fd=dir_fd,
                )
                canonical_doc, custom_dfs = validate_compose_manifest(
                    compose_text,
                    filename=rel_label,
                    allowed_vars=allowed_vars,
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
                )
                for ctx_rel, df_rel in custom_dfs:
                    check_custom_compose_dockerfile_pinned(
                        dir_fd,
                        subdir_label=subdir_label,
                        context_rel=ctx_rel,
                        dockerfile_rel=df_rel,
                        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    )
                write_canonical_compose_pinned(
                    dir_fd,
                    filename,
                    canonical_doc,
                    label=rel_label,
                )
        finally:
            os.close(dir_fd)


def is_mismatched_requested_version(
    requested_ver: object, baked_ver: str | None
) -> bool:
    return requested_ver is not None and (
        baked_ver is None or str(requested_ver) != baked_ver
    )


def validate_locked_binary_preset(
    preset: agent_preset,
    *,
    locked_spec: agent_spec | None,
    baked_ver: str | None,
) -> None:
    if locked_spec is None:
        return
    binary = locked_spec.binary
    if binary is None:
        return
    skip_install = preset.kwargs.get("skip_install")
    if skip_install is not True:
        raise ValueError(
            f"agent {preset.agent!r} requires kwargs.skip_install = true in strict mode so Harbor executes the baked verified CLI"
        )
    if baked_ver != locked_spec.version:
        raise ValueError(
            f"task [metadata.ria].agents pins {preset.agent!r}@{baked_ver!r}, which does not match locked version {locked_spec.version!r}; rebuild the task or pass --dangerously-allow-vanilla-tasks"
        )


def requires_baked_native_skip_install(
    preset: agent_preset, baked: Mapping[str, str | None] | None
) -> bool:
    return (
        preset.agent in native_locked_binary_agents
        and baked is not None
        and preset.agent in baked
        and preset.kwargs.get("skip_install") is not True
    )


def is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(entry, str) for entry in cast(list[object], value)
    )


def read_baked_agents_map(
    task_toml: Mapping[str, object],
) -> dict[str, str | None] | None:
    meta = task_toml.get("metadata")
    if not isinstance(meta, Mapping):
        return None
    ria_meta = cast(Mapping[str, object], meta).get("ria")
    if not isinstance(ria_meta, Mapping):
        return None
    raw_agents = cast(Mapping[str, object], ria_meta).get("agents")
    if raw_agents is None:
        return None
    if not is_str_list(raw_agents):
        raise ValueError("task.toml metadata.ria.agents must be a list of strings")
    return parse_baked_agent_specs(cast(list[str], raw_agents))


def is_allowed_model_provider(
    provider: str,
    model_suffix: str,
    allowed_providers: frozenset[str],
) -> bool:
    return bool(model_suffix) and provider.lower() in allowed_providers


def has_invalid_model_segment(segments: Sequence[str]) -> bool:
    return any(seg in {"", ".", ".."} for seg in segments)


def is_valid_model_pattern(cleaned: str) -> bool:
    return strict_model_name_re.fullmatch(cleaned) is not None and ".." not in cleaned


def is_valid_cli_scalar(value: str) -> bool:
    return (
        bool(value)
        and value == value.strip()
        and not has_control_chars(value)
        and not any(ch.isspace() for ch in value)
        and not value.startswith("-")
    )


def validate_cli_scalar(value: str, *, label: str) -> str:
    if not is_valid_cli_scalar(value):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def validate_model_name(value: str) -> str:
    cleaned = validate_cli_scalar(value, label="agent model")
    if not is_valid_model_pattern(cleaned):
        raise ValueError(
            f"invalid agent model {value!r}: contains disallowed characters or '..'"
        )
    segments = cleaned.split("/")
    if has_invalid_model_segment(segments):
        raise ValueError(
            f"invalid agent model {value!r}: empty or traversal path segment"
        )
    return cleaned


def extract_plain_env_refs(template: str) -> set[str]:
    return set(env_var_re.findall(template))


def is_valid_parser_value(value: object) -> bool:
    return isinstance(value, str) and value in allowed_parser_names


def is_valid_effort_value(value: object) -> bool:
    return isinstance(value, str) and value in allowed_reasoning_efforts


def is_valid_version_value(value: object) -> bool:
    return isinstance(value, str) and strict_version_re.fullmatch(value) is not None


def is_positive_int_value(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def validate_kwarg_value(
    key: str,
    value: str | float | bool,
    kind: kwarg_kind,
) -> None:
    match kind:
        case "bool":
            match value:
                case bool():
                    return
                case _:
                    raise ValueError(f"agent kwarg {key!r} must be a boolean")
        case "pos_int":
            if not is_positive_int_value(value):
                raise ValueError(f"agent kwarg {key!r} must be a positive integer")
        case "version":
            if not is_valid_version_value(value):
                raise ValueError(
                    f"agent kwarg {key!r} must match a clean semver string, got {value!r}"
                )
        case "effort":
            if not is_valid_effort_value(value):
                allowed = ", ".join(sorted(allowed_reasoning_efforts))
                raise ValueError(
                    f"agent kwarg {key!r} must be one of {{{allowed}}}, got {value!r}"
                )
        case "parser":
            if not is_valid_parser_value(value):
                allowed = ", ".join(sorted(allowed_parser_names))
                raise ValueError(
                    f"agent kwarg {key!r} must be one of {{{allowed}}}, got {value!r}"
                )
        case "scalar":
            match value:
                case bool():
                    return
                case int() | float():
                    if not math.isfinite(value):
                        raise ValueError(f"agent kwarg {key!r} must be finite")
                case str():
                    if not vanilla_kwarg_str_re.fullmatch(value):
                        raise ValueError(
                            f"agent kwarg {key!r} value must match {vanilla_kwarg_str_re.pattern}"
                        )


def validate_strict_agent_preset(
    preset: agent_preset,
    *,
    resolved_model: str | None = None,
    shared_env_templates: Mapping[str, str] | None = None,
) -> None:
    policy = strict_agent_policy.get(preset.agent)
    if policy is None:
        allowed_agents = ", ".join(sorted(strict_agent_policy))
        raise ValueError(
            f"agent {preset.agent!r} is not allowed in strict mode (allowed: {allowed_agents}); pass --dangerously-allow-vanilla-tasks for third-party agents"
        )
    for key, value in preset.kwargs.items():
        kind = policy.kwargs.get(key)
        if kind is None:
            allowed_text = ", ".join(sorted(policy.kwargs)) if policy.kwargs else "none"
            raise ValueError(
                f"agent kwarg {key!r} is not allowed for {preset.agent!r} in strict mode (allowed: {allowed_text}); pass --dangerously-allow-vanilla-tasks for custom kwargs"
            )
        validate_kwarg_value(
            key,
            value,
            kind,
        )
    allowed_env = policy.env
    for key, template in preset.env.items():
        if key not in allowed_env:
            allowed_env_text = ", ".join(sorted(allowed_env)) if allowed_env else "none"
            raise ValueError(
                f"agent env var {key!r} is not allowed for {preset.agent!r} in strict mode (allowed: {allowed_env_text}); pass --dangerously-allow-vanilla-tasks to override"
            )
        for src_name in sorted(extract_plain_env_refs(template)):
            if src_name not in allowed_env:
                allowed_env_text = (
                    ", ".join(sorted(allowed_env)) if allowed_env else "none"
                )
                raise ValueError(
                    f"agent env var {key!r} cannot reference unapproved source {src_name!r} for {preset.agent!r} in strict mode (allowed: {allowed_env_text})"
                )
    if shared_env_templates is not None:
        for key, template in shared_env_templates.items():
            for src_name in sorted(extract_plain_env_refs(template)):
                if is_blocked_host_env_key(src_name):
                    raise ValueError(
                        f"ria.toml [env].{key} cannot reference restricted host variable: {src_name!r}"
                    )
                if src_name != key:
                    raise ValueError(
                        f"ria.toml [env].{key} cannot alias host env var {src_name!r} in strict mode; use identity passthrough ${{{key}}}"
                    )
    effective_model = resolved_model if resolved_model is not None else preset.model
    match (effective_model, bool(policy.model_providers)):
        case (str() as model_val, True):
            _ = validate_model_name(model_val)
            if "/" not in model_val:
                allowed_prov = ", ".join(sorted(policy.model_providers))
                raise ValueError(
                    f"model {model_val!r} must use explicit 'provider/model' format for {preset.agent!r} in strict mode (allowed providers: {allowed_prov}); pass --dangerously-allow-vanilla-tasks to override"
                )
            provider, _, model_suffix = model_val.partition("/")
            if not is_allowed_model_provider(
                provider,
                model_suffix,
                policy.model_providers,
            ):
                allowed_prov = ", ".join(sorted(policy.model_providers))
                raise ValueError(
                    f"model provider {provider!r} is not allowed for {preset.agent!r} in strict mode (allowed: {allowed_prov}); pass --dangerously-allow-vanilla-tasks to override"
                )
        case _:
            pass


def requires_restricted_net_skip_install(env_net: object, preset: agent_preset) -> bool:
    return (
        isinstance(env_net, str)
        and env_net.strip().lower() in {"no-network", "allowlist"}
        and preset.agent in native_locked_binary_agents
        and preset.kwargs.get("skip_install") is not True
    )


def validate_agent_preset_against_task(
    task_toml: Mapping[str, object],
    *,
    preset: agent_preset,
    dangerously_allow_vanilla_tasks: bool = False,
    resolved_model: str | None = None,
    shared_env_templates: Mapping[str, str] | None = None,
) -> None:
    env_table = task_toml.get("environment")
    env_net = (
        cast(Mapping[str, object], env_table).get("network_mode")
        if isinstance(env_table, Mapping)
        else None
    )
    if requires_restricted_net_skip_install(env_net, preset):
        raise ValueError(
            f"{preset.agent} requires kwargs.skip_install = true when [environment].network_mode is 'no-network' or 'allowlist'"
        )

    if not dangerously_allow_vanilla_tasks:
        validate_strict_agent_preset(
            preset,
            resolved_model=resolved_model,
            shared_env_templates=shared_env_templates,
        )
    if preset.agent in builtin_agents:
        return
    baked = read_baked_agents_map(task_toml)
    if requires_baked_native_skip_install(preset, baked):
        raise ValueError(
            f"{preset.agent} requires kwargs.skip_install = true when baked into the task image"
        )
    if dangerously_allow_vanilla_tasks:
        return
    if baked is None:
        raise ValueError(
            f"agent {preset.agent!r} requires baked [metadata.ria].agents in strict mode; rebuild the task with its builder on image.from_base(...) or pass --dangerously-allow-vanilla-tasks"
        )
    agent_key = preset.agent
    if agent_key not in baked:
        baked_text = ", ".join(sorted(baked)) if baked else "none"
        raise ValueError(
            f"agent {preset.agent!r} is not baked into this task image (baked: {baked_text}); add its builder on image.from_base(...)"
        )
    baked_ver = baked[agent_key]
    valid_agent_names = {item.value for item in agent_name}
    locked_spec = (
        agent_lock[agent_name(agent_key)] if agent_key in valid_agent_names else None
    )
    validate_locked_binary_preset(
        preset,
        locked_spec=locked_spec,
        baked_ver=baked_ver,
    )
    requested_ver = preset.kwargs.get("version")
    if is_mismatched_requested_version(requested_ver, baked_ver):
        raise ValueError(
            f"agent {preset.agent!r} preset version {requested_ver!r} does not match baked version {baked_ver!r}; omit kwargs.version from ria.toml"
        )


def starts_braced_env_ref(text: str, idx: int) -> bool:
    return idx + 1 < len(text) and text[idx + 1] == "{"


def extract_toml_interpolated_vars(text: str) -> set[str]:
    found: set[str] = set()
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if ch != "$":
            idx += 1
            continue
        if starts_braced_env_ref(text, idx):
            matched = toml_braced_env_re.match(text, idx)
            if matched is None:
                raise ValueError(
                    f"unsupported template interpolation syntax in task.toml env/headers: {text!r}"
                )
            found.add(matched.group(1))
            idx = matched.end()
            continue
        ident = env_ident_re.match(text, idx + 1)
        if ident is not None:
            found.add(ident.group(0))
            idx = ident.end()
            continue
        idx += 1
    return found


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


def collect_mapping_env_vars(node: object, found: set[str]) -> None:
    if not isinstance(node, Mapping):
        return
    for val in cast(Mapping[object, object], node).values():
        if isinstance(val, str):
            found.update(extract_toml_interpolated_vars(val))


def collect_mcp_header_env_vars(node: object, found: set[str]) -> None:
    if not isinstance(node, (list, tuple)):
        return
    for entry in cast(Sequence[object], node):
        if isinstance(entry, Mapping):
            collect_mapping_env_vars(
                cast(Mapping[object, object], entry).get("headers"), found
            )


def collect_stage_toml_env_vars(
    stage_container: Mapping[object, object], found: set[str]
) -> None:
    for table_key in ("environment", "verifier", "solution", "agent"):
        sub = stage_container.get(table_key)
        if not isinstance(sub, Mapping):
            continue
        sub_map = cast(Mapping[object, object], sub)
        collect_mapping_env_vars(sub_map.get("env"), found)
        if table_key == "environment":
            collect_mcp_header_env_vars(sub_map.get("mcp_servers"), found)
        if table_key == "verifier":
            v_env = sub_map.get("environment")
            if isinstance(v_env, Mapping):
                v_env_map = cast(Mapping[object, object], v_env)
                collect_mapping_env_vars(v_env_map.get("env"), found)
                collect_mcp_header_env_vars(v_env_map.get("mcp_servers"), found)


def collect_task_toml_env_vars(node: object) -> set[str]:
    found: set[str] = set()
    if not isinstance(node, Mapping):
        return found
    root_map = cast(Mapping[object, object], node)
    collect_stage_toml_env_vars(root_map, found)
    raw_steps = root_map.get("steps")
    if isinstance(raw_steps, (list, tuple)):
        for step_obj in cast(Sequence[object], raw_steps):
            if isinstance(step_obj, Mapping):
                collect_stage_toml_env_vars(
                    cast(Mapping[object, object], step_obj), found
                )
    return found


def validate_task_toml_and_dockerfiles(
    task_dir: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    env_backend: str = "docker",
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    warn_vanilla: bool = True,
    display_task_dir: Path | None = None,
    resolve_hosts: bool = False,
) -> dict[str, object]:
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

    stage_dirs = discover_compose_dirs(task_dir)
    validate_task_hard_invariants(
        task_toml,
        stage_dirs=stage_dirs,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        env_backend=env_backend,
        resolve_hosts=resolve_hosts,
    )
    strict_violations = collect_strict_task_violations(task_dir, task_toml)
    if strict_violations:
        if not dangerously_allow_vanilla_tasks:
            joined = "; ".join(
                sanitize_terminal_text(item) for item in strict_violations
            )
            raise ValueError(
                f"task failed strict ria validation ({len(strict_violations)} violation(s)): {joined}; pass --dangerously-allow-vanilla-tasks for external Harbor tasks"
            )
        if warn_vanilla:
            emit_vanilla_warning_banner(
                display_task_dir if display_task_dir is not None else task_dir,
                strict_violations,
            )
    return task_toml


def validate_task_before_harbor(
    target: Path,
    *,
    child_env: Mapping[str, str],
    allowed_vars: frozenset[str],
    env_backend: str = "docker",
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    dangerously_allow_modal_compose: bool = False,
    preset: agent_preset | None = None,
    resolved_model: str | None = None,
    shared_env_templates: Mapping[str, str] | None = None,
    warn_vanilla: bool = True,
    display_task_dir: Path | None = None,
    resolve_hosts: bool = False,
) -> None:
    task_toml = validate_task_toml_and_dockerfiles(
        target,
        child_env=child_env,
        allowed_vars=allowed_vars,
        env_backend=env_backend,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
        warn_vanilla=warn_vanilla,
        display_task_dir=display_task_dir,
        resolve_hosts=resolve_hosts,
    )
    if preset is not None:
        validate_agent_preset_against_task(
            task_toml,
            preset=preset,
            dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            resolved_model=resolved_model,
            shared_env_templates=shared_env_templates,
        )
    validate_and_stage_canonical_compose_manifests(
        target,
        allowed_vars=allowed_vars,
        env_backend=env_backend,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
        dangerously_allow_modal_compose=dangerously_allow_modal_compose,
    )


def execute_test_cases(
    scripts: Sequence[test_script],
    *,
    verified_snapshot: Path,
    tmp_base: Path,
    display_task_dir: Path,
    suite_job_dir: Path,
    env: str,
    child_env: Mapping[str, str],
    allowed_compose_vars: frozenset[str],
    dangerously_allow_unpinned_containers: bool,
    dangerously_allow_vanilla_tasks: bool,
    dangerously_allow_modal_compose: bool = False,
    workers: int,
) -> tuple[test_case_result, ...]:
    capture_log = True
    validate_task_before_harbor(
        verified_snapshot,
        child_env=child_env,
        allowed_vars=allowed_compose_vars,
        env_backend=env,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
        dangerously_allow_modal_compose=dangerously_allow_modal_compose,
        warn_vanilla=True,
        display_task_dir=display_task_dir,
        resolve_hosts=True,
    )

    abort_event = threading.Event()
    indexed = list(enumerate(scripts))
    if workers == 1:
        return tuple(
            run_one_test_case(
                idx,
                script,
                verified_snapshot=verified_snapshot,
                tmp_base=tmp_base,
                suite_job_dir=suite_job_dir,
                env=env,
                child_env=child_env,
                capture_log=capture_log,
                abort_event=abort_event,
            )
            for idx, script in indexed
        )
    ordered: list[test_case_result | None] = [None] * len(indexed)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        future_to_idx: dict[Future[test_case_result], int] = {
            pool.submit(
                run_one_test_case,
                idx,
                script,
                verified_snapshot=verified_snapshot,
                tmp_base=tmp_base,
                suite_job_dir=suite_job_dir,
                env=env,
                child_env=child_env,
                capture_log=capture_log,
                abort_event=abort_event,
            ): idx
            for idx, script in indexed
        }
        for future in as_completed(future_to_idx):
            ordered[future_to_idx[future]] = future.result()
    except BaseException:
        abort_event.set()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return tuple(res for res in ordered if res is not None)


def is_trusted_config_dir(directory: Path) -> bool:
    try:
        fd = os.open(directory, safe_dir_open_flags)
    except OSError:
        return False
    try:
        return is_trusted_config_dir_stat(os.fstat(fd), fd=fd)
    finally:
        os.close(fd)


def validate_job_dir_path(job_dir: Path) -> Path:
    if ".." in job_dir.parts:
        raise ValueError(f"job output path cannot contain '..': {job_dir}")
    raw_abs = job_dir if job_dir.is_absolute() else (Path.cwd() / job_dir)
    existing = raw_abs
    missing_tail: list[str] = []
    while existing != existing.parent:
        try:
            _ = os.lstat(existing)
            break
        except FileNotFoundError:
            missing_tail.append(existing.name)
            existing = existing.parent
    existing_fd, canonical_existing = open_dir_no_symlinks(
        existing,
        context="job output",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        if not is_trusted_dir_stat(os.fstat(existing_fd), fd=existing_fd):
            raise ValueError(
                f"untrusted job output directory {canonical_existing}; pass --into in a trusted directory"
            )
    finally:
        os.close(existing_fd)
    return canonical_existing.joinpath(*reversed(missing_tail))


def resolve_job_dir(
    project_root: Path,
    task_id: str,
    *,
    tag: str,
    into: Path | None,
) -> Path:
    if into is not None:
        return validate_job_dir_path(into)
    if not is_trusted_config_dir(project_root):
        raise ValueError(
            f"untrusted job root directory {project_root}; pass --into in a trusted directory"
        )
    stamp = datetime.now(UTC).strftime(job_timestamp_format)
    name = f"{task_id}-{tag}-{stamp}" if tag else f"{task_id}-{stamp}"
    return validate_job_dir_path(project_root / "job" / name)


def require_harbor_cli() -> None:
    harbor_bin = shutil.which("harbor")
    if harbor_bin is None:
        raise FileNotFoundError("harbor CLI not found on PATH")


def is_trusted_config_file_stat(st: os.stat_result, *, fd: int | None = None) -> bool:
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_nlink == 1
        and not has_unsafe_write_mode(st, fd=fd)
        and st.st_uid == os.geteuid()
    )


def collect_test_scripts(
    tests_dir: Path,
) -> list[test_script]:
    tests_fd, canonical_tests = open_dir_no_symlinks(
        tests_dir,
        context="test directory",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    scripts: list[test_script] = []
    entries_seen = 0
    total_bytes = 0
    try:
        for kind in ("pass", "fail"):
            kind_literal: Literal["pass", "fail"] = "pass" if kind == "pass" else "fail"
            try:
                sub_fd = open_dir_checked(
                    kind,
                    label=str(canonical_tests / kind),
                    context="test directory",
                    dir_fd=tests_fd,
                )
            except FileNotFoundError:
                continue
            try:
                if not is_trusted_config_dir_stat(os.fstat(sub_fd), fd=sub_fd):
                    raise ValueError(
                        f"untrusted test directory: {canonical_tests / kind}"
                    )
                names: list[str] = []
                with os.scandir(sub_fd) as scanner:
                    for entry in scanner:
                        entries_seen += 1
                        if entries_seen > max_test_dir_entries:
                            raise ValueError(
                                f"test directory exceeds entry cap ({max_test_dir_entries})"
                            )
                        if entry.name.endswith(".sh"):
                            names.append(entry.name)
                names.sort()
                for name in names:
                    script_count = len(scripts)
                    if script_count >= max_test_scripts:
                        raise ValueError(
                            f"test suite exceeds script cap ({max_test_scripts})"
                        )
                    remaining = max_total_test_script_bytes - total_bytes
                    if remaining <= 0:
                        raise ValueError(
                            f"test suite exceeds total byte cap ({max_total_test_script_bytes})"
                        )
                    script_label = str(canonical_tests / kind / name)
                    with open_regular_file_checked(
                        name,
                        max_bytes=min(max_metadata_file_bytes, remaining),
                        label=script_label,
                        context=f"test script {name}",
                        dir_fd=sub_fd,
                    ) as (reader, file_st):
                        if not is_trusted_config_file_stat(file_st, fd=reader.fileno()):
                            raise ValueError(f"untrusted test script: {script_label}")
                        content = read_bounded_text(
                            reader,
                            max_bytes=min(max_metadata_file_bytes, remaining),
                            label=script_label,
                            context=f"test script {name}",
                        )
                    total_bytes += len(content.encode("utf-8"))
                    if total_bytes > max_total_test_script_bytes:
                        raise ValueError(
                            f"test suite exceeds total byte cap ({max_total_test_script_bytes})"
                        )
                    scripts.append(
                        test_script(
                            kind=kind_literal,
                            path=canonical_tests / kind / name,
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


def should_skip_project_child(child: Path) -> bool:
    return (
        child.name.startswith(".")
        or child.name in ignored_project_dirs
        or not is_trusted_config_dir(child)
    )


def discover_tests_dir(root: Path) -> Path:
    """Find unique `<root>/<pkg>/test` directory containing `pass` or `fail`."""
    if not is_trusted_config_dir(root):
        raise FileNotFoundError(
            f"no `<pkg>/test/{{pass,fail}}` directory found under {root}; pass --tests"
        )
    candidates: list[Path] = []
    for child in sorted(root.iterdir()):
        if should_skip_project_child(child):
            continue
        test_dir = child / "test"
        if not is_trusted_config_dir(test_dir):
            continue
        has_valid_subdir = False
        for sub_name in ("pass", "fail"):
            sub_dir = test_dir / sub_name
            try:
                sub_st = os.lstat(sub_dir)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(sub_st.st_mode):
                raise ValueError(f"symlink refused in test directory: {sub_dir}")
            if stat.S_ISDIR(sub_st.st_mode):
                try:
                    sub_fd = os.open(sub_dir, safe_dir_open_flags)
                except OSError as err:
                    raise ValueError(f"untrusted test directory: {sub_dir}") from err
                try:
                    if not is_trusted_config_dir_stat(os.fstat(sub_fd), fd=sub_fd):
                        raise ValueError(f"untrusted test directory: {sub_dir}")
                finally:
                    os.close(sub_fd)
                has_valid_subdir = True
        if has_valid_subdir:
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


def is_strict_step_dir(subdir_label: str, *, strict: bool) -> bool:
    return strict and subdir_label.startswith("steps/")


def collect_task_referenced_env_vars(
    task_dir: Path,
    task_toml: Mapping[str, object],
    *,
    strict: bool = False,
) -> frozenset[str]:
    referenced = set(collect_task_toml_env_vars(task_toml))
    target_filenames = (canonical_compose_filename,) if strict else compose_filenames
    for subdir_label, sub_dir in discover_compose_dirs(task_dir):
        if is_strict_step_dir(subdir_label, strict=strict):
            continue
        dir_fd = open_dir_checked(
            sub_dir,
            label=subdir_label,
            context=f"task {subdir_label}",
        )
        try:
            for filename in target_filenames:
                try:
                    _ = os.stat(
                        filename,
                        dir_fd=dir_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                rel_label = sanitize_terminal_text(f"{subdir_label}/{filename}")
                text = read_regular_text(
                    filename,
                    label=rel_label,
                    context=rel_label,
                    dir_fd=dir_fd,
                )
                parsed = parse_compose_manifest(text, filename=rel_label)
                services = parsed.get("services")
                if not isinstance(services, Mapping):
                    continue
                for svc in cast(Mapping[object, object], services).values():
                    if not isinstance(svc, Mapping):
                        continue
                    svc_env = cast(Mapping[object, object], svc).get("environment")
                    if isinstance(svc_env, Mapping):
                        for val in cast(Mapping[object, object], svc_env).values():
                            if isinstance(val, str):
                                referenced.update(env_var_re.findall(val))
        finally:
            os.close(dir_fd)
    return frozenset(referenced)


def merge_disjoint_env_maps(
    *labeled_maps: tuple[str, Mapping[str, str]],
) -> dict[str, str]:
    merged: dict[str, str] = {}
    owners: dict[str, str] = {}
    for label, env_map in labeled_maps:
        for key, value in env_map.items():
            if key in owners:
                raise ValueError(
                    f"conflicting environment variable {key!r} defined in both {owners[key]} and {label}"
                )
            owners[key] = label
            merged[key] = value
    return merged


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


def has_valid_bare_tld_case(raw_tld: str, *, has_url_delims: bool) -> bool:
    return (
        has_url_delims
        or raw_tld.islower()
        or raw_tld.isupper()
        or (
            len(raw_tld) >= min_title_tld_len
            and raw_tld[0].isupper()
            and raw_tld[1:].islower()
        )
    )


def looks_like_jwt_token(raw_labels: Sequence[str], *, has_url_delims: bool) -> bool:
    return (
        not has_url_delims
        and len(raw_labels) == jwt_label_count
        and raw_labels[0].startswith("eyJ")
    )


def is_blocked_allowlist_host(lower: str) -> bool:
    return lower in blocked_allowlist_hosts or lower.endswith(
        blocked_allowlist_suffixes
    )


def is_octal_ipv4_part(part: str) -> bool:
    return len(part) >= min_octal_len and part.startswith("0")


def is_single_ipv4_part(parts: Sequence[str]) -> bool:
    return len(parts) == min_ipv4_parts


def has_ipv4_part_count(parts: Sequence[str]) -> bool:
    return min_ipv4_parts <= len(parts) <= max_ipv4_parts


def is_non_canonical_ipv4_literal(host: str, *, allow_small_int: bool) -> bool:
    cleaned = host.strip().rstrip(".")
    if not cleaned:
        return False
    parts = cleaned.split(".")
    if not has_ipv4_part_count(parts):
        return False
    if not all(non_canonical_ipv4_part_re.fullmatch(part) for part in parts):
        return False
    if is_single_ipv4_part(parts):
        part = parts[0]
        if part.lower().startswith("0x"):
            return True
        if is_octal_ipv4_part(part):
            return True
        try:
            num = int(part, 10)
        except ValueError:
            return False
        if allow_small_int:
            return 0 <= num <= max_uint32_ipv4_int
        return min_uint32_ipv4_int <= num <= max_uint32_ipv4_int
    try:
        _ = socket.inet_aton(cleaned)
    except OSError:
        return True
    return True


def is_numeric_port_split(sep: str, right: str) -> bool:
    return bool(sep) and right.isdigit()


def is_invalid_bracket_port_tail(rest: str) -> bool:
    return bool(rest) and (not rest.startswith(":") or not rest[1:].isdigit())


def has_url_scheme_probe(probed: str) -> bool:
    return (
        "://" in probed
        or ":\\" in probed
        or probed.startswith("//")
        or scheme_prefix_re.match(probed) is not None
    )


def normalize_url_probe(raw_val: str) -> str:
    return raw_val.lstrip(leading_c0_space_chars).translate(url_strip_ws_table)


def looks_like_endpoint_value(raw_val: str) -> bool:
    probed = normalize_url_probe(raw_val)
    if not probed:
        return False
    if has_url_scheme_probe(probed):
        return True
    val = raw_val.strip()
    if any(ch.isspace() for ch in val):
        return False
    val = val.removeprefix("//")
    has_url_delims = any(ch in val for ch in ("/", "?", "#", "@"))
    authority = val.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if not authority:
        return False
    if "@" in authority:
        authority = authority.rsplit("@", 1)[1]
    if not authority:
        return False
    host_part = authority
    if authority.startswith("["):
        bracket_end = authority.find("]")
        if bracket_end <= 1:
            return False
        host_part = authority[1:bracket_end]
        rest = authority[bracket_end + 1 :]
        if is_invalid_bracket_port_tail(rest):
            return False
        try:
            _ = ipaddress.ip_address(host_part)
        except ValueError:
            return False
        return True
    has_port = False
    if ":" in authority:
        left, sep, right = authority.rpartition(":")
        if is_numeric_port_split(sep, right):
            port_num = int(right)
            if min_port <= port_num <= max_port:
                host_part = left
                has_port = True
            else:
                return False
        else:
            try:
                _ = ipaddress.ip_address(authority)
            except ValueError:
                return False
            return True
    try:
        _ = ipaddress.ip_address(host_part)
    except ValueError:
        pass
    else:
        return True
    allow_small_int = has_port or has_url_delims
    if is_non_canonical_ipv4_literal(host_part, allow_small_int=allow_small_int):
        return True
    lower = host_part.lower().rstrip(".")
    if not lower:
        return False
    if is_blocked_allowlist_host(lower):
        return True
    if has_port:
        labels = lower.split(".")
        return all(hostname_label_re.fullmatch(label) for label in labels)
    raw_trimmed = host_part.rstrip(".")
    raw_labels = raw_trimmed.split(".")
    if looks_like_jwt_token(raw_labels, has_url_delims=has_url_delims):
        return False
    raw_tld = raw_labels[-1]
    if not has_valid_bare_tld_case(raw_tld, has_url_delims=has_url_delims):
        return False
    labels = lower.split(".")
    return (
        len(labels) >= min_hostname_labels
        and all(hostname_label_re.fullmatch(label) for label in labels)
        and tld_label_re.fullmatch(labels[-1]) is not None
    )


def is_ip_address_family(family: int) -> bool:
    return family in (socket.AF_INET, socket.AF_INET6)


def resolve_public_endpoint_host(hostname: str, *, env_key: str) -> None:
    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError as err:
        raise ValueError(
            f"endpoint host {hostname!r} in env var {env_key!r} failed DNS resolution: {err}"
        ) from err
    if not infos:
        raise ValueError(
            f"endpoint host {hostname!r} in env var {env_key!r} resolved to no IP addresses"
        )
    for family, _, _, _, sockaddr in infos:
        if not is_ip_address_family(family):
            raise ValueError(
                f"endpoint host {hostname!r} in env var {env_key!r} resolved to unsupported address family {family}"
            )
        raw_ip = str(sockaddr[0])
        if "%" in raw_ip:
            raise ValueError(
                f"endpoint host {hostname!r} in env var {env_key!r} resolved to scoped address {raw_ip!r}"
            )
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError as err:
            raise ValueError(
                f"endpoint host {hostname!r} in env var {env_key!r} resolved to invalid IP {raw_ip!r}"
            ) from err
        if is_restricted_ip_address(addr):
            raise ValueError(
                f"endpoint host {hostname!r} in env var {env_key!r} resolved to non-global IP {raw_ip!r}"
            )


def is_disallowed_endpoint_hostname(hostname: str, netloc: str) -> bool:
    return not hostname or "*" in hostname or "[" in netloc or "]" in netloc


def is_invalid_optional_port(port: int | None) -> bool:
    return port is not None and (port < min_port or port > max_port)


def is_https_with_netloc(parsed: urllib.parse.SplitResult) -> bool:
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


def has_embedded_url_credentials(parsed: urllib.parse.SplitResult) -> bool:
    return (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
    )


def is_clean_endpoint_raw_value(raw_val: str) -> bool:
    return (
        bool(raw_val)
        and raw_val == raw_val.strip()
        and not has_control_chars(raw_val)
        and not any(ch.isspace() for ch in raw_val)
        and "\\" not in raw_val
    )


def validate_public_endpoint_url(
    key: str,
    raw_val: str,
    *,
    allow_bare_host: bool,
    resolve_dns: bool,
) -> None:
    if not is_clean_endpoint_raw_value(raw_val):
        raise ValueError(
            f"invalid endpoint URL in env var {key!r}: must be a clean https URL without whitespace or control chars"
        )
    parse_target = (
        f"https://{raw_val}" if allow_bare_host and "://" not in raw_val else raw_val
    )
    parsed = urllib.parse.urlsplit(parse_target)
    if has_embedded_url_credentials(parsed):
        raise ValueError(
            f"endpoint URL in env var {key!r} cannot contain embedded credentials"
        )
    if not is_https_with_netloc(parsed):
        raise ValueError(f"endpoint URL in env var {key!r} must use https")
    if parsed.netloc.endswith(":"):
        raise ValueError(f"endpoint URL in env var {key!r} cannot have an empty port")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError(f"invalid endpoint port in env var {key!r}") from None
    if is_invalid_optional_port(port):
        raise ValueError(f"invalid endpoint port in env var {key!r}")
    hostname = parsed.hostname
    if hostname is None:
        raise ValueError(
            f"endpoint URL in env var {key!r} must specify a valid hostname"
        )
    if is_disallowed_endpoint_hostname(hostname, parsed.netloc):
        raise ValueError(
            f"endpoint URL in env var {key!r} must specify a valid hostname"
        )
    try:
        _ = ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"endpoint URL in env var {key!r} must use a hostname, not an IP literal ({hostname!r})"
        )
    if is_non_canonical_ipv4_literal(hostname, allow_small_int=True):
        raise ValueError(
            f"endpoint URL in env var {key!r} must use a hostname, not an IP literal ({hostname!r})"
        )
    _ = validate_allowed_host(hostname)
    if resolve_dns:
        resolve_public_endpoint_host(hostname, env_key=key)


def is_endpoint_host_env_key(key: str) -> bool:
    return key.upper() in endpoint_env_host_names


def is_endpoint_url_env_key(key: str) -> bool:
    upper = key.upper()
    return upper in endpoint_env_url_names or upper.endswith(endpoint_env_url_suffixes)


def validate_known_endpoint_key(
    key: str,
    raw_val: str,
    *,
    resolve_dns: bool,
) -> bool:
    if is_endpoint_url_env_key(key):
        validate_public_endpoint_url(
            key,
            raw_val,
            allow_bare_host=False,
            resolve_dns=resolve_dns,
        )
        return True
    if is_endpoint_host_env_key(key):
        validate_public_endpoint_url(
            key,
            raw_val,
            allow_bare_host=True,
            resolve_dns=resolve_dns,
        )
        return True
    return False


def validate_endpoint_env_values(
    shared_env: Mapping[str, str],
    preset_env: Mapping[str, str] | None = None,
    *,
    resolve_dns: bool = False,
) -> None:
    for key, raw_val in shared_env.items():
        if validate_known_endpoint_key(
            key,
            raw_val,
            resolve_dns=resolve_dns,
        ):
            continue
        probed = normalize_url_probe(raw_val)
        if has_url_scheme_probe(probed):
            lower_probed = probed.lower()
            if any(
                lower_probed.startswith(f"{scheme}://")
                for scheme in allowed_shared_dsn_schemes
            ):
                continue
            validate_public_endpoint_url(
                key,
                raw_val,
                allow_bare_host=False,
                resolve_dns=resolve_dns,
            )
    if preset_env is None:
        return
    for key, raw_val in preset_env.items():
        if validate_known_endpoint_key(
            key,
            raw_val,
            resolve_dns=resolve_dns,
        ):
            continue
        if looks_like_endpoint_value(raw_val):
            raise ValueError(
                f"unknown endpoint env var {key!r} in preset env; value looks like a URL or host[:port]"
            )


def expand_env_value(
    key: str,
    template: str,
    base_env: Mapping[str, str],
) -> str:
    _ = validate_env_key(key, label="ria.toml env var")
    if is_blocked_host_env_key(key):
        raise ValueError(
            f"ria.toml env cannot set restricted host control variable: {key!r}"
        )
    out: list[str] = []
    missing: list[str] = []
    idx = 0
    length = len(template)
    while idx < length:
        ch = template[idx]
        if ch != "$":
            out.append(ch)
            idx += 1
            continue
        matched = env_var_re.match(template, idx)
        if matched is None:
            raise ValueError(
                f"unsupported env interpolation syntax in ria.toml env[{key!r}]: only plain ${{NAME}} is allowed"
            )
        var_name = matched.group(1)
        if is_blocked_host_env_key(var_name):
            raise ValueError(
                f"ria.toml env[{key!r}] cannot reference restricted host variable: {var_name!r}"
            )
        val = base_env.get(var_name, "")
        if not val:
            missing.append(var_name)
        else:
            out.append(val)
        idx = matched.end()
    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"unset environment variable(s) referenced in ria.toml env[{key!r}]: {joined}"
        )
    expanded = "".join(out)
    if has_control_chars(expanded):
        raise ValueError(
            f"ria.toml env[{key!r}] value cannot contain control characters"
        )
    return expanded


def expand_env(
    raw: Mapping[str, str],
    base_env: Mapping[str, str],
) -> dict[str, str]:
    """Expand `${VAR}` references against `base_env`, failing loudly when unset."""
    return {
        key: expand_env_value(
            key,
            template,
            base_env,
        )
        for key, template in raw.items()
    }


def read_task_id(task_dir: Path) -> str:
    return task_id_from_toml(load_task_toml(task_dir), fallback=task_dir.resolve().name)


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


def is_exact_identity_template(
    key: str,
    template: str,
    refs: Sequence[str],
) -> bool:
    return list(refs) == [key] and template == f"${{{key}}}"


def is_endpoint_env_key(key: str) -> bool:
    return is_endpoint_url_env_key(key) or is_endpoint_host_env_key(key)


def validate_endpoint_env_templates(
    templates: Mapping[str, str], *, label: str
) -> None:
    for key, template in templates.items():
        if not is_endpoint_env_key(key):
            continue
        refs = sorted(extract_plain_env_refs(template))
        if not refs:
            continue
        if not is_exact_identity_template(
            key,
            template,
            refs,
        ):
            joined = ", ".join(repr(ref) for ref in refs)
            raise ValueError(
                f"{label} endpoint var {key!r} cannot interpolate env var(s) {joined}; use a literal https URL or exact identity ${{{key}}}"
            )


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


def has_incomplete_dockerfile(parsed_df: parsed_dockerfile) -> bool:
    return parsed_df.trailing_continuation or any(
        entry.heredoc_unclosed for entry in parsed_df.entries
    )


def append_agent_attestation_to_dockerfile(
    target: Path,
    *,
    task_toml: Mapping[str, object],
    preset: agent_preset,
) -> None:
    if preset.agent in builtin_agents:
        return
    valid_names = {item.value for item in agent_name}
    agent_key = preset.agent
    if agent_key not in valid_names:
        return
    target_agent = agent_name(agent_key)
    locked_bin = agent_lock[target_agent].binary
    if locked_bin is None:
        return

    match (
        task_toml.get("agent"),
        task_toml.get("environment"),
        task_toml.get("metadata"),
    ):
        case (Mapping(), Mapping(), Mapping()):
            agent_map = cast(Mapping[str, object], task_toml["agent"])
            env_map = cast(Mapping[str, object], task_toml["environment"])
            meta_map = cast(Mapping[str, object], task_toml["metadata"])
        case _:
            raise ValueError("cannot attest agent binary: incomplete strict task.toml")
    hc_table = env_map.get("healthcheck")
    raw_hc_cmd = (
        cast(Mapping[str, object], hc_table).get("command")
        if isinstance(hc_table, Mapping)
        else None
    )
    match (agent_map.get("user"), meta_map.get("task_id"), raw_hc_cmd):
        case (str() as agent_user, str() as task_id, str() as hc_cmd):
            pass
        case _:
            raise ValueError(
                "cannot attest agent binary: missing agent.user or healthcheck.command"
            )
    parsed_hc = parse_canonical_healthcheck_command(hc_cmd, task_id=task_id)
    if parsed_hc is None:
        raise ValueError(
            "cannot attest agent binary: non-canonical healthcheck.command"
        )
    hc_ria_bin = parsed_hc[0]

    env_dir_fd = open_dir_checked(
        target / "environment",
        label="environment",
        context="agent attestation",
    )
    try:
        df_text = read_regular_text(
            "Dockerfile",
            max_bytes=max_metadata_file_bytes,
            label="environment/Dockerfile",
            context="agent attestation",
            dir_fd=env_dir_fd,
        )
        parsed_df = parse_dockerfile(df_text)
        if has_incomplete_dockerfile(parsed_df):
            raise ValueError(
                "environment/Dockerfile cannot end with an active line continuation or unclosed heredoc"
            )
        attest_layers = render_agent_attestation_dockerfile_layers(
            target_agent,
            agent_user=agent_user,
            hc_ria_bin=hc_ria_bin,
        )
        updated = df_text.rstrip() + "\n" + "\n".join(attest_layers) + "\n"
        write_regular_text_pinned(
            env_dir_fd,
            "Dockerfile",
            updated,
            overwrite=True,
            label="environment/Dockerfile",
            context="agent attestation",
        )
    finally:
        os.close(env_dir_fd)


def stage_agy_oauth_adapter(
    harbor_cwd: Path, *, adapter_path: Path | None = None
) -> Path:
    src_path = (
        adapter_path
        if adapter_path is not None
        else Path(__file__).resolve().with_name("agy_oauth.py")
    )
    adapter_src = read_regular_text(
        src_path,
        max_bytes=max_metadata_file_bytes,
        context="agy oauth adapter",
        allow_hardlinks=True,
    )
    adapter_dir = harbor_cwd / "agy_adapter"
    dir_fd, canonical_dir = open_dir_no_symlinks(
        adapter_dir,
        context="agy oauth adapter",
        allow_create=True,
        create_mode=private_dir_mode,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        os.fchmod(dir_fd, private_dir_mode)
        write_regular_text_pinned(
            dir_fd,
            "ria_agy_oauth.py",
            adapter_src,
            mode=private_file_mode,
            overwrite=False,
            label=str(canonical_dir / "ria_agy_oauth.py"),
            context="agy oauth adapter",
        )
    finally:
        os.close(dir_fd)
    return canonical_dir


def format_kwarg(value: str | float | bool) -> str:
    match value:
        case bool():
            return "true" if value else "false"
        case _:
            return str(value)


def validate_effort_value(value: str) -> str:
    cleaned = validate_cli_scalar(value, label="agent effort")
    if cleaned not in allowed_reasoning_efforts:
        allowed = ", ".join(sorted(allowed_reasoning_efforts))
        raise ValueError(
            f"invalid agent effort {value!r}: must be one of {{{allowed}}}"
        )
    return cleaned


def has_oauth_tokens(*, has_access: bool, has_refresh: bool) -> bool:
    return has_access or has_refresh


def has_group_or_world_perms(file_st: os.stat_result) -> bool:
    return bool(stat.S_IMODE(file_st.st_mode) & 0o077)


def is_invalid_token_path(candidate: Path) -> bool:
    return (
        ".." in candidate.parts or not candidate.name or candidate.name in {".", ".."}
    )


def validate_agy_oauth_token_file(candidate: Path) -> Path:
    if is_invalid_token_path(candidate):
        raise ValueError(f"invalid agy consumer OAuth token path: {candidate}")
    missing_hint = "on macOS run `AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 agy` to sign in and write a portable consumer OAuth token file"
    try:
        parent_fd, canonical_parent = open_dir_no_symlinks(
            candidate.parent,
            context="agy oauth token",
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=True,
        )
    except FileNotFoundError as err:
        raise ValueError(
            f"agy consumer OAuth token file not found at {candidate}; {missing_hint}"
        ) from err
    token_label = canonical_parent / candidate.name
    try:
        try:
            with open_regular_file_checked(
                candidate.name,
                max_bytes=max_metadata_file_bytes,
                label=str(token_label),
                context="agy oauth token",
                dir_fd=parent_fd,
            ) as (reader, file_st):
                if not is_trusted_config_file_stat(file_st, fd=reader.fileno()):
                    raise ValueError(
                        f"untrusted agy consumer OAuth token file refused: {token_label}"
                    )
                if has_group_or_world_perms(file_st):
                    raise ValueError(
                        f"agy consumer OAuth token file must not be group/world accessible (chmod 600): {token_label}"
                    )
                raw_text = read_bounded_text(
                    reader,
                    max_bytes=max_metadata_file_bytes,
                    label=str(token_label),
                    context="agy oauth token",
                )
        except FileNotFoundError as err:
            raise ValueError(
                f"agy consumer OAuth token file not found at {token_label}; {missing_hint}"
            ) from err
    finally:
        os.close(parent_fd)

    check_json_nesting_depth(raw_text, label=str(token_label))
    try:
        payload = cast(object, json.loads(raw_text))
    except json.JSONDecodeError, UnicodeDecodeError:
        raise ValueError(
            f"invalid agy consumer OAuth token file at {token_label}: expected valid JSON; {missing_hint}"
        ) from None
    match payload:
        case dict():
            data = cast(dict[str, object], payload)
        case _:
            raise ValueError(
                f"invalid agy consumer OAuth token file at {token_label}: expected JSON object; {missing_hint}"
            )
    auth_method = data.get("auth_method")
    if auth_method != "consumer":
        raise ValueError(
            f"invalid agy consumer OAuth token file at {token_label}: expected auth_method 'consumer'; {missing_hint}"
        )
    raw_token = data.get("token")
    match raw_token:
        case dict():
            token_obj = cast(dict[str, object], raw_token)
        case _:
            raise ValueError(
                f"invalid agy consumer OAuth token file at {token_label}: missing token object; {missing_hint}"
            )
    access_tok = token_obj.get("access_token")
    refresh_tok = token_obj.get("refresh_token")
    has_access = isinstance(access_tok, str) and bool(access_tok.strip())
    has_refresh = isinstance(refresh_tok, str) and bool(refresh_tok.strip())
    if not has_oauth_tokens(has_access=has_access, has_refresh=has_refresh):
        raise ValueError(
            f"invalid agy consumer OAuth token file at {token_label}: token missing access_token or refresh_token; {missing_hint}"
        )
    return token_label


def is_invalid_token_path_str(raw_path_val: str) -> bool:
    return has_control_chars(raw_path_val) or ".." in Path(raw_path_val).parts


def is_nonempty_str(val: str | None) -> bool:
    return val is not None and bool(val.strip())


def is_agy_oauth_requested(raw_path_val: str, *, force_enabled: bool) -> bool:
    return bool(raw_path_val) or force_enabled


def resolve_agy_oauth_token_if_enabled(
    preset: agent_preset,
    *,
    expanded_shared: Mapping[str, str],
    expanded_preset: Mapping[str, str],
) -> Path | None:
    for shared_key in sorted(agy_oauth_env_keys):
        if shared_key in expanded_shared:
            raise ValueError(
                f"{shared_key!r} must be set under [agent.<preset>].env, not shared [env]"
            )
    if preset.agent != "antigravity-cli":
        return None
    raw_path_val = expanded_preset.get("AGY_OAUTH_TOKEN_PATH", "").strip()
    raw_force = expanded_preset.get("AGY_FORCE_OAUTH")
    force_enabled = False
    if raw_force is not None:
        lower_force = raw_force.strip().lower()
        if lower_force in agy_oauth_truthy_values:
            force_enabled = True
        elif lower_force in agy_oauth_falsy_values:
            force_enabled = False
        else:
            raise ValueError(
                "AGY_FORCE_OAUTH must be a boolean value (1/true or 0/false)"
            )
    if not is_agy_oauth_requested(raw_path_val, force_enabled=force_enabled):
        return None
    for env_map in (expanded_preset, expanded_shared):
        for key in sorted(agy_oauth_conflict_keys):
            val = env_map.get(key)
            if is_nonempty_str(val):
                raise ValueError(
                    f"antigravity-cli consumer OAuth conflicts with {key!r}; remove {key!r} or disable AGY_FORCE_OAUTH/AGY_OAUTH_TOKEN_PATH"
                )
    if raw_path_val:
        if is_invalid_token_path_str(raw_path_val):
            raise ValueError(f"invalid AGY_OAUTH_TOKEN_PATH: {raw_path_val!r}")
        candidate = Path(raw_path_val).expanduser()
    else:
        candidate = (
            Path.home() / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
        )
    return validate_agy_oauth_token_file(candidate)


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
    resolve_endpoints: bool = False,
    adapter_parent_dir: Path | None = None,
    referenced_shared_keys: frozenset[str] | None = None,
    strict_agy_attest: bool = False,
) -> tuple[list[str], dict[str, str], tuple[str, ...]]:
    validate_endpoint_env_templates(shared_env or {}, label="ria.toml [env]")
    validate_endpoint_env_templates(preset.env, label=f"[agent.{preset.agent}].env")
    expanded_shared = expand_env(shared_env or {}, lookup_env)
    expanded_preset = expand_env(preset.env, lookup_env)
    oauth_token_path = resolve_agy_oauth_token_if_enabled(
        preset,
        expanded_shared=expanded_shared,
        expanded_preset=expanded_preset,
    )
    agent_override = agy_oauth_agent_import if oauth_token_path is not None else None
    cmd = base_harbor_command(
        task_dir,
        job_dir,
        agent=preset.agent,
        env_backend=env_backend,
        agent_import_override=agent_override,
    )
    resolved_model = model if model is not None else preset.model
    if resolved_model is not None:
        cmd.extend(["-m", validate_model_name(resolved_model)])
    resolved_effort = effort if effort is not None else preset.effort
    if resolved_effort is not None:
        cmd.extend(["--effort", validate_effort_value(resolved_effort)])
    if resolve_endpoints and preset.allow_hosts:
        resolve_allowed_hosts_dns(preset.allow_hosts, label="preset.allow_hosts")
    for host in preset.allow_hosts:
        cmd.extend(["--allow-agent-host", host])
    for key, val in preset.kwargs.items():
        cmd.extend(["--ak", f"{key}={format_kwarg(val)}"])

    effective_preset_env = (
        {k: v for k, v in expanded_preset.items() if k not in agy_oauth_env_keys}
        if oauth_token_path is not None
        else expanded_preset
    )
    full_explicit_env = merge_disjoint_env_maps(
        ("[env]", expanded_shared),
        (f"[agent.{preset.agent}].env", effective_preset_env),
    )
    validate_endpoint_env_values(
        expanded_shared,
        effective_preset_env,
        resolve_dns=resolve_endpoints,
    )
    host_env = select_harbor_host_env(env_backend, os.environ)
    _ = merge_disjoint_env_maps(
        ("host_env", host_env),
        ("ria.toml env", full_explicit_env),
    )
    scoped_shared = (
        {k: v for k, v in expanded_shared.items() if k in referenced_shared_keys}
        if referenced_shared_keys is not None
        else expanded_shared
    )
    exported_explicit_env = merge_disjoint_env_maps(
        ("[env]", scoped_shared),
        (f"[agent.{preset.agent}].env", effective_preset_env),
    )
    adapter_env: dict[str, str] = {}
    if oauth_token_path is not None:
        adapter_env["RIA_AGY_OAUTH_TOKEN_PATH"] = str(oauth_token_path)
        if strict_agy_attest:
            adapter_env["RIA_AGY_BINARY_SHA256"] = ",".join(
                f"{arch}:{libc}={sha}"
                for (arch, libc), sha in antigravity_binary_sha256.items()
            )
        if adapter_parent_dir is not None:
            adapter_dir = stage_agy_oauth_adapter(adapter_parent_dir)
            adapter_env["PYTHONPATH"] = str(adapter_dir)
    child_env = merge_disjoint_env_maps(
        ("host_env", host_env),
        ("ria.toml env", exported_explicit_env),
        ("ria oauth adapter", adapter_env),
    )
    reported_set = set(exported_explicit_env.keys())
    if oauth_token_path is not None:
        reported_set.add("RIA_AGY_OAUTH_TOKEN_PATH")
    return cmd, child_env, tuple(sorted(reported_set))


def enter_isolated_harbor_cwd(stack: ExitStack) -> Path:
    cwd_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-cwd-"))
    os.chmod(cwd_root, private_dir_mode)
    return Path(cwd_root)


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


@dataclass(frozen=True, slots=True)
class test_script:
    kind: Literal["pass", "fail"]
    path: Path
    content: str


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


def is_valid_kwarg_key(key: str) -> bool:
    return kwarg_key_re.fullmatch(key) is not None and not key.startswith("-")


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


def run_tests(
    task_dir: Path,
    *,
    tests: Path | None = None,
    env: str = "docker",
    into: Path | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    dangerously_allow_modal_compose: bool = False,
    root: Path | None = None,
    jobs: int = default_test_jobs,
) -> test_suite_result:
    """Run `<pkg>/test/{pass,fail}/*.sh` scripts via `harbor run -a oracle`."""
    if jobs <= 0:
        raise ValueError(f"jobs must be >= 1, got {jobs}")
    if jobs > max_test_jobs:
        raise ValueError(f"jobs must be <= {max_test_jobs}, got {jobs}")
    _ = validate_backend_identifier(env)

    with ExitStack() as stack:
        task_fd, canonical_task = open_task_dir_fd(task_dir)
        task_fd_open = True

        def close_task_fd() -> None:
            nonlocal task_fd_open
            if task_fd_open:
                task_fd_open = False
                os.close(task_fd)

        _ = stack.callback(close_task_fd)
        config_fd, config_root, job_base = open_config_context(
            stack,
            canonical_task,
            root=root,
        )
        cfg = (
            load_config_from_fd(config_fd, config_root)
            if config_fd is not None and config_root is not None
            else ria_config()
        )
        validate_endpoint_env_templates(cfg.env, label="ria.toml [env]")
        if not dangerously_allow_vanilla_tasks:
            for key, template in cfg.env.items():
                for src_name in sorted(extract_plain_env_refs(template)):
                    if is_blocked_host_env_key(src_name):
                        raise ValueError(
                            f"ria.toml [env].{key} cannot reference restricted host variable: {src_name!r}"
                        )
                    if src_name != key:
                        raise ValueError(
                            f"ria.toml [env].{key} cannot alias host env var {src_name!r} in strict mode; use identity passthrough ${{{key}}}"
                        )
        lookup_env = load_env_lookup_from_fd(config_fd, config_root)

        tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-test-"))
        tmp_base = Path(tmp_root)
        os.chmod(tmp_base, private_dir_mode)
        verified_snapshot = tmp_base / "verified-task"
        copy_task_tree_from_fd(task_fd, verified_snapshot)
        close_task_fd()

        task_id = read_task_id(verified_snapshot)
        task_toml = load_task_toml(verified_snapshot)

        expanded_shared = expand_env(cfg.env, lookup_env)
        validate_endpoint_env_values(expanded_shared, resolve_dns=True)
        host_env = select_harbor_host_env(env, os.environ)
        _ = merge_disjoint_env_maps(("host_env", host_env), ("[env]", expanded_shared))
        allowed_compose_vars = frozenset(expanded_shared.keys())
        referenced_shared = collect_task_referenced_env_vars(
            verified_snapshot,
            task_toml,
            strict=not dangerously_allow_vanilla_tasks,
        )
        scoped_shared = {
            k: v for k, v in expanded_shared.items() if k in referenced_shared
        }
        child_env = merge_disjoint_env_maps(
            ("host_env", host_env),
            ("[env]", scoped_shared),
        )

        tests_dir = tests if tests is not None else discover_tests_dir(job_base)
        scripts = collect_test_scripts(tests_dir)
        require_harbor_cli()

        suite_job_dir = ensure_private_job_dir(
            resolve_job_dir(
                job_base,
                task_id,
                tag="test",
                into=into,
            )
        )
        cases = execute_test_cases(
            scripts,
            verified_snapshot=verified_snapshot,
            tmp_base=tmp_base,
            display_task_dir=canonical_task,
            suite_job_dir=suite_job_dir,
            env=env,
            child_env=child_env,
            allowed_compose_vars=allowed_compose_vars,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            dangerously_allow_modal_compose=dangerously_allow_modal_compose,
            workers=min(jobs, len(scripts)),
        )
        return test_suite_result(
            task_id=task_id,
            job_dir=suite_job_dir,
            cases=cases,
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
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    dangerously_allow_modal_compose: bool = False,
    root: Path | None = None,
) -> run_result:
    """Run a built Harbor task via `harbor run` using a `ria.toml` preset."""
    if qa and dangerously_allow_vanilla_tasks:
        raise ValueError(
            "--qa cannot be combined with --dangerously-allow-vanilla-tasks"
        )
    _ = validate_backend_identifier(env)
    with ExitStack() as stack:
        task_fd, canonical_task = open_task_dir_fd(task_dir)
        task_fd_open = True

        def close_task_fd() -> None:
            nonlocal task_fd_open
            if task_fd_open:
                task_fd_open = False
                os.close(task_fd)

        _ = stack.callback(close_task_fd)
        config_fd, config_root, job_base = open_config_context(
            stack,
            canonical_task,
            root=root,
        )
        cfg = (
            load_config_from_fd(config_fd, config_root)
            if config_fd is not None and config_root is not None
            else ria_config()
        )
        preset = resolve_preset(
            agent,
            cfg,
            searched_cwd=job_base if config_root is None else None,
        )
        if not dangerously_allow_vanilla_tasks:
            validate_strict_agent_preset(
                preset,
                resolved_model=model,
                shared_env_templates=cfg.env,
            )
        lookup_env = load_env_lookup_from_fd(config_fd, config_root)

        tmp_raw_root = stack.enter_context(
            tempfile.TemporaryDirectory(prefix="ria-run-")
        )
        os.chmod(tmp_raw_root, private_dir_mode)
        raw_snapshot = Path(tmp_raw_root) / "staged-src"
        copy_task_tree_from_fd(task_fd, raw_snapshot)
        close_task_fd()

        task_id = read_task_id(raw_snapshot)
        job_dir = resolve_job_dir(
            job_base,
            task_id,
            tag="qa" if qa else "",
            into=into,
        )
        if not dry_run:
            require_harbor_cli()
            job_dir = ensure_private_job_dir(job_dir)

        if qa:
            tmp_qa_root = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="ria-qa-")
            )
            target = stage_qa_task_in_tempdir(
                raw_snapshot,
                task_id,
                tmp_qa_root,
                allowed_vars=frozenset(cfg.env.keys()),
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )
        else:
            target = Path(tmp_raw_root) / task_id
            if target != raw_snapshot:
                _ = raw_snapshot.rename(target)

        harbor_cwd = None if dry_run else enter_isolated_harbor_cwd(stack)
        task_toml = load_task_toml(target)
        referenced_shared = collect_task_referenced_env_vars(
            target,
            task_toml,
            strict=not dangerously_allow_vanilla_tasks,
        )
        cmd, child_env, env_keys = build_harbor_command(
            canonical_task if dry_run else target,
            job_dir,
            preset,
            env_backend=env,
            model=model,
            effort=effort,
            lookup_env=lookup_env,
            shared_env=cfg.env,
            resolve_endpoints=not dry_run,
            adapter_parent_dir=harbor_cwd,
            referenced_shared_keys=referenced_shared,
            strict_agy_attest=not dangerously_allow_vanilla_tasks,
        )
        allowed_compose_vars = frozenset(cfg.env.keys())
        validate_task_before_harbor(
            target,
            child_env=child_env,
            allowed_vars=allowed_compose_vars,
            env_backend=env,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            dangerously_allow_modal_compose=dangerously_allow_modal_compose,
            preset=preset,
            resolved_model=model,
            shared_env_templates=cfg.env,
            display_task_dir=canonical_task,
            resolve_hosts=not dry_run,
        )
        if not dangerously_allow_vanilla_tasks:
            append_agent_attestation_to_dockerfile(
                target,
                task_toml=task_toml,
                preset=preset,
            )
        if dry_run:
            return run_result(
                tuple(cmd),
                job_dir,
                env_keys,
                0,
                None,
                None,
            )
        assert harbor_cwd is not None
        proc = subprocess.run(
            cmd,
            env=child_env,
            cwd=harbor_cwd,
            stdin=subprocess.DEVNULL,
            check=False,
        )

    reward, exc = read_trial_outcome(job_dir)
    return run_result(
        tuple(cmd),
        job_dir,
        env_keys,
        proc.returncode,
        reward,
        exc,
    )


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


def validate_agent_kwarg(
    agent: str,
    key: str,
    value: str | float | bool,
) -> None:
    if not is_valid_kwarg_key(key):
        raise ValueError(f"invalid agent kwarg name: {key!r}")
    policy = strict_agent_policy.get(agent)
    allowed_map = policy.kwargs if policy is not None else vanilla_allowed_kwargs
    kind = allowed_map.get(key)
    if kind is None:
        allowed_text = ", ".join(sorted(allowed_map)) if allowed_map else "none"
        raise ValueError(
            f"agent kwarg {key!r} is not allowed for {agent!r} (allowed: {allowed_text})"
        )
    validate_kwarg_value(
        key,
        value,
        kind,
    )


def stage_task_for_run(
    stack: ExitStack,
    resolved_task: Path,
    task_id: str,
    *,
    qa: bool,
    allowed_vars: frozenset[str] | None = None,
    dangerously_allow_unpinned_containers: bool = False,
) -> Path:
    if qa:
        tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-qa-"))
        return stage_qa_task_in_tempdir(
            resolved_task,
            task_id,
            tmp_root,
            allowed_vars=allowed_vars if allowed_vars is not None else frozenset(),
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
    tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-run-"))
    os.chmod(tmp_root, private_dir_mode)
    staged = Path(tmp_root) / task_id
    copy_task_tree_safe(resolved_task, staged)
    return staged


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


def is_trusted_config_file(path: Path) -> bool:
    try:
        fd = os.open(path, safe_open_flags)
    except OSError:
        return False
    try:
        return is_trusted_config_file_stat(os.fstat(fd), fd=fd)
    finally:
        os.close(fd)
