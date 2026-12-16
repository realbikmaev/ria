import os
import shutil
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import cast

from ria.core.exec_bin import (
    sanitize_path_env,
    validate_trusted_executable_path,
)
from ria.core.file_io import (
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
    private_dir_mode,
)
from ria.parse.agent_lock import (
    agent_lock,
    agent_name,
    antigravity_binary_sha256,
    render_agent_attestation_dockerfile_layers,
)
from ria.parse.dockerfile_lex import (
    parse_dockerfile,
    parsed_dockerfile,
)
from ria.parse.network import resolve_allowed_hosts_dns
from ria.policy.invariants import parse_canonical_healthcheck_command
from ria.run.agy_auth import (
    agy_oauth_agent_import,
    agy_oauth_env_keys,
    resolve_agy_oauth_token_if_enabled,
    stage_agy_oauth_adapter,
)
from ria.run.config import (
    agent_preset,
    builtin_agents,
    validate_backend_identifier,
)
from ria.run.endpoint import (
    validate_endpoint_env_templates,
    validate_endpoint_env_values,
)
from ria.run.env_expand import (
    expand_env,
    merge_disjoint_env_maps,
)
from ria.run.preset_policy import (
    format_kwarg,
    validate_agent_identifier,
    validate_effort_value,
    validate_model_name,
)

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


def has_incomplete_dockerfile(parsed_df: parsed_dockerfile) -> bool:
    return parsed_df.trailing_continuation or any(
        entry.heredoc_unclosed for entry in parsed_df.entries
    )


def require_harbor_cli() -> str:
    raw_bin = shutil.which("harbor", path=sanitize_path_env(os.environ.get("PATH")))
    if raw_bin is None:
        raise FileNotFoundError("harbor CLI not found on PATH")
    return validate_trusted_executable_path(raw_bin, context="harbor CLI")


def select_harbor_host_env(
    env_backend: str, host_env: Mapping[str, str]
) -> dict[str, str]:
    backend_names = backend_host_env_names.get(env_backend, frozenset())
    selected = {
        key: value
        for key, value in host_env.items()
        if key in host_runtime_env_names
        or key in backend_names
        or key.startswith(host_runtime_env_prefixes)
    }
    if "PATH" in selected:
        clean_path = sanitize_path_env(selected["PATH"])
        if clean_path:
            selected["PATH"] = clean_path
        else:
            del selected["PATH"]
    return selected


def enter_isolated_harbor_cwd(stack: ExitStack) -> Path:
    cwd_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-cwd-"))
    os.chmod(cwd_root, private_dir_mode)
    return Path(cwd_root)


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
    harbor_bin: str = "harbor",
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
        harbor_bin=harbor_bin,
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


def base_harbor_command(
    task_dir: Path,
    job_dir: Path,
    *,
    agent: str,
    env_backend: str,
    agent_import_override: str | None = None,
    harbor_bin: str = "harbor",
) -> list[str]:
    safe_agent = (
        agent_import_override
        if agent_import_override is not None
        else validate_agent_identifier(agent)
    )
    safe_backend = validate_backend_identifier(env_backend)
    return [
        harbor_bin,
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
        stripped_df = df_text.rstrip()
        parsed_df = parse_dockerfile(stripped_df)
        if parsed_df.unpinned_directives:
            raise ValueError(
                "environment/Dockerfile cannot use custom BuildKit syntax directives or embedded carriage returns"
            )
        if has_incomplete_dockerfile(parsed_df):
            raise ValueError(
                "environment/Dockerfile cannot end with an active line continuation or unclosed heredoc"
            )
        attest_layers = render_agent_attestation_dockerfile_layers(
            target_agent,
            agent_user=agent_user,
            hc_ria_bin=hc_ria_bin,
        )
        updated = stripped_df + "\n" + "\n".join(attest_layers) + "\n"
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
