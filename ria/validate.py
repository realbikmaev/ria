import math
import os
import re
import shlex
import stat
import sys
import urllib.parse
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import cast

from ria.agent import parse_baked_agent_specs
from ria.codegen import (
    allowed_ria_bins,
    harbor_schema_version,
    render_agent_setup_command,
    render_verifier_test_sh,
)
from ria.compose import compose_filenames, parse_compose_manifest
from ria.container import (
    dockerfile_unpinned_refs_text,
    harbor_gost_port,
    is_digest_pinned_ref,
    max_port,
    min_port,
    validate_env_key,
)
from ria.fs import (
    exec_bit_mask,
    max_metadata_file_bytes,
    open_dir_checked,
    read_regular_text,
    validate_task_id,
)
from ria.harbor import (
    blocked_allowlist_hosts,
    has_control_chars,
    is_blocked_host_env_key,
    sidecar_artifact_root,
    validate_agent_user,
    validate_allowed_host,
    validate_allowed_hosts,
    validate_sidecar_name,
    validate_stage_user,
    validate_stage_workdir,
)

strict_network_modes = frozenset({"no-network", "allowlist"})
canonical_compose_filename = "docker-compose.yaml"
strict_root_keys = frozenset(
    {
        "schema_version",
        "metadata",
        "artifacts",
        "environment",
        "agent",
        "verifier",
    }
)
strict_metadata_ria_keys = frozenset({"agents"})
strict_resource_keys = frozenset(
    {"cpus", "gpus", "gpu_types", "memory_mb", "storage_mb"}
)
strict_agent_keys = frozenset({"user", "timeout_sec", "network_mode", "allowed_hosts"})
strict_environment_keys = (
    frozenset({"network_mode", "allowed_hosts", "workdir", "env", "healthcheck"})
    | strict_resource_keys
)
strict_healthcheck_keys = frozenset({"command", "timeout_sec", "retries"})
strict_verifier_keys = frozenset(
    {
        "environment_mode",
        "user",
        "timeout_sec",
        "network_mode",
        "allowed_hosts",
        "env",
        "environment",
    }
)
strict_verifier_environment_keys = (
    frozenset({"network_mode", "allowed_hosts", "workdir"}) | strict_resource_keys
)
strict_artifact_keys = frozenset({"source", "service"})
setup_cmd_tokens_len = 8
max_mcp_servers = 32
mcp_server_name_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
mcp_header_key_re = re.compile(r"[!#%&'*+.^_`|~0-9A-Za-z-]+")
mcp_header_var_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
mcp_stdio_transports = frozenset({"stdio"})
mcp_http_transports = frozenset({"sse", "streamable-http", "http"})
mcp_allowed_transports = mcp_stdio_transports | mcp_http_transports
mcp_stdio_keys = frozenset({"name", "transport", "command", "args"})
mcp_http_keys = frozenset({"name", "transport", "url", "headers"})
mcp_local_hosts = frozenset({"127.0.0.1", "::1", "localhost"})
empty_str_set: frozenset[str] = frozenset()


def is_positive_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def check_strict_allowed_keys(
    table: Mapping[str, object],
    *,
    allowed: frozenset[str],
    label: str,
    violations: list[str],
    already_reported: frozenset[str] = empty_str_set,
) -> None:
    unknown = sorted(
        key for key in table if key not in allowed and key not in already_reported
    )
    if unknown:
        joined = ", ".join(repr(key) for key in unknown)
        violations.append(
            f"task.toml {label} uses unsupported key(s) in strict mode: {joined}"
        )


def check_strict_resource_fields(
    table: Mapping[str, object], *, label: str, violations: list[str]
) -> None:
    if "cpus" in table and not is_positive_finite_number(table["cpus"]):
        violations.append(f"task.toml [{label}].cpus must be a positive finite number")
    raw_gpus = table.get("gpus")
    gpus_val: int | None = None
    if "gpus" in table:
        if isinstance(raw_gpus, bool) or not isinstance(raw_gpus, int) or raw_gpus < 0:
            violations.append(
                f"task.toml [{label}].gpus must be a non-negative integer"
            )
        else:
            gpus_val = raw_gpus
    if "gpu_types" in table:
        raw_types = table["gpu_types"]
        if not isinstance(raw_types, list) or not all(
            isinstance(item, str) and bool(item.strip())
            for item in cast(list[object], raw_types)
        ):
            violations.append(
                f"task.toml [{label}].gpu_types must be a list of non-empty strings"
            )
        elif cast(list[object], raw_types) and (gpus_val is None or gpus_val <= 0):
            violations.append(f"task.toml [{label}].gpu_types requires gpus > 0")
    for field in ("memory_mb", "storage_mb"):
        if field in table:
            val = table[field]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                violations.append(
                    f"task.toml [{label}].{field} must be a positive integer"
                )


def check_strict_env_table(
    table: Mapping[str, object], *, label: str, violations: list[str]
) -> None:
    if "env" not in table:
        return
    raw_env = table["env"]
    if not isinstance(raw_env, Mapping):
        violations.append(f"task.toml [{label}].env must be a table of strings")
        return
    for key, val in cast(Mapping[object, object], raw_env).items():
        if not isinstance(key, str):
            violations.append(f"task.toml [{label}].env keys must be strings")
            continue
        try:
            _ = validate_env_key(key, label=f"task.toml [{label}].env")
        except ValueError as err:
            violations.append(str(err))
        if not isinstance(val, str):
            violations.append(
                f"task.toml [{label}].env[{key!r}] value must be a string"
            )


def paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def check_strict_network_fields(
    table: Mapping[str, object],
    *,
    label: str,
    violations: list[str],
) -> tuple[str | None, list[str]]:
    raw_mode = table.get("network_mode")
    mode: str | None = None
    if not isinstance(raw_mode, str) or raw_mode not in strict_network_modes:
        violations.append(
            f"task.toml {label}.network_mode must be 'no-network' or 'allowlist'"
        )
    else:
        mode = raw_mode

    raw_hosts = table.get("allowed_hosts")
    hosts: list[str] = []
    if raw_hosts is not None:
        if not isinstance(raw_hosts, list) or not all(
            isinstance(item, str) for item in cast(list[object], raw_hosts)
        ):
            violations.append(
                f"task.toml {label}.allowed_hosts must be a list of host strings"
            )
            return mode, hosts
        hosts = list(cast(list[str], raw_hosts))
        try:
            _ = validate_allowed_hosts(hosts)
        except ValueError as err:
            violations.append(f"task.toml {label}.allowed_hosts invalid: {err}")

    if mode == "allowlist" and not hosts:
        violations.append(
            f"task.toml {label}.allowed_hosts must be non-empty when network_mode is 'allowlist'"
        )
    if mode == "no-network" and hosts:
        violations.append(
            f"task.toml {label}.allowed_hosts must be empty when network_mode is 'no-network'"
        )
    return mode, hosts


def dir_contains_exact_name(dir_fd: int, name: str) -> bool:
    with os.scandir(dir_fd) as scanner:
        return any(entry.name == name for entry in scanner)


def check_regular_file_at(
    base_fd: int, rel_parts: Sequence[str], *, label: str, require_exec: bool = False
) -> str | None:
    opened_fds: list[int] = []
    cur_fd = base_fd
    try:
        for segment in rel_parts[:-1]:
            if not dir_contains_exact_name(cur_fd, segment):
                return f"missing or invalid directory for {label}"
            try:
                cur_fd = open_dir_checked(
                    segment, label=label, context="task bundle", dir_fd=cur_fd
                )
            except (FileNotFoundError, ValueError, OSError):
                return f"missing or invalid directory for {label}"
            opened_fds.append(cur_fd)
        if not dir_contains_exact_name(cur_fd, rel_parts[-1]):
            return f"missing required file: {label}"
        try:
            st = os.stat(rel_parts[-1], dir_fd=cur_fd, follow_symlinks=False)
        except FileNotFoundError:
            return f"missing required file: {label}"
        except OSError:
            return f"unreadable required file: {label}"
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return f"required file must be a regular non-symlink file: {label}"
        if require_exec and (st.st_mode & exec_bit_mask) == 0:
            return f"required file must be executable: {label}"
        return None
    finally:
        for fd in reversed(opened_fds):
            os.close(fd)


def check_non_canonical_dockerfile_case(
    stage_fd: int, *, stage_label: str, violations: list[str]
) -> None:
    with os.scandir(stage_fd) as scanner:
        names = sorted(entry.name for entry in scanner)
    for name in names:
        if name.lower() == "dockerfile" and name != "Dockerfile":
            violations.append(
                f"non-canonical Dockerfile case forbidden in strict mode: {stage_label}/{name}"
            )


def check_dir_at(base_fd: int, rel_parts: Sequence[str], *, label: str) -> str | None:
    opened_fds: list[int] = []
    cur_fd = base_fd
    try:
        for segment in rel_parts:
            try:
                cur_fd = open_dir_checked(
                    segment, label=label, context="task bundle", dir_fd=cur_fd
                )
            except (FileNotFoundError, ValueError, OSError):
                return f"missing or invalid required directory: {label}"
            opened_fds.append(cur_fd)
        return None
    finally:
        for fd in reversed(opened_fds):
            os.close(fd)


def verify_task_spec_in_stage(
    stage_fd: int, *, stage_label: str, task_spec: str
) -> str | None:
    raw_path, sep, cls_name = task_spec.rpartition(":")
    if not sep or not cls_name.isidentifier():
        return f"invalid task spec identifier in healthcheck: {task_spec!r}"
    if not raw_path.startswith("/ria/src/"):
        return f"task spec must reside under /ria/src/: {task_spec!r}"
    rel_str = raw_path.removeprefix("/ria/src/")
    if not rel_str.endswith(".py") or has_control_chars(rel_str) or "\\" in rel_str:
        return f"task spec path must be a clean .py path under /ria/src/: {task_spec!r}"
    rel_posix = PurePosixPath(rel_str)
    if rel_posix.is_absolute():
        return f"task spec path must be relative under /ria/src/: {task_spec!r}"
    rel_parts = [part for part in rel_posix.parts if part not in {"", "."}]
    if not rel_parts or ".." in rel_parts:
        return f"task spec path cannot escape /ria/src/: {task_spec!r}"
    return check_regular_file_at(
        stage_fd,
        ("ria", "src", *rel_parts),
        label=f"{stage_label}/ria/src/{'/'.join(rel_parts)}",
    )


def parse_canonical_healthcheck_command(
    command: str, *, task_id: str
) -> tuple[str, str] | None:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    if len(tokens) != setup_cmd_tokens_len:
        return None
    ria_bin = tokens[0]
    if ria_bin not in allowed_ria_bins:
        return None
    if (
        tokens[1:5] != ["setup", "--phase", "agent", "--task"]
        or tokens[6] != "--config"
    ):
        return None
    task_spec = tokens[5]
    expected = render_agent_setup_command(
        ria_bin=ria_bin, task_spec=task_spec, task_id=task_id
    )
    if command != expected:
        return None
    return ria_bin, task_spec


def read_declared_env_compose_services(target_fd: int) -> set[str]:
    try:
        env_fd = open_dir_checked(
            "environment", label="environment", context="task bundle", dir_fd=target_fd
        )
    except (FileNotFoundError, ValueError, OSError):
        return set()
    try:
        try:
            _ = os.stat(
                canonical_compose_filename, dir_fd=env_fd, follow_symlinks=False
            )
        except FileNotFoundError:
            return set()
        text = read_regular_text(
            canonical_compose_filename,
            max_bytes=max_metadata_file_bytes,
            label=f"environment/{canonical_compose_filename}",
            context="compose",
            dir_fd=env_fd,
        )
        parsed = parse_compose_manifest(
            text, filename=f"environment/{canonical_compose_filename}"
        )
        services = parsed.get("services")
        if isinstance(services, Mapping):
            valid: set[str] = set()
            for name in cast(Mapping[object, object], services):
                if isinstance(name, str):
                    try:
                        valid.add(validate_sidecar_name(name))
                    except ValueError:
                        continue
            return valid
        return set()
    except (ValueError, TypeError, OSError):
        return set()
    finally:
        os.close(env_fd)


def check_strict_artifacts(
    task_toml: Mapping[str, object],
    *,
    target_fd: int,
    agent_workdir: PurePosixPath | None,
    verifier_workdir: PurePosixPath | None,
    violations: list[str],
) -> None:
    raw_artifacts = task_toml.get("artifacts")
    if raw_artifacts is None:
        return
    if not isinstance(raw_artifacts, list):
        violations.append("task.toml artifacts must be a list")
        return
    env_services = read_declared_env_compose_services(target_fd)
    seen_targets: list[PurePosixPath] = []
    for entry in cast(list[object], raw_artifacts):
        service = "main"
        if isinstance(entry, str):
            raw_source = entry
        elif isinstance(entry, Mapping):
            entry_map = cast(Mapping[object, object], entry)
            unknown_keys = [
                str(k) for k in entry_map if str(k) not in strict_artifact_keys
            ]
            if unknown_keys:
                violations.append(
                    f"task.toml artifact mapping uses unsupported key(s): {', '.join(repr(k) for k in sorted(unknown_keys))}"
                )
                continue
            source_obj = entry_map.get("source")
            if not isinstance(source_obj, str):
                violations.append(
                    "task.toml artifact mapping entry must specify string 'source'"
                )
                continue
            raw_source = source_obj
            raw_service = entry_map.get("service")
            if raw_service is not None:
                if (
                    not isinstance(raw_service, str)
                    or not raw_service
                    or raw_service != raw_service.strip()
                ):
                    violations.append(
                        "task.toml artifact mapping 'service' must be an unpadded non-empty string"
                    )
                    continue
                service = raw_service
                if service != "main":
                    try:
                        service = validate_sidecar_name(service)
                    except ValueError as err:
                        violations.append(
                            f"task.toml artifact mapping 'service' invalid: {err}"
                        )
                        continue
        else:
            violations.append("task.toml artifact entry must be a string or mapping")
            continue

        try:
            clean_source = validate_stage_workdir(raw_source, allow_system=True)
        except ValueError as err:
            violations.append(f"task.toml artifact source invalid: {err}")
            continue
        parsed = PurePosixPath(clean_source)
        if service == "main":
            if agent_workdir is not None and (
                parsed != agent_workdir and not parsed.is_relative_to(agent_workdir)
            ):
                violations.append(
                    f"task.toml artifact {raw_source!r} must stay under agent workdir {agent_workdir.as_posix()!r}"
                )
        else:
            if service not in env_services:
                violations.append(
                    f"task.toml sidecar artifact targets undeclared environment compose service {service!r}"
                )
            service_root = sidecar_artifact_root / service
            if parsed == service_root or not parsed.is_relative_to(service_root):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} must stay strictly under {service_root.as_posix()!r}"
                )
            if agent_workdir is not None and paths_overlap(parsed, agent_workdir):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} overlaps agent workdir"
                )
            if verifier_workdir is not None and paths_overlap(parsed, verifier_workdir):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} overlaps verifier workdir"
                )
        if any(paths_overlap(parsed, prev) for prev in seen_targets):
            violations.append(
                f"task.toml artifact {raw_source!r} overlaps another declared artifact"
            )
        seen_targets.append(parsed)


def check_non_canonical_compose_files(
    stage_fd: int, *, stage_label: str, violations: list[str]
) -> None:
    for filename in compose_filenames:
        if filename == canonical_compose_filename:
            continue
        try:
            _ = os.stat(filename, dir_fd=stage_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        violations.append(
            f"non-canonical Compose manifest forbidden in strict mode: {stage_label}/{filename}"
        )


def check_strict_agent_table(
    task_toml: Mapping[str, object], violations: list[str]
) -> None:
    agent_table = task_toml.get("agent")
    if not isinstance(agent_table, Mapping):
        violations.append("task.toml missing required [agent] table")
        return
    agent_map = cast(Mapping[str, object], agent_table)
    check_strict_allowed_keys(
        agent_map,
        allowed=strict_agent_keys,
        label="[agent]",
        violations=violations,
    )
    agent_user = agent_map.get("user")
    if not isinstance(agent_user, (str, int)):
        violations.append("task.toml [agent].user is required")
    else:
        try:
            _ = validate_agent_user(agent_user)
        except (TypeError, ValueError) as err:
            violations.append(f"task.toml [agent].user invalid: {err}")
    if not is_positive_finite_number(agent_map.get("timeout_sec")):
        violations.append(
            "task.toml [agent].timeout_sec must be a positive finite number"
        )
    _ = check_strict_network_fields(agent_map, label="agent", violations=violations)


def check_strict_environment_table(
    task_toml: Mapping[str, object],
    *,
    task_id: str | None,
    violations: list[str],
) -> tuple[PurePosixPath | None, str | None, str | None]:
    env_table = task_toml.get("environment")
    if not isinstance(env_table, Mapping):
        violations.append("task.toml missing required [environment] table")
        return None, None, None
    env_map = cast(Mapping[str, object], env_table)
    reported_env_keys: set[str] = set()
    if env_map.get("docker_image") is not None:
        violations.append(
            "task.toml [environment].docker_image is forbidden in strict mode"
        )
        reported_env_keys.add("docker_image")
    raw_mcp = env_map.get("mcp_servers")
    if raw_mcp is not None and raw_mcp != []:
        violations.append(
            "task.toml [environment].mcp_servers is forbidden in strict mode"
        )
        reported_env_keys.add("mcp_servers")
    check_strict_allowed_keys(
        env_map,
        allowed=strict_environment_keys,
        label="[environment]",
        violations=violations,
        already_reported=frozenset(reported_env_keys),
    )
    agent_workdir: PurePosixPath | None = None
    raw_wd = env_map.get("workdir")
    if not isinstance(raw_wd, str) or not raw_wd.strip():
        violations.append("task.toml [environment].workdir is required")
    else:
        try:
            agent_workdir = PurePosixPath(
                validate_stage_workdir(raw_wd.strip(), allow_system=False)
            )
        except ValueError as err:
            violations.append(f"task.toml [environment].workdir invalid: {err}")
    _ = check_strict_network_fields(env_map, label="environment", violations=violations)
    check_strict_resource_fields(env_map, label="environment", violations=violations)
    check_strict_env_table(env_map, label="environment", violations=violations)

    hc_table = env_map.get("healthcheck")
    if not isinstance(hc_table, Mapping):
        violations.append("task.toml missing required [environment.healthcheck] table")
        return agent_workdir, None, None
    hc_map = cast(Mapping[str, object], hc_table)
    if frozenset(hc_map.keys()) != strict_healthcheck_keys:
        violations.append(
            "task.toml [environment.healthcheck] must contain exact keys {command, timeout_sec, retries}"
        )
    if not is_positive_finite_number(hc_map.get("timeout_sec")):
        violations.append(
            "task.toml [environment.healthcheck].timeout_sec must be a positive finite number"
        )
    retries = hc_map.get("retries")
    if isinstance(retries, bool) or retries != 1:
        violations.append("task.toml [environment.healthcheck].retries must equal 1")
    raw_cmd = hc_map.get("command")
    if not isinstance(raw_cmd, str) or task_id is None:
        violations.append(
            "task.toml [environment.healthcheck].command must match canonical ria setup command"
        )
        return agent_workdir, None, None
    parsed_hc = parse_canonical_healthcheck_command(raw_cmd, task_id=task_id)
    if parsed_hc is None:
        violations.append(
            "task.toml [environment.healthcheck].command does not match canonical ria setup command"
        )
        return agent_workdir, None, None
    return agent_workdir, parsed_hc[0], parsed_hc[1]


def check_strict_verifier_table(
    task_toml: Mapping[str, object], violations: list[str]
) -> PurePosixPath | None:
    verifier_table = task_toml.get("verifier")
    if not isinstance(verifier_table, Mapping):
        violations.append("task.toml missing required [verifier] table")
        return None
    verifier_map = cast(Mapping[str, object], verifier_table)
    reported_v_keys: set[str] = set()
    if verifier_map.get("collect") is not None:
        violations.append("task.toml [verifier].collect is forbidden in strict mode")
        reported_v_keys.add("collect")
    check_strict_allowed_keys(
        verifier_map,
        allowed=strict_verifier_keys,
        label="[verifier]",
        violations=violations,
        already_reported=frozenset(reported_v_keys),
    )
    if verifier_map.get("environment_mode") != "separate":
        violations.append("task.toml [verifier].environment_mode must be 'separate'")
    verifier_user = verifier_map.get("user")
    if not isinstance(verifier_user, (str, int)):
        violations.append("task.toml [verifier].user is required")
    else:
        try:
            _ = validate_stage_user(verifier_user, allow_root=True)
        except (TypeError, ValueError) as err:
            violations.append(f"task.toml [verifier].user invalid: {err}")
    if not is_positive_finite_number(verifier_map.get("timeout_sec")):
        violations.append(
            "task.toml [verifier].timeout_sec must be a positive finite number"
        )
    v_mode, v_hosts = check_strict_network_fields(
        verifier_map, label="verifier", violations=violations
    )
    check_strict_env_table(verifier_map, label="verifier", violations=violations)

    v_env_table = verifier_map.get("environment")
    if not isinstance(v_env_table, Mapping):
        violations.append("task.toml missing required [verifier.environment] table")
        return None
    v_env_map = cast(Mapping[str, object], v_env_table)
    reported_ve_keys: set[str] = set()
    if v_env_map.get("docker_image") is not None:
        violations.append(
            "task.toml [verifier.environment].docker_image is forbidden in strict mode"
        )
        reported_ve_keys.add("docker_image")
    if v_env_map.get("env") is not None:
        violations.append(
            "task.toml [verifier.environment].env is forbidden in strict mode"
        )
        reported_ve_keys.add("env")
    if v_env_map.get("healthcheck") is not None:
        violations.append(
            "task.toml [verifier.environment].healthcheck is forbidden in strict mode"
        )
        reported_ve_keys.add("healthcheck")
    raw_vmcp = v_env_map.get("mcp_servers")
    if raw_vmcp is not None and raw_vmcp != []:
        violations.append(
            "task.toml [verifier.environment].mcp_servers is forbidden in strict mode"
        )
        reported_ve_keys.add("mcp_servers")
    check_strict_allowed_keys(
        v_env_map,
        allowed=strict_verifier_environment_keys,
        label="[verifier.environment]",
        violations=violations,
        already_reported=frozenset(reported_ve_keys),
    )
    verifier_workdir: PurePosixPath | None = None
    raw_vwd = v_env_map.get("workdir")
    if not isinstance(raw_vwd, str) or not raw_vwd.strip():
        violations.append("task.toml [verifier.environment].workdir is required")
    else:
        try:
            verifier_workdir = PurePosixPath(
                validate_stage_workdir(raw_vwd.strip(), allow_system=True)
            )
        except ValueError as err:
            violations.append(
                f"task.toml [verifier.environment].workdir invalid: {err}"
            )
    ve_mode, ve_hosts = check_strict_network_fields(
        v_env_map, label="verifier.environment", violations=violations
    )
    if v_mode is not None and ve_mode is not None and ve_mode != v_mode:
        violations.append(
            "task.toml [verifier.environment].network_mode must match [verifier].network_mode"
        )
    if ve_hosts != v_hosts:
        violations.append(
            "task.toml [verifier.environment].allowed_hosts must match [verifier].allowed_hosts"
        )
    check_strict_resource_fields(
        v_env_map, label="verifier.environment", violations=violations
    )
    return verifier_workdir


def check_strict_bundle_structure(
    target_fd: int,
    *,
    task_id: str | None,
    hc_ria_bin: str | None,
    hc_task_spec: str | None,
    agent_workdir: PurePosixPath | None,
    verifier_workdir: PurePosixPath | None,
    violations: list[str],
) -> None:
    try:
        _ = os.stat("steps", dir_fd=target_fd, follow_symlinks=False)
        violations.append("steps/ directory is forbidden in strict mode")
    except FileNotFoundError:
        pass

    instr_err = check_regular_file_at(
        target_fd, ("instruction.md",), label="instruction.md"
    )
    if instr_err is not None:
        violations.append(instr_err)

    try:
        env_fd = open_dir_checked(
            "environment", label="environment", context="task bundle", dir_fd=target_fd
        )
    except (FileNotFoundError, ValueError, OSError):
        violations.append("missing or invalid required directory: environment/")
        env_fd = -1
    has_env_compose = False
    if env_fd >= 0:
        try:
            check_non_canonical_compose_files(
                env_fd, stage_label="environment", violations=violations
            )
            check_non_canonical_dockerfile_case(
                env_fd, stage_label="environment", violations=violations
            )
            try:
                _ = os.stat(
                    canonical_compose_filename, dir_fd=env_fd, follow_symlinks=False
                )
                has_env_compose = True
            except FileNotFoundError:
                pass
            env_checks: list[str | None] = [
                check_regular_file_at(
                    env_fd, ("Dockerfile",), label="environment/Dockerfile"
                ),
                check_regular_file_at(
                    env_fd,
                    ("ria", "runtime", "install.py"),
                    label="environment/ria/runtime/install.py",
                ),
                check_dir_at(env_fd, ("ria", "src"), label="environment/ria/src"),
            ]
            if task_id is not None:
                env_checks.append(
                    check_regular_file_at(
                        env_fd,
                        ("ria", f"{task_id}.json"),
                        label=f"environment/ria/{task_id}.json",
                    )
                )
            if hc_task_spec is not None:
                env_checks.append(
                    verify_task_spec_in_stage(
                        env_fd, stage_label="environment", task_spec=hc_task_spec
                    )
                )
            violations.extend(err for err in env_checks if err is not None)
        finally:
            os.close(env_fd)

    try:
        tests_fd = open_dir_checked(
            "tests", label="tests", context="task bundle", dir_fd=target_fd
        )
    except (FileNotFoundError, ValueError, OSError):
        violations.append("missing or invalid required directory: tests/")
        return
    try:
        check_non_canonical_compose_files(
            tests_fd, stage_label="tests", violations=violations
        )
        check_non_canonical_dockerfile_case(
            tests_fd, stage_label="tests", violations=violations
        )
        test_sh_err = check_regular_file_at(
            tests_fd, ("test.sh",), label="tests/test.sh", require_exec=True
        )
        has_verifier_df = False
        if dir_contains_exact_name(tests_fd, "Dockerfile"):
            try:
                vdf_st = os.stat("Dockerfile", dir_fd=tests_fd, follow_symlinks=False)
                has_verifier_df = stat.S_ISREG(vdf_st.st_mode)
            except FileNotFoundError:
                pass
        has_verifier_compose = False
        try:
            _ = os.stat(
                canonical_compose_filename, dir_fd=tests_fd, follow_symlinks=False
            )
            has_verifier_compose = True
        except FileNotFoundError:
            pass

        if test_sh_err is not None:
            violations.append(test_sh_err)
        elif (
            task_id is not None
            and hc_ria_bin is not None
            and hc_task_spec is not None
            and agent_workdir is not None
            and verifier_workdir is not None
        ):
            try:
                test_sh_text = read_regular_text(
                    "test.sh",
                    max_bytes=max_metadata_file_bytes,
                    label="tests/test.sh",
                    context="tests/test.sh",
                    dir_fd=tests_fd,
                )
            except (ValueError, OSError) as err:
                violations.append(f"unreadable tests/test.sh: {err}")
            else:
                candidates = (
                    tuple(sorted(allowed_ria_bins))
                    if has_verifier_df
                    else (hc_ria_bin,)
                )
                matches = any(
                    test_sh_text
                    == render_verifier_test_sh(
                        ria_bin=cand,
                        task_spec=hc_task_spec,
                        task_id=task_id,
                        agent_workdir=agent_workdir.as_posix(),
                        verifier_workdir=verifier_workdir.as_posix(),
                    )
                    for cand in candidates
                )
                if not matches:
                    violations.append(
                        "tests/test.sh does not match canonical ria verifier script"
                    )

        if has_env_compose or has_verifier_df or has_verifier_compose:
            v_checks: list[str | None] = [
                check_regular_file_at(
                    tests_fd, ("Dockerfile",), label="tests/Dockerfile"
                ),
                check_regular_file_at(
                    tests_fd,
                    ("ria", "runtime", "install.py"),
                    label="tests/ria/runtime/install.py",
                ),
                check_dir_at(tests_fd, ("ria", "src"), label="tests/ria/src"),
            ]
            if task_id is not None:
                v_checks.append(
                    check_regular_file_at(
                        tests_fd,
                        ("ria", f"{task_id}.json"),
                        label=f"tests/ria/{task_id}.json",
                    )
                )
            if hc_task_spec is not None:
                v_checks.append(
                    verify_task_spec_in_stage(
                        tests_fd, stage_label="tests", task_spec=hc_task_spec
                    )
                )
            violations.extend(err for err in v_checks if err is not None)
    finally:
        os.close(tests_fd)


def check_strict_metadata_table(
    task_toml: Mapping[str, object], violations: list[str]
) -> str | None:
    metadata = task_toml.get("metadata")
    if not isinstance(metadata, Mapping):
        violations.append("task.toml missing required [metadata] table")
        return None
    meta_map = cast(Mapping[str, object], metadata)
    if "harbor" in meta_map:
        violations.append("task.toml [metadata].harbor is forbidden in strict mode")
    if "ria" in meta_map:
        raw_ria = meta_map["ria"]
        if not isinstance(raw_ria, Mapping):
            violations.append("task.toml [metadata.ria] must be a table")
        else:
            ria_map = cast(Mapping[str, object], raw_ria)
            check_strict_allowed_keys(
                ria_map,
                allowed=strict_metadata_ria_keys,
                label="[metadata.ria]",
                violations=violations,
            )
            if "agents" in ria_map:
                raw_agents = ria_map["agents"]
                if not isinstance(raw_agents, list) or not all(
                    isinstance(entry, str) for entry in cast(list[object], raw_agents)
                ):
                    violations.append(
                        "task.toml [metadata.ria].agents must be a list of strings"
                    )
                else:
                    try:
                        _ = parse_baked_agent_specs(cast(list[str], raw_agents))
                    except ValueError as err:
                        violations.append(
                            f"task.toml [metadata.ria].agents invalid: {err}"
                        )
    raw_id = meta_map.get("task_id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        violations.append("task.toml missing required metadata.task_id")
        return None
    try:
        return validate_task_id(raw_id)
    except ValueError as err:
        violations.append(f"task.toml metadata.task_id invalid: {err}")
        return None


def collect_strict_task_violations(
    target: Path, task_toml: Mapping[str, object]
) -> list[str]:
    """Return every violated strict `ria` task invariant (empty list means compliant)."""
    violations: list[str] = []
    reported_root_keys: set[str] = set()
    if "steps" in task_toml:
        violations.append("task.toml [[steps]] is forbidden in strict mode")
        reported_root_keys.add("steps")
    check_strict_allowed_keys(
        task_toml,
        allowed=strict_root_keys,
        label="root",
        violations=violations,
        already_reported=frozenset(reported_root_keys),
    )
    if task_toml.get("schema_version") != harbor_schema_version:
        violations.append(f"task.toml schema_version must be {harbor_schema_version!r}")

    task_id = check_strict_metadata_table(task_toml, violations)

    check_strict_agent_table(task_toml, violations)
    agent_workdir, hc_ria_bin, hc_task_spec = check_strict_environment_table(
        task_toml, task_id=task_id, violations=violations
    )
    verifier_workdir = check_strict_verifier_table(task_toml, violations)

    target_fd = open_dir_checked(target, label=str(target), context="task bundle")
    try:
        check_strict_artifacts(
            task_toml,
            target_fd=target_fd,
            agent_workdir=agent_workdir,
            verifier_workdir=verifier_workdir,
            violations=violations,
        )
        check_strict_bundle_structure(
            target_fd,
            task_id=task_id,
            hc_ria_bin=hc_ria_bin,
            hc_task_spec=hc_task_spec,
            agent_workdir=agent_workdir,
            verifier_workdir=verifier_workdir,
            violations=violations,
        )
    finally:
        os.close(target_fd)
    return violations


def validate_allowed_hosts_field(table: Mapping[str, object], *, label: str) -> None:
    allowed_hosts = table.get("allowed_hosts")
    if allowed_hosts is None:
        return
    if not isinstance(allowed_hosts, list) or not all(
        isinstance(item, str) for item in cast(list[object], allowed_hosts)
    ):
        raise ValueError(
            f"task.toml {label}.allowed_hosts must be a list of host strings"
        )
    _ = validate_allowed_hosts(cast(list[str], allowed_hosts))


def validate_docker_image_pin(
    table: Mapping[str, object],
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool,
) -> None:
    docker_img = table.get("docker_image")
    if (
        isinstance(docker_img, str)
        and docker_img.strip()
        and not dangerously_allow_unpinned_containers
        and not is_digest_pinned_ref(docker_img.strip())
    ):
        raise ValueError(
            f"task.toml {label}.docker_image {docker_img!r} is unpinned; pin an @sha256:<digest> or pass --dangerously-allow-unpinned-containers"
        )


def reject_non_separate_verifier_env(
    verifier_map: Mapping[str, object], *, label: str
) -> None:
    if verifier_map.get("environment_mode") == "separate":
        return
    raw_env = verifier_map.get("env")
    if isinstance(raw_env, Mapping) and bool(cast(Mapping[object, object], raw_env)):
        raise ValueError(
            f"task.toml {label}.env cannot inject verifier secrets when effective {label}.environment_mode is not 'separate'"
        )
    v_env_table = verifier_map.get("environment")
    if isinstance(v_env_table, Mapping):
        nested_env = cast(Mapping[str, object], v_env_table).get("env")
        if isinstance(nested_env, Mapping) and bool(
            cast(Mapping[object, object], nested_env)
        ):
            raise ValueError(
                f"task.toml {label}.environment.env cannot inject verifier secrets when effective {label}.environment_mode is not 'separate'"
            )


def validate_stage_env_keys(table: Mapping[str, object], *, label: str) -> None:
    raw_env = table.get("env")
    if not isinstance(raw_env, Mapping):
        return
    for key in cast(Mapping[object, object], raw_env):
        if not isinstance(key, str) or is_blocked_host_env_key(key):
            raise ValueError(
                f"task.toml {label}.env cannot set blocked host env key: {key!r}"
            )


def validate_modal_agent_user(agent_map: Mapping[str, object], *, label: str) -> None:
    raw_user = agent_map.get("user")
    match raw_user:
        case None:
            return
        case bool() | int():
            raise ValueError(
                f"task.toml {label}.user cannot use numeric uid on -e modal: {raw_user!r}"
            )
        case str():
            if ":" in raw_user or raw_user.strip().isdigit():
                raise ValueError(
                    f"task.toml {label}.user cannot use numeric uid or user:group on -e modal: {raw_user!r}"
                )
        case _:
            return


def reject_mcp_servers_key(node: object, *, label: str) -> None:
    match node:
        case Mapping():
            mapping = cast(Mapping[object, object], node)
            for key, val in mapping.items():
                if key == "mcp_servers":
                    raise ValueError(f"task.toml {label}.mcp_servers is forbidden")
                reject_mcp_servers_key(val, label=f"{label}.{key}")
        case list() | tuple():
            for idx, item in enumerate(cast(Sequence[object], node)):
                reject_mcp_servers_key(item, label=f"{label}[{idx}]")
        case _:
            pass


def validate_mcp_header_value(
    value: str,
    *,
    allowed_vars: frozenset[str],
    label: str,
) -> None:
    if has_control_chars(value):
        raise ValueError(f"{label} header value cannot contain control characters")
    idx = 0
    length = len(value)
    while idx < length:
        if value[idx] != "$":
            idx += 1
            continue
        matched = mcp_header_var_re.match(value, idx)
        if matched is None:
            raise ValueError(
                f"{label} header value uses unsupported interpolation syntax; only plain ${{NAME}} is allowed"
            )
        var_name = matched.group(1)
        if is_blocked_host_env_key(var_name) or var_name not in allowed_vars:
            raise ValueError(
                f"{label} header value interpolates unapproved env var {var_name!r}; declare it under [env] in ria.toml"
            )
        idx = matched.end()


def validate_mcp_http_url(
    raw_url: str,
    *,
    env_services: frozenset[str],
    label: str,
) -> None:
    if (
        not raw_url
        or raw_url != raw_url.strip()
        or has_control_chars(raw_url)
        or any(ch.isspace() for ch in raw_url)
        or "$" in raw_url
        or "\\" in raw_url
    ):
        raise ValueError(
            f"{label}.url must be a clean http(s) URL without whitespace or '$'"
        )
    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"{label}.url must use http or https with an explicit host: {raw_url!r}"
        )
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
    ):
        raise ValueError(f"{label}.url cannot include credentials: {raw_url!r}")
    if parsed.netloc.endswith(":"):
        raise ValueError(f"{label}.url cannot have an empty port: {raw_url!r}")
    try:
        port = parsed.port
    except ValueError as err:
        raise ValueError(f"{label}.url has invalid port: {err}") from err
    if port is not None and (
        port < min_port or port > max_port or port == harbor_gost_port
    ):
        raise ValueError(f"{label}.url uses forbidden port {port}")
    host = parsed.hostname
    if not host or "*" in host:
        raise ValueError(f"{label}.url has invalid host: {raw_url!r}")
    if ("[" in parsed.netloc or "]" in parsed.netloc) and ":" not in host:
        raise ValueError(f"{label}.url has malformed bracketed host: {raw_url!r}")
    host_lower = host.lower()
    if host_lower in mcp_local_hosts:
        return
    if host_lower in env_services and host_lower not in blocked_allowlist_hosts:
        return
    _ = validate_allowed_host(host)


def validate_vanilla_mcp_servers(
    raw_mcp: object,
    *,
    env_services: frozenset[str],
    allowed_vars: frozenset[str],
) -> None:
    match raw_mcp:
        case None:
            return
        case list():
            entries = cast(list[object], raw_mcp)
        case _:
            raise ValueError(
                "task.toml environment.mcp_servers must be a list of tables"
            )
    if len(entries) > max_mcp_servers:
        raise ValueError(
            f"task.toml environment.mcp_servers exceeds cap of {max_mcp_servers} entries"
        )
    seen_names: set[str] = set()
    for idx, entry in enumerate(entries):
        entry_label = f"task.toml environment.mcp_servers[{idx}]"
        match entry:
            case Mapping():
                entry_map = cast(Mapping[object, object], entry)
            case _:
                raise ValueError(f"{entry_label} must be a table")
        raw_name = entry_map.get("name")
        if (
            not isinstance(raw_name, str)
            or not raw_name
            or raw_name != raw_name.strip()
            or has_control_chars(raw_name)
            or "$" in raw_name
            or mcp_server_name_re.fullmatch(raw_name) is None
        ):
            raise ValueError(
                f"{entry_label}.name must match [A-Za-z0-9][A-Za-z0-9_-]{{0,63}}, got {raw_name!r}"
            )
        if raw_name in seen_names:
            raise ValueError(f"{entry_label} has duplicate name: {raw_name!r}")
        seen_names.add(raw_name)

        if "transport" in entry_map:
            raw_transport = entry_map["transport"]
            if (
                not isinstance(raw_transport, str)
                or raw_transport not in mcp_allowed_transports
            ):
                raise ValueError(
                    f"{entry_label}.transport must be one of {sorted(mcp_allowed_transports)}, got {raw_transport!r}"
                )
            transport = raw_transport
        else:
            transport = "sse"

        if transport in mcp_stdio_transports:
            unknown = sorted(
                str(k)
                for k in entry_map
                if not isinstance(k, str) or k not in mcp_stdio_keys
            )
            if unknown:
                joined = ", ".join(repr(k) for k in unknown)
                raise ValueError(
                    f"{entry_label} (stdio) uses unsupported key(s): {joined}"
                )
            raw_cmd = entry_map.get("command")
            if (
                not isinstance(raw_cmd, str)
                or not raw_cmd.strip()
                or has_control_chars(raw_cmd)
                or "$" in raw_cmd
            ):
                raise ValueError(
                    f"{entry_label}.command must be a non-empty string without control chars or '$'"
                )
            if "args" in entry_map:
                raw_args = entry_map["args"]
                match raw_args:
                    case list():
                        arg_list = cast(list[object], raw_args)
                    case _:
                        raise ValueError(
                            f"{entry_label}.args must be a list of strings"
                        )
                for arg in arg_list:
                    if not isinstance(arg, str) or has_control_chars(arg) or "$" in arg:
                        raise ValueError(
                            f"{entry_label}.args items must be strings without control chars or '$'"
                        )
            continue

        unknown = sorted(
            str(k)
            for k in entry_map
            if not isinstance(k, str) or k not in mcp_http_keys
        )
        if unknown:
            joined = ", ".join(repr(k) for k in unknown)
            raise ValueError(
                f"{entry_label} ({transport}) uses unsupported key(s): {joined}"
            )
        match entry_map.get("url"):
            case str() as raw_url:
                validate_mcp_http_url(
                    raw_url,
                    env_services=env_services,
                    label=entry_label,
                )
            case _:
                raise ValueError(f"{entry_label}.url must be a string")
        if "headers" in entry_map:
            raw_headers = entry_map["headers"]
            match raw_headers:
                case Mapping():
                    headers_map = cast(Mapping[object, object], raw_headers)
                case _:
                    raise ValueError(
                        f"{entry_label}.headers must be a table of strings"
                    )
            for hkey, hval in headers_map.items():
                if (
                    not isinstance(hkey, str)
                    or not hkey
                    or "$" in hkey
                    or mcp_header_key_re.fullmatch(hkey) is None
                ):
                    raise ValueError(
                        f"{entry_label}.headers has invalid header name: {hkey!r}"
                    )
                match hval:
                    case str():
                        validate_mcp_header_value(
                            hval,
                            allowed_vars=allowed_vars,
                            label=f"{entry_label}.headers[{hkey!r}]",
                        )
                    case _:
                        raise ValueError(
                            f"{entry_label}.headers[{hkey!r}] must be a string"
                        )


def validate_stage_hard_invariants(
    container_map: Mapping[str, object],
    *,
    prefix: str,
    dangerously_allow_unpinned_containers: bool,
    env_backend: str = "docker",
    env_services: frozenset[str] = empty_str_set,
    allowed_vars: frozenset[str] = empty_str_set,
) -> None:
    if not prefix and "mcp_servers" in container_map:
        raise ValueError("task.toml root cannot define mcp_servers")
    agent_table = container_map.get("agent")
    if isinstance(agent_table, Mapping):
        agent_map = cast(Mapping[str, object], agent_table)
        if "mcp_servers" in agent_map:
            raise ValueError(f"task.toml {prefix}agent.mcp_servers is forbidden")
        validate_allowed_hosts_field(agent_map, label=f"{prefix}agent")
        if env_backend == "modal":
            validate_modal_agent_user(agent_map, label=f"{prefix}agent")
    solution_table = container_map.get("solution")
    if isinstance(solution_table, Mapping) and "mcp_servers" in cast(
        Mapping[object, object], solution_table
    ):
        raise ValueError(f"task.toml {prefix}solution.mcp_servers is forbidden")
    env_table = container_map.get("environment")
    if isinstance(env_table, Mapping):
        env_map = cast(Mapping[str, object], env_table)
        validate_allowed_hosts_field(env_map, label=f"{prefix}environment")
        validate_stage_env_keys(env_map, label=f"{prefix}environment")
        validate_docker_image_pin(
            env_map,
            label=f"{prefix}environment",
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        if not prefix:
            validate_vanilla_mcp_servers(
                env_map.get("mcp_servers"),
                env_services=env_services,
                allowed_vars=allowed_vars,
            )
    verifier_table = container_map.get("verifier")
    if isinstance(verifier_table, Mapping):
        v_map = cast(Mapping[str, object], verifier_table)
        if "mcp_servers" in v_map:
            raise ValueError(f"task.toml {prefix}verifier.mcp_servers is forbidden")
        reject_non_separate_verifier_env(v_map, label=f"{prefix}verifier")
        validate_allowed_hosts_field(v_map, label=f"{prefix}verifier")
        validate_stage_env_keys(v_map, label=f"{prefix}verifier")
        v_env_table = v_map.get("environment")
        if isinstance(v_env_table, Mapping):
            ve_map = cast(Mapping[str, object], v_env_table)
            raw_vmcp = ve_map.get("mcp_servers")
            if raw_vmcp is not None and raw_vmcp != []:
                raise ValueError(
                    f"task.toml {prefix}verifier.environment.mcp_servers is forbidden"
                )
            validate_allowed_hosts_field(ve_map, label=f"{prefix}verifier.environment")
            validate_stage_env_keys(ve_map, label=f"{prefix}verifier.environment")
            validate_docker_image_pin(
                ve_map,
                label=f"{prefix}verifier.environment",
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )


def validate_task_hard_invariants(
    task_toml: Mapping[str, object],
    *,
    stage_dirs: Sequence[tuple[str, Path]],
    dangerously_allow_unpinned_containers: bool,
    env_backend: str = "docker",
    task_dir: Path | None = None,
    allowed_vars: frozenset[str] = empty_str_set,
) -> None:
    """Validate security invariants that remain hard-forbidden even in vanilla mode."""
    env_services: frozenset[str] = frozenset()
    env_table = task_toml.get("environment")
    if (
        task_dir is not None
        and isinstance(env_table, Mapping)
        and cast(Mapping[str, object], env_table).get("mcp_servers") is not None
    ):
        target_fd = open_dir_checked(
            task_dir, label=str(task_dir), context="task bundle"
        )
        try:
            env_services = frozenset(read_declared_env_compose_services(target_fd))
        finally:
            os.close(target_fd)
    validate_stage_hard_invariants(
        task_toml,
        prefix="",
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        env_backend=env_backend,
        env_services=env_services,
        allowed_vars=allowed_vars,
    )
    raw_steps = task_toml.get("steps")
    if raw_steps is not None:
        reject_mcp_servers_key(raw_steps, label="steps")
    if isinstance(raw_steps, list):
        for idx, step_obj in enumerate(cast(list[object], raw_steps)):
            if isinstance(step_obj, Mapping):
                validate_stage_hard_invariants(
                    cast(Mapping[str, object], step_obj),
                    prefix=f"steps[{idx}].",
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    env_backend=env_backend,
                )
    if not dangerously_allow_unpinned_containers:
        for subdir_label, sub_dir in stage_dirs:
            stage_fd = open_dir_checked(
                sub_dir, label=subdir_label, context=f"task {subdir_label}"
            )
            try:
                with os.scandir(stage_fd) as scanner:
                    names = sorted(entry.name for entry in scanner)
                for name in names:
                    if name.lower() != "dockerfile":
                        continue
                    rel_label = f"{subdir_label}/{name}"
                    df_text = read_regular_text(
                        name,
                        max_bytes=max_metadata_file_bytes,
                        label=rel_label,
                        context="Dockerfile",
                        dir_fd=stage_fd,
                    )
                    unpinned = dockerfile_unpinned_refs_text(df_text)
                    if unpinned:
                        refs = ", ".join(repr(ref) for ref in unpinned)
                        raise ValueError(
                            f"{rel_label} has unpinned image ref(s): {refs}; pin an @sha256:<digest> or pass --dangerously-allow-unpinned-containers"
                        )
            finally:
                os.close(stage_fd)


def emit_vanilla_warning_banner(task_dir: Path, violations: Sequence[str]) -> None:
    if not violations:
        return
    lines = [
        f"WARNING: --dangerously-allow-vanilla-tasks enabled for {task_dir}; strict ria invariants bypassed:",
        *(f"  - {item}" for item in violations),
    ]
    print("\n".join(lines), file=sys.stderr)
