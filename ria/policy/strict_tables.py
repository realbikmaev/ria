import math
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import cast

from ria.core.json_toml import validate_task_id
from ria.parse.agent_lock import parse_baked_agent_specs
from ria.parse.dockerfile_ref import validate_env_key
from ria.parse.network import validate_allowed_hosts
from ria.parse.stage_rules import (
    validate_agent_user,
    validate_stage_workdir,
)
from ria.policy.bundle import harbor_schema_version
from ria.policy.invariants import (
    is_nonempty_stripped_str,
    is_string_list,
    parse_canonical_healthcheck_command,
)

strict_network_modes = frozenset({"no-network", "allowlist"})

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

strict_agent_keys = frozenset({"user", "timeout_sec", "network_mode", "allowed_hosts"})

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

strict_resource_keys = frozenset(
    {"cpus", "gpus", "gpu_types", "memory_mb", "storage_mb"}
)

strict_environment_keys = (
    frozenset({"network_mode", "allowed_hosts", "workdir", "env", "healthcheck"})
    | strict_resource_keys
)

strict_verifier_environment_keys = (
    frozenset({"network_mode", "allowed_hosts", "workdir"}) | strict_resource_keys
)


def is_invalid_pos_int(value: object) -> bool:
    return isinstance(value, bool) or not isinstance(value, int) or value <= 0


def has_gpu_types_without_gpus(raw_types: object, gpus_val: int | None) -> bool:
    return bool(cast(list[object], raw_types)) and (gpus_val is None or gpus_val <= 0)


def is_valid_gpu_types_list(raw_types: object) -> bool:
    return isinstance(raw_types, list) and all(
        isinstance(item, str) and bool(item.strip())
        for item in cast(list[object], raw_types)
    )


def is_invalid_nonneg_int(value: object) -> bool:
    return isinstance(value, bool) or not isinstance(value, int) or value < 0


def is_positive_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def has_invalid_cpus_field(table: Mapping[str, object]) -> bool:
    return "cpus" in table and not is_positive_finite_number(table["cpus"])


def check_strict_resource_fields(
    table: Mapping[str, object],
    *,
    label: str,
    violations: list[str],
) -> None:
    if has_invalid_cpus_field(table):
        violations.append(f"task.toml [{label}].cpus must be a positive finite number")
    raw_gpus = table.get("gpus")
    gpus_val: int | None = None
    if "gpus" in table:
        if is_invalid_nonneg_int(raw_gpus):
            violations.append(
                f"task.toml [{label}].gpus must be a non-negative integer"
            )
        else:
            gpus_val = cast(int, raw_gpus)
    if "gpu_types" in table:
        raw_types = table["gpu_types"]
        if not is_valid_gpu_types_list(raw_types):
            violations.append(
                f"task.toml [{label}].gpu_types must be a list of non-empty strings"
            )
        elif has_gpu_types_without_gpus(raw_types, gpus_val):
            violations.append(f"task.toml [{label}].gpu_types requires gpus > 0")
    for field in ("memory_mb", "storage_mb"):
        if field in table:
            val = table[field]
            if is_invalid_pos_int(val):
                violations.append(
                    f"task.toml [{label}].{field} must be a positive integer"
                )


def has_mismatched_verifier_modes(
    v_mode: str | None,
    ve_mode: str | None,
) -> bool:
    return v_mode is not None and ve_mode is not None and ve_mode != v_mode


def check_strict_env_table(
    table: Mapping[str, object],
    *,
    label: str,
    violations: list[str],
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


def is_nonempty_no_network(mode: str | None, hosts: list[str]) -> bool:
    return mode == "no-network" and bool(hosts)


def is_empty_allowlist(mode: str | None, hosts: list[str]) -> bool:
    return mode == "allowlist" and not hosts


def is_invalid_network_mode(raw_mode: object) -> bool:
    return not isinstance(raw_mode, str) or raw_mode not in strict_network_modes


def check_strict_network_fields(
    table: Mapping[str, object],
    *,
    label: str,
    violations: list[str],
) -> tuple[str | None, list[str]]:
    raw_mode = table.get("network_mode")
    mode: str | None = None
    if is_invalid_network_mode(raw_mode):
        violations.append(
            f"task.toml {label}.network_mode must be 'no-network' or 'allowlist'"
        )
    else:
        mode = cast(str, raw_mode)

    raw_hosts = table.get("allowed_hosts")
    hosts: list[str] = []
    if raw_hosts is not None:
        if not is_string_list(raw_hosts):
            violations.append(
                f"task.toml {label}.allowed_hosts must be a list of host strings"
            )
            return mode, hosts
        hosts = list(cast(list[str], raw_hosts))
        try:
            _ = validate_allowed_hosts(hosts)
        except ValueError as err:
            violations.append(f"task.toml {label}.allowed_hosts invalid: {err}")

    if is_empty_allowlist(mode, hosts):
        violations.append(
            f"task.toml {label}.allowed_hosts must be non-empty when network_mode is 'allowlist'"
        )
    if is_nonempty_no_network(mode, hosts):
        violations.append(
            f"task.toml {label}.allowed_hosts must be empty when network_mode is 'no-network'"
        )
    return mode, hosts


def is_separate_verifier_mode(verifier_map: Mapping[str, object]) -> bool:
    return verifier_map.get("environment_mode") == "separate"


def is_missing_healthcheck_cmd(raw_cmd: object, task_id: str | None) -> bool:
    return not isinstance(raw_cmd, str) or task_id is None


def is_invalid_healthcheck_retries(retries: object) -> bool:
    return isinstance(retries, bool) or retries != 1


def has_exact_healthcheck_keys(hc_map: Mapping[str, object]) -> bool:
    return frozenset(hc_map.keys()) == strict_healthcheck_keys


def has_strict_schema_version(task_toml: Mapping[str, object]) -> bool:
    return task_toml.get("schema_version") == harbor_schema_version


def check_strict_verifier_table(
    task_toml: Mapping[str, object], violations: list[str]
) -> PurePosixPath | None:
    verifier_table = task_toml.get("verifier")
    if not isinstance(verifier_table, Mapping):
        violations.append("task.toml missing required [verifier] table")
        return None
    verifier_map = cast(Mapping[str, object], verifier_table)
    check_strict_allowed_keys(
        verifier_map,
        allowed=strict_verifier_keys,
        label="[verifier]",
        violations=violations,
    )
    if not is_separate_verifier_mode(verifier_map):
        violations.append("task.toml [verifier].environment_mode must be 'separate'")
    verifier_user = verifier_map.get("user")
    if verifier_user != "root":
        violations.append("task.toml [verifier].user must be 'root' in strict mode")
    if not is_positive_finite_number(verifier_map.get("timeout_sec")):
        violations.append(
            "task.toml [verifier].timeout_sec must be a positive finite number"
        )
    v_mode, v_hosts = check_strict_network_fields(
        verifier_map,
        label="verifier",
        violations=violations,
    )
    check_strict_env_table(
        verifier_map,
        label="verifier",
        violations=violations,
    )

    v_env_table = verifier_map.get("environment")
    if not isinstance(v_env_table, Mapping):
        violations.append("task.toml missing required [verifier.environment] table")
        return None
    v_env_map = cast(Mapping[str, object], v_env_table)
    check_strict_allowed_keys(
        v_env_map,
        allowed=strict_verifier_environment_keys,
        label="[verifier.environment]",
        violations=violations,
    )
    verifier_workdir: PurePosixPath | None = None
    raw_vwd = v_env_map.get("workdir")
    if not is_nonempty_stripped_str(raw_vwd):
        violations.append("task.toml [verifier.environment].workdir is required")
    else:
        try:
            verifier_workdir = PurePosixPath(
                validate_stage_workdir(cast(str, raw_vwd).strip(), allow_system=True)
            )
        except ValueError as err:
            violations.append(
                f"task.toml [verifier.environment].workdir invalid: {err}"
            )
    ve_mode, ve_hosts = check_strict_network_fields(
        v_env_map,
        label="verifier.environment",
        violations=violations,
    )
    if has_mismatched_verifier_modes(v_mode, ve_mode):
        violations.append(
            "task.toml [verifier.environment].network_mode must match [verifier].network_mode"
        )
    if ve_hosts != v_hosts:
        violations.append(
            "task.toml [verifier.environment].allowed_hosts must match [verifier].allowed_hosts"
        )
    check_strict_resource_fields(
        v_env_map,
        label="verifier.environment",
        violations=violations,
    )
    return verifier_workdir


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
            if "agents" not in ria_map:
                violations.append("task.toml [metadata.ria] must specify 'agents'")
            else:
                raw_agents = ria_map["agents"]
                if not is_string_list(raw_agents):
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
    if not is_nonempty_stripped_str(raw_id):
        violations.append("task.toml missing required metadata.task_id")
        return None
    try:
        return validate_task_id(cast(str, raw_id))
    except ValueError as err:
        violations.append(f"task.toml metadata.task_id invalid: {err}")
        return None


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
    check_strict_allowed_keys(
        env_map,
        allowed=strict_environment_keys,
        label="[environment]",
        violations=violations,
    )
    agent_workdir: PurePosixPath | None = None
    raw_wd = env_map.get("workdir")
    if not is_nonempty_stripped_str(raw_wd):
        violations.append("task.toml [environment].workdir is required")
    else:
        try:
            agent_workdir = PurePosixPath(
                validate_stage_workdir(cast(str, raw_wd).strip(), allow_system=False)
            )
        except ValueError as err:
            violations.append(f"task.toml [environment].workdir invalid: {err}")
    _ = check_strict_network_fields(
        env_map,
        label="environment",
        violations=violations,
    )
    check_strict_resource_fields(
        env_map,
        label="environment",
        violations=violations,
    )
    check_strict_env_table(
        env_map,
        label="environment",
        violations=violations,
    )

    hc_table = env_map.get("healthcheck")
    if not isinstance(hc_table, Mapping):
        violations.append("task.toml missing required [environment.healthcheck] table")
        return agent_workdir, None, None
    hc_map = cast(Mapping[str, object], hc_table)
    if not has_exact_healthcheck_keys(hc_map):
        violations.append(
            "task.toml [environment.healthcheck] must contain exact keys {command, timeout_sec, retries}"
        )
    if not is_positive_finite_number(hc_map.get("timeout_sec")):
        violations.append(
            "task.toml [environment.healthcheck].timeout_sec must be a positive finite number"
        )
    retries = hc_map.get("retries")
    if is_invalid_healthcheck_retries(retries):
        violations.append("task.toml [environment.healthcheck].retries must equal 1")
    raw_cmd = hc_map.get("command")
    if is_missing_healthcheck_cmd(raw_cmd, task_id):
        violations.append(
            "task.toml [environment.healthcheck].command must match canonical ria setup command"
        )
        return agent_workdir, None, None
    assert task_id is not None
    parsed_hc = parse_canonical_healthcheck_command(cast(str, raw_cmd), task_id=task_id)
    if parsed_hc is None:
        violations.append(
            "task.toml [environment.healthcheck].command does not match canonical ria setup command"
        )
        return agent_workdir, None, None
    return agent_workdir, parsed_hc[0], parsed_hc[1]


def check_strict_allowed_keys(
    table: Mapping[str, object],
    *,
    allowed: frozenset[str],
    label: str,
    violations: list[str],
) -> None:
    unknown = sorted(key for key in table if key not in allowed)
    if unknown:
        joined = ", ".join(repr(key) for key in unknown)
        violations.append(
            f"task.toml {label} uses unsupported key(s) in strict mode: {joined}"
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
    _ = check_strict_network_fields(
        agent_map,
        label="agent",
        violations=violations,
    )
