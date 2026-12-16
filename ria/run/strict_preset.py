from collections.abc import Mapping
from typing import cast

from ria.parse.agent_lock import (
    agent_lock,
    agent_name,
    agent_spec,
    parse_baked_agent_specs,
)
from ria.parse.env_policy import is_blocked_host_env_key
from ria.run.config import (
    agent_preset,
    builtin_agents,
)
from ria.run.env_expand import extract_plain_env_refs
from ria.run.preset_policy import (
    native_locked_binary_agents,
    strict_agent_policy,
    validate_kwarg_value,
    validate_model_name,
)


def is_allowed_model_provider(
    provider: str,
    model_suffix: str,
    allowed_providers: frozenset[str],
) -> bool:
    return bool(model_suffix) and provider.lower() in allowed_providers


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


def requires_restricted_net_skip_install(env_net: object, preset: agent_preset) -> bool:
    return (
        isinstance(env_net, str)
        and env_net.strip().lower() in {"no-network", "allowlist"}
        and preset.agent in native_locked_binary_agents
        and preset.kwargs.get("skip_install") is not True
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
