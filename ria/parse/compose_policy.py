import math
import re
from collections.abc import Mapping
from typing import cast

from ria.parse.compose_paths import validate_compose_local_path
from ria.parse.compose_yaml import parse_compose_manifest
from ria.parse.dockerfile_check import ensure_refs_pinned
from ria.parse.dockerfile_ref import is_digest_pinned_ref
from ria.parse.env_policy import (
    has_only_paired_dollars,
    validate_stage_env_key,
)
from ria.parse.network import has_control_chars
from ria.parse.stage_rules import validate_sidecar_name

compose_allowed_service_keys = frozenset(
    {"image", "build", "environment", "command", "deploy"}
)

compose_allowed_build_keys = frozenset({"context", "dockerfile"})

compose_allowed_gpu_device_keys = frozenset({"driver", "count", "capabilities"})

max_compose_gpu_count = 1024

compose_memory_unit_scale: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "m": 1024**2,
    "g": 1024**3,
}

compose_memory_re = re.compile(r"^([1-9][0-9]*)([bBkKmMgG]?)$")

max_compose_memory_bytes = 1 << 62

compose_allowed_limits_keys = frozenset({"cpus", "memory"})

max_compose_cpus = 1024.0

min_compose_cpus = 0.001

compose_allowed_deploy_resources_keys = frozenset({"limits", "reservations"})

compose_whole_env_var_re = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")

compose_cpus_str_re = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")

compose_env_ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def is_invalid_gpu_caps(caps: object) -> bool:
    return not isinstance(caps, list) or caps != ["gpu"]


def is_invalid_gpu_count(count: object) -> bool:
    return (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        or count > max_compose_gpu_count
    )


def is_nonempty_list(value: object) -> bool:
    return isinstance(value, list) and bool(cast(list[object], value))


def has_exact_keys[K](mapping: Mapping[K, object], expected: frozenset[str]) -> bool:
    return frozenset(mapping.keys()) == expected


def validate_compose_deploy_reservations(
    raw_res: object,
    *,
    service_name: str,
    filename: str,
) -> dict[str, list[dict[str, object]]]:
    match raw_res:
        case Mapping():
            res_map = cast(Mapping[object, object], raw_res)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} deploy.resources.reservations must be a mapping"
            )
    if not has_exact_keys(res_map, frozenset({"devices"})):
        raise ValueError(
            f"{filename} service {service_name!r} deploy.resources.reservations must contain only 'devices'"
        )
    raw_devices = res_map["devices"]
    if not is_nonempty_list(raw_devices):
        raise ValueError(
            f"{filename} service {service_name!r} deploy.resources.reservations.devices must be a non-empty list"
        )
    devices: list[dict[str, object]] = []
    for entry in cast(list[object], raw_devices):
        match entry:
            case Mapping():
                dev_map = cast(Mapping[object, object], entry)
            case _:
                raise ValueError(
                    f"{filename} service {service_name!r} GPU device reservation must be a mapping"
                )
        if not has_exact_keys(dev_map, compose_allowed_gpu_device_keys):
            raise ValueError(
                f"{filename} service {service_name!r} GPU device reservation must contain exact keys {{driver, count, capabilities}}"
            )
        driver = dev_map["driver"]
        count = dev_map["count"]
        caps = dev_map["capabilities"]
        if driver != "nvidia":
            raise ValueError(
                f"{filename} service {service_name!r} GPU device reservation driver must be 'nvidia'"
            )
        if is_invalid_gpu_count(count):
            raise ValueError(
                f"{filename} service {service_name!r} GPU device reservation count must be an int in 1..{max_compose_gpu_count}"
            )
        if is_invalid_gpu_caps(caps):
            raise ValueError(
                f"{filename} service {service_name!r} GPU device reservation capabilities must be ['gpu']"
            )
        devices.append({"driver": "nvidia", "count": count, "capabilities": ["gpu"]})
    return {"devices": devices}


def is_invalid_dollar_key(raw_key: object) -> bool:
    return not isinstance(raw_key, str) or "$" in raw_key


def is_invalid_cpu_string(cleaned: str, raw_val: str) -> bool:
    return (
        not cleaned
        or cleaned != raw_val
        or "$" in cleaned
        or not compose_cpus_str_re.fullmatch(cleaned)
    )


def is_invalid_cpu_number(value: float) -> bool:
    return (
        not math.isfinite(value) or value < min_compose_cpus or value > max_compose_cpus
    )


def is_disallowed_mapping_key(raw_key: object, allowed: frozenset[str]) -> bool:
    return not isinstance(raw_key, str) or raw_key not in allowed


def validate_compose_deploy_limits(
    raw_limits: object,
    *,
    service_name: str,
    filename: str,
) -> dict[str, str]:
    match raw_limits:
        case Mapping():
            limits_map = cast(Mapping[object, object], raw_limits)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} deploy.resources.limits must be a mapping"
            )
    if not limits_map:
        raise ValueError(
            f"{filename} service {service_name!r} deploy.resources.limits cannot be empty"
        )
    normalized: dict[str, str] = {}
    for raw_key, raw_val in limits_map.items():
        if is_disallowed_mapping_key(raw_key, compose_allowed_limits_keys):
            raise ValueError(
                f"{filename} service {service_name!r} deploy.resources.limits uses disallowed key: {raw_key!r}"
            )
        if raw_key == "cpus":
            match raw_val:
                case bool():
                    raise ValueError(
                        f"{filename} service {service_name!r} deploy.resources.limits.cpus must be a positive number"
                    )
                case int() | float():
                    if is_invalid_cpu_number(raw_val):
                        raise ValueError(
                            f"{filename} service {service_name!r} deploy.resources.limits.cpus must be in [{min_compose_cpus}, {max_compose_cpus}]"
                        )
                    normalized["cpus"] = str(raw_val)
                case str():
                    cleaned = raw_val.strip()
                    if is_invalid_cpu_string(cleaned, raw_val):
                        raise ValueError(
                            f"{filename} service {service_name!r} deploy.resources.limits.cpus is invalid: {raw_val!r}"
                        )
                    parsed_cpus = float(cleaned)
                    if is_invalid_cpu_number(parsed_cpus):
                        raise ValueError(
                            f"{filename} service {service_name!r} deploy.resources.limits.cpus must be in [{min_compose_cpus}, {max_compose_cpus}]"
                        )
                    normalized["cpus"] = cleaned
                case _:
                    raise ValueError(
                        f"{filename} service {service_name!r} deploy.resources.limits.cpus must be a positive number"
                    )
        else:
            if is_invalid_dollar_key(raw_val):
                raise ValueError(
                    f"{filename} service {service_name!r} deploy.resources.limits.memory is invalid: {raw_val!r}"
                )
            mem_str = cast(str, raw_val)
            mem_match = compose_memory_re.fullmatch(mem_str)
            if mem_match is None:
                raise ValueError(
                    f"{filename} service {service_name!r} deploy.resources.limits.memory is invalid: {mem_str!r}"
                )
            mem_bytes = (
                int(mem_match.group(1))
                * compose_memory_unit_scale[mem_match.group(2).lower()]
            )
            if mem_bytes > max_compose_memory_bytes:
                raise ValueError(
                    f"{filename} service {service_name!r} deploy.resources.limits.memory exceeds 64-bit cap: {mem_str!r}"
                )
            normalized["memory"] = mem_str
    return normalized


def is_nonempty_mapping(value: object) -> bool:
    return isinstance(value, Mapping) and bool(cast(Mapping[object, object], value))


def validate_compose_service_deploy(
    raw_deploy: object,
    *,
    service_name: str,
    filename: str,
) -> dict[str, object]:
    match raw_deploy:
        case Mapping():
            deploy_map = cast(Mapping[object, object], raw_deploy)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} deploy must be a mapping"
            )
    if not has_exact_keys(deploy_map, frozenset({"resources"})):
        raise ValueError(
            f"{filename} service {service_name!r} deploy must contain only 'resources'"
        )
    raw_resources = deploy_map["resources"]
    if not is_nonempty_mapping(raw_resources):
        raise ValueError(
            f"{filename} service {service_name!r} deploy.resources must be a non-empty mapping"
        )
    resources_map = cast(Mapping[object, object], raw_resources)
    normalized_resources: dict[str, object] = {}
    for raw_key, raw_val in resources_map.items():
        if is_disallowed_mapping_key(raw_key, compose_allowed_deploy_resources_keys):
            raise ValueError(
                f"{filename} service {service_name!r} deploy.resources uses disallowed key: {raw_key!r}"
            )
        if raw_key == "limits":
            normalized_resources["limits"] = validate_compose_deploy_limits(
                raw_val,
                service_name=service_name,
                filename=filename,
            )
        else:
            normalized_resources["reservations"] = validate_compose_deploy_reservations(
                raw_val,
                service_name=service_name,
                filename=filename,
            )
    return {"resources": normalized_resources}


def has_unpaired_dollar(token: str) -> bool:
    return "$" in token and not has_only_paired_dollars(token)


def is_invalid_command_token(token: object) -> bool:
    return not isinstance(token, str) or has_control_chars(token)


def validate_compose_service_command(
    raw_cmd: object,
    *,
    service_name: str,
    filename: str,
) -> list[str]:
    match raw_cmd:
        case list():
            cmd_list = cast(list[object], raw_cmd)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} command must be a list of strings"
            )
    normalized: list[str] = []
    for token in cmd_list:
        if is_invalid_command_token(token):
            raise ValueError(
                f"{filename} service {service_name!r} command items must be control-free strings"
            )
        token_str = cast(str, token)
        if has_unpaired_dollar(token_str):
            raise ValueError(
                f"{filename} service {service_name!r} command cannot interpolate variables: {token_str!r}"
            )
        normalized.append(token_str)
    return normalized


def is_invalid_compose_env_key(raw_key: object) -> bool:
    return not isinstance(raw_key, str) or not compose_env_ident_re.fullmatch(raw_key)


def validate_compose_service_environment(
    raw_env: object,
    *,
    service_name: str,
    filename: str,
    allowed_vars: frozenset[str],
) -> dict[str, str]:
    match raw_env:
        case Mapping():
            env_map = cast(Mapping[object, object], raw_env)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} environment must be a key/value mapping"
            )
    normalized: dict[str, str] = {}
    for raw_key, raw_val in env_map.items():
        if is_invalid_compose_env_key(raw_key):
            raise ValueError(
                f"{filename} service {service_name!r} environment uses invalid key: {raw_key!r}"
            )
        key_str = cast(str, raw_key)
        _ = validate_stage_env_key(
            key_str, label=f"{filename} service {service_name!r} environment"
        )
        match raw_val:
            case bool():
                val_str = "true" if raw_val else "false"
            case int():
                val_str = str(raw_val)
            case float():
                if not math.isfinite(raw_val):
                    raise ValueError(
                        f"{filename} service {service_name!r} environment.{key_str} must be finite"
                    )
                val_str = str(raw_val)
            case str():
                val_str = raw_val
            case _:
                raise ValueError(
                    f"{filename} service {service_name!r} environment.{key_str} must be a non-null scalar"
                )
        if "$" in val_str:
            whole_match = compose_whole_env_var_re.fullmatch(val_str)
            if whole_match is not None:
                var_name = whole_match.group(1)
                if var_name not in allowed_vars:
                    raise ValueError(
                        f"{filename} service {service_name!r} environment.{key_str} interpolates unapproved host env var: {var_name}; declare shared sidecar vars under [env] in ria.toml"
                    )
            elif not has_only_paired_dollars(val_str):
                raise ValueError(
                    f"{filename} service {service_name!r} environment.{key_str} uses disallowed interpolation syntax: {val_str!r}"
                )
        normalized[key_str] = val_str
    return normalized


def mismatches_strict_build(
    ctx: str,
    expected_ctx: str,
    df_rel: str,
) -> bool:
    return ctx != expected_ctx or df_rel != "Dockerfile"


def validate_compose_service_build(
    raw_build: object,
    *,
    service_name: str,
    filename: str,
    dangerously_allow_vanilla_tasks: bool,
) -> tuple[dict[str, str], tuple[str, str]]:
    match raw_build:
        case Mapping():
            build_map = cast(Mapping[object, object], raw_build)
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} build must be a mapping with keys {{context, dockerfile}}"
            )
    keys: set[str] = set()
    for raw_key in build_map:
        if is_invalid_dollar_key(raw_key):
            raise ValueError(
                f"{filename} service {service_name!r} build uses invalid key: {raw_key!r}"
            )
        key_str = cast(str, raw_key)
        if key_str not in compose_allowed_build_keys:
            raise ValueError(
                f"{filename} service {service_name!r} build uses disallowed key: {raw_key!r}"
            )
        keys.add(key_str)
    if "context" not in keys:
        raise ValueError(
            f"{filename} service {service_name!r} build must specify 'context'"
        )
    match build_map["context"]:
        case str() as raw_ctx:
            ctx = validate_compose_local_path(
                raw_ctx,
                filename=filename,
                label=f"service {service_name!r} build.context",
            )
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} build.context must be a string"
            )
    match build_map.get("dockerfile", "Dockerfile"):
        case str() as raw_df:
            df_rel = validate_compose_local_path(
                raw_df,
                filename=filename,
                label=f"service {service_name!r} build.dockerfile",
            )
        case _:
            raise ValueError(
                f"{filename} service {service_name!r} build.dockerfile must be a string"
            )
    if not dangerously_allow_vanilla_tasks:
        expected_ctx = f"sidecar/{service_name}"
        if mismatches_strict_build(
            ctx,
            expected_ctx,
            df_rel,
        ):
            raise ValueError(
                f"{filename} service {service_name!r} build must equal {{context: {expected_ctx!r}, dockerfile: 'Dockerfile'}} in strict mode"
            )
    return {"context": ctx, "dockerfile": df_rel}, (ctx, df_rel)


def is_invalid_compose_image(raw_img: object) -> bool:
    return (
        not isinstance(raw_img, str)
        or not raw_img.strip()
        or raw_img != raw_img.strip()
        or has_control_chars(raw_img)
        or "$" in raw_img
    )


def validate_compose_manifest(
    compose_text: str,
    *,
    filename: str,
    allowed_vars: frozenset[str],
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
) -> tuple[dict[str, object], list[tuple[str, str]]]:
    """Validate Compose YAML/JSON against the closed allowlist schema and return canonical JSON doc."""
    parsed = parse_compose_manifest(compose_text, filename=filename)
    if not has_exact_keys(parsed, frozenset({"services"})):
        extra = sorted(str(k) for k in parsed if k != "services")
        if extra:
            raise ValueError(
                f"{filename} uses disallowed top-level Compose key(s): {', '.join(repr(k) for k in extra)}"
            )
        raise ValueError(f"{filename} must define a non-empty 'services' mapping")
    raw_services = parsed["services"]
    if not is_nonempty_mapping(raw_services):
        raise ValueError(f"{filename} 'services' must be a non-empty mapping")

    canonical_services: dict[str, dict[str, object]] = {}
    custom_dockerfiles: list[tuple[str, str]] = []
    for raw_name, raw_svc in cast(Mapping[object, object], raw_services).items():
        if is_invalid_dollar_key(raw_name):
            raise ValueError(f"{filename} has invalid service name: {raw_name!r}")
        service_name = validate_sidecar_name(cast(str, raw_name))
        match raw_svc:
            case Mapping():
                svc_map = cast(Mapping[object, object], raw_svc)
            case _:
                raise ValueError(
                    f"{filename} service {service_name!r} must be a mapping"
                )
        svc_keys: set[str] = set()
        for raw_key in svc_map:
            if is_invalid_dollar_key(raw_key):
                raise ValueError(
                    f"{filename} service {service_name!r} uses invalid directive key: {raw_key!r}"
                )
            key_str = cast(str, raw_key)
            if key_str not in compose_allowed_service_keys:
                raise ValueError(
                    f"{filename} uses disallowed Compose directive: {raw_key!r}"
                )
            svc_keys.add(key_str)
        has_image = "image" in svc_keys
        has_build = "build" in svc_keys
        if has_image == has_build:
            raise ValueError(
                f"{filename} service {service_name!r} must specify exactly one of 'image' or 'build'"
            )

        canonical_svc: dict[str, object] = {}
        if has_image:
            raw_img = svc_map["image"]
            if is_invalid_compose_image(raw_img):
                raise ValueError(
                    f"{filename} service {service_name!r} image must be a literal OCI ref without '$': {raw_img!r}"
                )
            img_str = cast(str, raw_img)
            if not is_digest_pinned_ref(img_str):
                ensure_refs_pinned(
                    (img_str,),
                    label=f"{filename} image",
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                )
            canonical_svc["image"] = img_str
        else:
            canonical_build, df_target = validate_compose_service_build(
                svc_map["build"],
                service_name=service_name,
                filename=filename,
                dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            )
            canonical_svc["build"] = canonical_build
            custom_dockerfiles.append(df_target)

        if "environment" in svc_keys:
            canonical_svc["environment"] = validate_compose_service_environment(
                svc_map["environment"],
                service_name=service_name,
                filename=filename,
                allowed_vars=allowed_vars,
            )
        if "command" in svc_keys:
            canonical_svc["command"] = validate_compose_service_command(
                svc_map["command"],
                service_name=service_name,
                filename=filename,
            )
        if "deploy" in svc_keys:
            canonical_svc["deploy"] = validate_compose_service_deploy(
                svc_map["deploy"],
                service_name=service_name,
                filename=filename,
            )
        canonical_services[service_name] = canonical_svc

    return {"services": canonical_services}, custom_dockerfiles
