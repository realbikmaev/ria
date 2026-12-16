import re
from collections.abc import Mapping

from ria.parse.dockerfile_ref import validate_env_key
from ria.parse.env_policy import is_blocked_host_env_key
from ria.parse.network import has_control_chars

env_var_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

env_ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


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


def extract_plain_env_refs(template: str) -> set[str]:
    return set(env_var_re.findall(template))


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
