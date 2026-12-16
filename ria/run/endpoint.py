import ipaddress
import re
import socket
import urllib.parse
from collections.abc import (
    Mapping,
    Sequence,
)

from ria.model.container import (
    max_port,
    min_port,
)
from ria.parse.network import (
    blocked_allowlist_hosts,
    blocked_allowlist_suffixes,
    has_control_chars,
    hostname_label_re,
    is_restricted_ip_address,
    min_hostname_labels,
    tld_label_re,
    validate_allowed_host,
)
from ria.run.env_expand import extract_plain_env_refs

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


min_uint32_ipv4_int = 1 << 24


max_uint32_ipv4_int = (1 << 32) - 1


non_canonical_ipv4_part_re = re.compile(r"^(?:0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*)$")


min_title_tld_len = 2


jwt_label_count = 3


min_octal_len = 2


min_ipv4_parts = 1


max_ipv4_parts = 4


def is_exact_identity_template(
    key: str,
    template: str,
    refs: Sequence[str],
) -> bool:
    return list(refs) == [key] and template == f"${{{key}}}"


def has_url_scheme_probe(probed: str) -> bool:
    return (
        "://" in probed
        or ":\\" in probed
        or probed.startswith("//")
        or scheme_prefix_re.match(probed) is not None
    )


def normalize_url_probe(raw_val: str) -> str:
    return raw_val.lstrip(leading_c0_space_chars).translate(url_strip_ws_table)


def is_url_like_template_value(template: str) -> bool:
    probed = normalize_url_probe(template)
    if not has_url_scheme_probe(probed):
        return False
    lower_probed = probed.lower()
    return not any(
        lower_probed.startswith(f"{scheme}://") for scheme in allowed_shared_dsn_schemes
    )


def is_endpoint_host_env_key(key: str) -> bool:
    return key.upper() in endpoint_env_host_names


def is_endpoint_url_env_key(key: str) -> bool:
    upper = key.upper()
    return upper in endpoint_env_url_names or upper.endswith(endpoint_env_url_suffixes)


def is_endpoint_env_key(key: str) -> bool:
    return is_endpoint_url_env_key(key) or is_endpoint_host_env_key(key)


def requires_identity_template(key: str, template: str) -> bool:
    return is_endpoint_env_key(key) or is_url_like_template_value(template)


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


def validate_endpoint_env_templates(
    templates: Mapping[str, str], *, label: str
) -> None:
    for key, template in templates.items():
        if not requires_identity_template(key, template):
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
