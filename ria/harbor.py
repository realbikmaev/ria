import ipaddress
import math
import re
import socket
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import ClassVar, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ria.container import container, image_step, sidecar, validate_env_key

default_agent_user = "agent"
default_verifier_user = "root"
default_agent_workdir = "/home/agent"
default_verifier_workdir = "/verifier"
default_stage_timeout_sec = 1800.0
default_submission_max_depth = 16
default_submission_max_files = 1000
default_submission_max_bytes = 10 * 1024 * 1024
ascii_space = 32
ascii_del = 127
min_hostname_labels = 2
max_hostname_length = 253
ascii_digits_re = re.compile(r"[0-9]+")
posix_account_re = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,31}")
hostname_label_re = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
tld_label_re = re.compile(r"(?:[a-z]{2,63}|xn--[a-z0-9-]{1,59})")
sidecar_name_re = re.compile(r"[a-z][a-z0-9-]{0,62}")
sidecar_artifact_root = PurePosixPath("/sidecar")

restricted_ipv4_networks: tuple[ipaddress.IPv4Network, ...] = tuple(
    ipaddress.IPv4Network(cidr)
    for cidr in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
    )
)
restricted_ipv6_networks: tuple[ipaddress.IPv6Network, ...] = tuple(
    ipaddress.IPv6Network(cidr)
    for cidr in (
        "::/128",
        "::1/128",
        "::ffff:0:0/96",
        "::ffff:0:0:0/96",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "100::/64",
        "2001::/23",
        "2001:db8::/32",
        "2002::/16",
        "3ffe::/16",
        "3fff::/20",
        "5f00::/16",
        "fc00::/7",
        "fe80::/10",
        "fec0::/10",
        "ff00::/8",
    )
)

blocked_allowlist_hosts = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.goog",
        "metadata.google.internal",
        "host.docker.internal",
        "gateway.docker.internal",
        "host.containers.internal",
        "nip.io",
        "sslip.io",
        "xip.io",
        "localtest.me",
        "lvh.me",
        "vcap.me",
    }
)
blocked_allowlist_suffixes = (
    ".localhost",
    ".localhost.localdomain",
    ".localdomain",
    ".local",
    ".internal",
    ".metadata.goog",
    ".home.arpa",
    ".arpa",
    ".svc",
    ".nip.io",
    ".sslip.io",
    ".xip.io",
    ".localtest.me",
    ".lvh.me",
    ".vcap.me",
)

reserved_metadata_keys = frozenset({"task_id", "harbor", "ria"})
blocked_system_users = frozenset(
    {
        "root",
        "daemon",
        "bin",
        "sys",
        "sync",
        "games",
        "man",
        "lp",
        "mail",
        "news",
        "uucp",
        "proxy",
        "www-data",
        "backup",
        "list",
        "irc",
        "gnats",
        "nobody",
        "nogroup",
        "systemd-network",
        "systemd-resolve",
        "messagebus",
        "_apt",
    }
)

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
    "AZURE_",
    "GCP_",
    "GCLOUD_",
    "GOOGLE_CLOUD_",
    "CLOUDFLARE_",
    "STRIPE_",
    "TURSO_",
    "FLY_",
    "SOPS_",
    "VAULT_",
    "OP_",
    "BW_",
    "NPM_",
    "TWILIO_",
    "SLACK_",
    "TELEGRAM_",
    "OPENSSL_",
    "BUILDKIT_",
    "BUILDX_",
    "AGY_CLI_",
    "CLOUD_CODE_",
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
        "NODE_TLS_REJECT_UNAUTHORIZED",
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
        "RES_OPTIONS",
        "LOCALDOMAIN",
        "CONFIG_PATH",
        "SWEAGENT_COMPLETION_KWARGS",
    }
)


agent_env_blocked_prefixes = (
    "AGY_",
    "GEMINI_",
    "CLOUD_CODE_",
    "ANTHROPIC_",
    "OPENAI_",
    "CLAUDE_",
    "CODEX_",
    "OPENROUTER_",
    "FX_",
    "LLM_",
    "VLLM_",
    "HOSTED_VLLM_",
    "LITELLM_",
    "LLAMACPP_",
    "GLM_",
    "KIMI_",
    "MINIMAX_",
    "DEEPSEEK_",
    "OLLAMA_",
    "VERCEL_AI_GATEWAY_",
    "COPILOT_",
    "DEVIN_",
    "DYNAMO_",
    "MUSE_CODE_",
    "VIBE_",
    "XAI_",
    "GROQ_",
    "MISTRAL_",
    "MOONSHOT_",
    "NEBIUS_",
    "DEEPINFRA_",
    "DOUBAO_",
    "OVHCLOUD_",
    "SAMBANOVA_",
    "TOGETHER_",
    "TOGETHERAI_",
    "WRITER_",
    "NVIDIA_",
    "LANGSMITH_",
    "META_",
    "ZAI_",
    "Z_AI_",
    "MSWEA_",
    "SWE_AGENT_",
    "JUNIE_",
    "CLINE_",
    "CURSOR_",
    "HERMES_",
    "ROVODEV_",
    "CODE_PUPPY_",
    "FIREWORKS_",
    "CEREBRAS_",
    "DASHSCOPE_",
    "PERPLEXITY_",
    "COHERE_",
    "REPLICATE_",
    "ZHIPUAI_",
    "VOLCENGINE_",
    "SILICONFLOW_",
    "GDC_",
    "WATSONX_",
    "BASETEN_",
    "CHUTES_",
    "FEATHERLESS_AI_",
    "NSCALE_",
    "RECRAFT_",
    "VOYAGE_",
    "FRIENDLI_",
    "HYPERBOLIC_",
    "LAMBDA_",
    "PARASAIL_",
    "VENICE_",
    "NOVITA_",
    "AI21_",
)
agent_env_blocked_names = frozenset(
    {
        "GOOGLE_API_KEY",
        "GOOGLE_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_VERTEX_BASE_URL",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "DATABRICKS_HOST",
        "TETRATE_HOST",
        "GOOGLE_HOST",
        "OLLAMA_HOST",
        "SNOWFLAKE_HOST",
        "LANGFUSE_HOST",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_CONFIG",
        "HOSTED_VLLM_API_BASE",
        "VLLM_API_BASE",
        "VERCEL_OIDC_TOKEN",
        "AI_GATEWAY_API_KEY",
        "HF_ENDPOINT_URL",
        "HF_ENDPOINT",
        "HUGGINGFACE_API_BASE",
        "HUGGINGFACE_BASE_URL",
        "MCP_SSE_URL",
        "EVE_HOST",
        "BEDROCK_API_BASE",
        "VERTEXAI_BASE_URL",
        "OCI_API_BASE",
        "GITHUB_COPILOT_API_BASE",
    }
)

dangerous_env_prefixes = ("LD_", "PYTHON", "BASH_FUNC_", "GIT_", "UV_", "PIP_")
dangerous_env_names = frozenset(
    {
        "BASH_ENV",
        "ENV",
        "CDPATH",
        "IFS",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SHELLOPTS",
        "BASHOPTS",
        "PS4",
        "PROMPT_COMMAND",
        "GCONV_PATH",
        "GLIBC_TUNABLES",
        "NODE_OPTIONS",
        "NODE_PATH",
        "NODE_EXTRA_CA_CERTS",
        "NODE_TLS_REJECT_UNAUTHORIZED",
        "PERL5OPT",
        "PERL5LIB",
        "RUBYOPT",
        "RUBYLIB",
        "JAVA_TOOL_OPTIONS",
        "_JAVA_OPTIONS",
        "JDK_JAVA_OPTIONS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "HOSTALIASES",
        "RES_OPTIONS",
    }
)
sidecar_whole_env_var_re = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
wildcard_prefix_len = 2
allowed_dns_families = frozenset({socket.AF_INET, socket.AF_INET6})
invalid_hostname_chars = frozenset({"/", ":", "@", "?", "#"})


def is_under_path_root(parsed: PurePosixPath, root: PurePosixPath) -> bool:
    return parsed == root or parsed.is_relative_to(root)


def has_dot_path_segments(raw_parts: list[str]) -> bool:
    return "." in raw_parts or ".." in raw_parts


def split_nonempty_workdir_parts(workdir: str) -> list[str]:
    return [part for part in workdir.split("/") if part]


def is_invalid_workdir_text(workdir: str) -> bool:
    return (
        not workdir
        or workdir != workdir.strip()
        or has_control_chars(workdir)
        or any(ch.isspace() for ch in workdir)
        or "\\" in workdir
        or "$" in workdir
    )


def is_invalid_sidecar_name(name: str) -> bool:
    return (
        not sidecar_name_re.fullmatch(name)
        or name == "main"
        or name.startswith("harbor-")
    )


def is_blocked_system_user(user: str) -> bool:
    return user.lower() in blocked_system_users


def is_root_token(token: str) -> bool:
    return token.lower() == "root"


def is_numeric_or_colon_user(user: str) -> bool:
    return ":" in user or bool(ascii_digits_re.fullmatch(user))


def is_invalid_user_text(user: str) -> bool:
    return (
        not user
        or user != user.strip()
        or has_control_chars(user)
        or any(ch.isspace() for ch in user)
    )


def is_unsupported_address_family(family: int) -> bool:
    return family not in allowed_dns_families


def resolve_public_dns_host(
    hostname: str,
    *,
    label: str,
    allow_nxdomain: bool = False,
) -> None:
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as err:
        if allow_nxdomain:
            return
        raise ValueError(
            f"{label} host {hostname!r} failed DNS resolution: {err}"
        ) from err
    except OSError as err:
        raise ValueError(
            f"{label} host {hostname!r} failed DNS resolution: {err}"
        ) from err
    if not infos:
        if allow_nxdomain:
            return
        raise ValueError(f"{label} host {hostname!r} resolved to no IP addresses")
    for family, _, _, _, sockaddr in infos:
        if is_unsupported_address_family(family):
            raise ValueError(
                f"{label} host {hostname!r} resolved to unsupported address family {family}"
            )
        raw_ip = str(sockaddr[0])
        if "%" in raw_ip:
            raise ValueError(
                f"{label} host {hostname!r} resolved to scoped address {raw_ip!r}"
            )
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError as err:
            raise ValueError(
                f"{label} host {hostname!r} resolved to invalid IP {raw_ip!r}"
            ) from err
        if is_restricted_ip_address(addr):
            raise ValueError(
                f"{label} host {hostname!r} resolved to non-global IP {raw_ip!r}"
            )


def is_restricted_ip_network(
    net: ipaddress.IPv4Network | ipaddress.IPv6Network,
) -> bool:
    if isinstance(net, ipaddress.IPv6Network):
        if net.is_site_local:
            return True
        if any(net.overlaps(bad) for bad in restricted_ipv6_networks):
            return True
    elif any(net.overlaps(bad) for bad in restricted_ipv4_networks):
        return True
    return (
        net.prefixlen == 0
        or net.is_unspecified
        or net.is_loopback
        or net.is_link_local
        or net.is_private
        or net.is_multicast
        or net.is_reserved
        or not net.is_global
    )


def is_restricted_ip_or_network(raw: str) -> bool | None:
    if "%" in raw:
        return True
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        try:
            net = ipaddress.ip_network(raw, strict=True)
        except ValueError:
            return None
        return is_restricted_ip_network(net)
    return is_restricted_ip_address(addr)


def is_ip_or_network_literal(raw_host: str) -> bool:
    return is_restricted_ip_or_network(raw_host) is not None


def is_invalid_positive_int(value: object) -> bool:
    return isinstance(value, bool) or not isinstance(value, int) or value <= 0


def is_invalid_positive_finite_number(value: object) -> bool:
    return (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    )


def validate_extra_toml_env_table(table: object, prefix: tuple[str, ...]) -> None:
    match table:
        case Mapping():
            env_map = cast(Mapping[object, object], table)
        case _:
            dotted = ".".join(prefix)
            raise ValueError(
                f"extra_toml cannot set disallowed or protected task.toml field: {dotted!r}"
            )
    for raw_key, value in env_map.items():
        match raw_key:
            case str() as key:
                pass
            case _:
                raise TypeError(f"extra_toml key must be a string, got {raw_key!r}")
        dotted = ".".join((*prefix, key))
        match key:
            case "build_timeout_sec":
                if is_invalid_positive_finite_number(value):
                    raise ValueError(
                        f"extra_toml {dotted!r} must be a positive finite number"
                    )
            case "storage_mb":
                if is_invalid_positive_int(value):
                    raise ValueError(
                        f"extra_toml {dotted!r} must be a positive integer"
                    )
            case _:
                raise ValueError(
                    f"extra_toml cannot set disallowed or protected task.toml field: {dotted!r}"
                )


def reject_mcp_servers_in_extra(node: object, prefix: tuple[str, ...]) -> None:
    match node:
        case Mapping():
            for key, value in cast(Mapping[object, object], node).items():
                if key == "mcp_servers":
                    dotted = ".".join((*prefix, "mcp_servers"))
                    raise ValueError(
                        f"extra_toml cannot set disallowed or protected task.toml field: {dotted!r}"
                    )
                if isinstance(key, str):
                    reject_mcp_servers_in_extra(value, (*prefix, key))
        case list() | tuple():
            for item in cast(Sequence[object], node):
                reject_mcp_servers_in_extra(item, prefix)
        case _:
            pass


def is_disallowed_extra_meta_key(meta_key: object) -> bool:
    return (
        not isinstance(meta_key, str)
        or not meta_key
        or meta_key in reserved_metadata_keys
        or meta_key == "mcp_servers"
    )


def has_too_few_labels(labels: list[str]) -> bool:
    return len(labels) < min_hostname_labels


def is_invalid_wildcard_domain(check_domain: str) -> bool:
    return "*" in check_domain or len(check_domain) > max_hostname_length


def is_blocked_allowlist_hostname(lowered: str) -> bool:
    return lowered in blocked_allowlist_hosts or lowered.endswith(
        blocked_allowlist_suffixes
    )


def has_invalid_hostname_chars(lowered: str) -> bool:
    return not lowered or any(ch in invalid_hostname_chars for ch in lowered)


def is_invalid_raw_host(host: str) -> bool:
    return (
        not host
        or host != host.strip()
        or has_control_chars(host)
        or any(ch.isspace() for ch in host)
        or host.startswith("-")
    )


def is_in_restricted_ipv4_network(addr: ipaddress.IPv4Address) -> bool:
    return any(addr in bad for bad in restricted_ipv4_networks)


def is_in_restricted_ipv6_network(addr: ipaddress.IPv6Address) -> bool:
    return any(addr in bad for bad in restricted_ipv6_networks)


def has_mapped_restricted_ipv4(addr: ipaddress.IPv6Address) -> bool:
    return addr.ipv4_mapped is not None and is_restricted_ip_address(addr.ipv4_mapped)


def is_unpaired_dollar_at(
    text: str,
    idx: int,
    length: int,
) -> bool:
    return idx + 1 >= length or text[idx + 1] != "$"


def is_dollar_at(text: str, idx: int) -> bool:
    return text[idx] == "$"


def is_disallowed_numeric_uid(numeric: int, *, allow_root: bool) -> bool:
    return not allow_root and numeric <= 0


def validate_account_token(
    token: str,
    *,
    label: str,
    allow_root: bool,
) -> None:
    if not token:
        raise ValueError(f"invalid {label}: empty")
    if ascii_digits_re.fullmatch(token):
        numeric = int(token)
        if is_disallowed_numeric_uid(numeric, allow_root=allow_root):
            raise ValueError("agent stage cannot run as root or non-positive uid")
        return
    if not posix_account_re.fullmatch(token):
        raise ValueError(f"invalid {label}: {token!r}")
    if is_root_token(token):
        if not allow_root:
            raise ValueError("agent stage cannot run as root")
        if token != "root":
            raise ValueError(f"invalid {label}: {token!r} (use lowercase 'root')")


def is_disallowed_int_uid(user: int, *, allow_root: bool) -> bool:
    return user < 0 or (not allow_root and user == 0)


def is_outside_expected_root(
    parsed: PurePosixPath,
    expected_root: PurePosixPath,
) -> bool:
    return parsed == expected_root or not parsed.is_relative_to(expected_root)


def validate_stage_workdir(workdir: str, *, allow_system: bool) -> str:
    if is_invalid_workdir_text(workdir):
        raise ValueError(f"stage workdir must be a clean POSIX path, got {workdir!r}")
    if not workdir.startswith("/"):
        raise ValueError(
            f"stage workdir must be an absolute POSIX path, got {workdir!r}"
        )
    if "//" in workdir:
        raise ValueError(
            f"stage workdir must not contain repeated slashes, got {workdir!r}"
        )
    raw_parts = split_nonempty_workdir_parts(workdir)
    if has_dot_path_segments(raw_parts):
        raise ValueError(
            f"stage workdir must not contain '.' or '..' segments, got {workdir!r}"
        )

    parsed = PurePosixPath(workdir)
    if allow_system:
        return parsed.as_posix()
    if parsed in reserved_agent_workdir_exact:
        raise ValueError(f"agent workdir cannot be reserved system path: {workdir!r}")
    for root in reserved_agent_workdir_roots:
        if is_under_path_root(parsed, root):
            raise ValueError(
                f"agent workdir cannot be under protected path {root.as_posix()!r}: {workdir!r}"
            )
    return parsed.as_posix()


def has_control_chars(value: str) -> bool:
    return any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in value)


def validate_stage_env_key(key: str, *, label: str) -> str:
    clean = validate_env_key(key, label=label)
    if is_blocked_host_env_key(clean):
        raise ValueError(f"{label} cannot set restricted env key: {clean!r}")
    return clean


def validate_sidecar_name(name: str) -> str:
    if is_invalid_sidecar_name(name):
        raise ValueError(
            f"invalid sidecar service name {name!r}: must match {sidecar_name_re.pattern}, not 'main' or 'harbor-*'"
        )
    return name


def validate_allowed_hosts(hosts: Sequence[str]) -> list[str]:
    return [validate_allowed_host(host) for host in hosts]


def validate_agent_user(user: str | int) -> str:
    match user:
        case bool():
            raise TypeError("agent user cannot be a boolean")
        case int():
            raise ValueError(
                f"agent user must be a named non-root POSIX username, got numeric uid {user!r} (numeric UIDs collapse to gid/uid 0 on Docker/Modal)"
            )
        case str():
            if is_invalid_user_text(user):
                raise ValueError(f"invalid agent user: {user!r}")
            if is_numeric_or_colon_user(user):
                raise ValueError(
                    f"agent user must be a named non-root POSIX username, got {user!r} (numeric UIDs and user:group collapse to gid/uid 0 on Docker/Modal)"
                )
            if not posix_account_re.fullmatch(user):
                raise ValueError(f"invalid agent user: {user!r}")
            if is_root_token(user):
                raise ValueError("agent stage cannot run as root")
            if is_blocked_system_user(user):
                raise ValueError(
                    f"agent stage cannot run as reserved system user: {user!r}"
                )
            return user


reserved_agent_workdir_exact = frozenset(
    {
        PurePosixPath("/"),
        PurePosixPath("/home"),
        PurePosixPath("/tmp"),
        PurePosixPath("/private/tmp"),
        PurePosixPath("/var"),
        PurePosixPath("/var/tmp"),
        PurePosixPath("/private/var"),
        PurePosixPath("/private/var/tmp"),
    }
)

reserved_agent_workdir_roots = (
    PurePosixPath("/ria"),
    PurePosixPath("/sidecar"),
    PurePosixPath("/tests"),
    PurePosixPath("/logs"),
    PurePosixPath("/opt"),
    PurePosixPath("/etc"),
    PurePosixPath("/usr"),
    PurePosixPath("/bin"),
    PurePosixPath("/sbin"),
    PurePosixPath("/lib"),
    PurePosixPath("/lib64"),
    PurePosixPath("/proc"),
    PurePosixPath("/sys"),
    PurePosixPath("/dev"),
    PurePosixPath("/root"),
    PurePosixPath("/boot"),
    PurePosixPath("/run"),
    PurePosixPath("/var/lib"),
    PurePosixPath("/var/log"),
    PurePosixPath("/var/run"),
)


def resolve_allowed_hosts_dns(hosts: Sequence[str], *, label: str) -> None:
    for raw_host in hosts:
        if is_ip_or_network_literal(raw_host):
            continue
        lowered = raw_host.lower().rstrip(".")
        if lowered.startswith("*."):
            resolve_public_dns_host(
                lowered[wildcard_prefix_len:],
                label=label,
                allow_nxdomain=True,
            )
        else:
            resolve_public_dns_host(
                lowered,
                label=label,
                allow_nxdomain=False,
            )


def validate_harbor_metadata(metadata: Mapping[str, object]) -> None:
    for key in metadata:
        if key in reserved_metadata_keys:
            raise ValueError(
                f"harbor metadata cannot set reserved top-level key: {key!r}"
            )


def validate_extra_toml(extra: Mapping[str, object]) -> None:
    for key, value in extra.items():
        match key:
            case "metadata":
                match value:
                    case Mapping():
                        meta_map = cast(Mapping[object, object], value)
                    case _:
                        raise ValueError(
                            "extra_toml cannot set disallowed or protected task.toml field: 'metadata'"
                        )
                for meta_key, meta_value in meta_map.items():
                    if is_disallowed_extra_meta_key(meta_key):
                        raise ValueError(
                            f"extra_toml cannot set disallowed or protected task.toml field: 'metadata.{meta_key}'"
                        )
                    reject_mcp_servers_in_extra(
                        meta_value, ("metadata", cast(str, meta_key))
                    )
            case "environment":
                validate_extra_toml_env_table(value, ("environment",))
            case "verifier":
                match value:
                    case Mapping():
                        verifier_map = cast(Mapping[object, object], value)
                    case _:
                        raise ValueError(
                            "extra_toml cannot set disallowed or protected task.toml field: 'verifier'"
                        )
                for v_key, v_value in verifier_map.items():
                    if v_key != "environment":
                        raise ValueError(
                            f"extra_toml cannot set disallowed or protected task.toml field: 'verifier.{v_key}'"
                        )
                    validate_extra_toml_env_table(v_value, ("verifier", "environment"))
            case _:
                raise ValueError(
                    f"extra_toml cannot set disallowed or protected task.toml field: {key!r}"
                )


def validate_allowed_host(host: str) -> str:
    if is_invalid_raw_host(host):
        raise ValueError(f"invalid allowed host: {host!r}")
    ip_check = is_restricted_ip_or_network(host)
    if ip_check is True:
        raise ValueError(
            f"allowed host cannot target non-global/private/metadata IP or CIDR: {host!r}"
        )
    if ip_check is False:
        return host

    lowered = host.lower()
    if lowered.endswith(".."):
        raise ValueError(f"invalid allowed hostname: {host!r}")
    lowered = lowered.rstrip(".")
    if has_invalid_hostname_chars(lowered):
        raise ValueError(f"invalid allowed hostname: {host!r}")
    if is_blocked_allowlist_hostname(lowered):
        raise ValueError(
            f"allowed host cannot target local or metadata hostname: {host!r}"
        )

    is_wildcard = lowered.startswith("*.")
    check_domain = lowered[wildcard_prefix_len:] if is_wildcard else lowered
    if is_invalid_wildcard_domain(check_domain):
        raise ValueError(f"invalid wildcard host pattern: {host!r}")
    labels = check_domain.split(".")
    if has_too_few_labels(labels):
        raise ValueError(
            f"allowed host must specify at least a domain and TLD: {host!r}"
        )
    if not all(hostname_label_re.fullmatch(label) for label in labels):
        raise ValueError(f"invalid allowed hostname: {host!r}")
    if not tld_label_re.fullmatch(labels[-1]):
        raise ValueError(f"invalid allowed hostname TLD: {host!r}")
    for label in labels:
        if label.startswith("xn--"):
            try:
                decoded = label.encode("ascii").decode("idna")
            except UnicodeError as err:
                raise ValueError(
                    f"invalid punycode allowed hostname: {host!r}"
                ) from err
            if not decoded:
                raise ValueError(f"invalid punycode allowed hostname: {host!r}")
    return host


def validate_agent_env_key(key: str, *, label: str) -> str:
    clean = validate_env_key(key, label=label)
    if is_blocked_agent_env_key(clean):
        raise ValueError(f"{label} cannot set restricted agent env key: {clean!r}")
    return clean


def paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def is_restricted_ip_address(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.is_site_local:
            return True
        if has_mapped_restricted_ipv4(addr):
            return True
        if is_in_restricted_ipv6_network(addr):
            return True
    elif is_in_restricted_ipv4_network(addr):
        return True
    return (
        addr.is_unspecified
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_private
        or addr.is_multicast
        or addr.is_reserved
        or not addr.is_global
    )


def is_blocked_host_env_key(key: str) -> bool:
    upper = key.upper()
    return (
        key in blocked_host_env_names
        or upper in blocked_host_env_names
        or key.startswith(blocked_host_env_prefixes)
        or upper.startswith(blocked_host_env_prefixes)
    )


def is_blocked_agent_env_key(key: str) -> bool:
    upper = key.upper()
    return (
        is_blocked_host_env_key(key)
        or upper in agent_env_blocked_names
        or upper.startswith(agent_env_blocked_prefixes)
    )


def has_only_paired_dollars(text: str) -> bool:
    idx = 0
    length = len(text)
    while idx < length:
        if is_dollar_at(text, idx):
            if is_unpaired_dollar_at(
                text,
                idx,
                length,
            ):
                return False
            idx += 2
            continue
        idx += 1
    return True


def verifier_workdir_overlaps_agent(
    verifier_wd_path: PurePosixPath,
    agent_wd_path: PurePosixPath,
    sub_targets: list[PurePosixPath],
) -> bool:
    return (
        paths_overlap(verifier_wd_path, agent_wd_path)
        or paths_overlap(verifier_wd_path, agent_wd_path / "qa")
        or any(paths_overlap(verifier_wd_path, sub_p) for sub_p in sub_targets)
    )


def validate_stage_user(user: str | int, *, allow_root: bool) -> str | int:
    role = "stage" if allow_root else "agent"
    match user:
        case bool():
            raise TypeError(f"{role} user cannot be a boolean")
        case int():
            if is_disallowed_int_uid(user, allow_root=allow_root):
                raise ValueError("agent stage cannot run as root or non-positive uid")
            return user
        case str():
            if is_invalid_user_text(user):
                raise ValueError(f"invalid {role} user: {user!r}")
            match user.split(":"):
                case [user_token]:
                    validate_account_token(
                        user_token,
                        label=f"{role} user",
                        allow_root=allow_root,
                    )
                case [user_token, group_token]:
                    validate_account_token(
                        user_token,
                        label=f"{role} user",
                        allow_root=allow_root,
                    )
                    validate_account_token(
                        group_token,
                        label=f"{role} group",
                        allow_root=allow_root,
                    )
                case _:
                    raise ValueError(f"invalid {role} user: {user!r}")
            return user


def validate_stage_sidecars(sidecars: Mapping[str, sidecar]) -> None:
    used_ports: dict[int, str] = {}
    seen_artifacts: list[PurePosixPath] = []
    for name, sc in sidecars.items():
        _ = validate_sidecar_name(name)
        for port in sc.ports:
            if port in used_ports:
                raise ValueError(
                    f"sidecar port {port} collides between {used_ports[port]!r} and {name!r}"
                )
            used_ports[port] = name
        for env_key, env_val in sc.env.items():
            _ = validate_stage_env_key(env_key, label=f"sidecar {name!r} env var")
            if "$" in env_val:
                whole_match = sidecar_whole_env_var_re.fullmatch(env_val)
                if whole_match is not None:
                    if is_blocked_host_env_key(whole_match.group(1)):
                        raise ValueError(
                            f"sidecar {name!r} env var {env_key!r} cannot interpolate restricted host env var: {whole_match.group(1)!r}"
                        )
                elif not has_only_paired_dollars(env_val):
                    raise ValueError(
                        f"sidecar {name!r} env var {env_key!r} uses disallowed '$' interpolation syntax: {env_val!r}; use '${{VAR}}' or escape literal '$' as '$$'"
                    )
        expected_root = sidecar_artifact_root / name
        for raw_artifact in sc.artifacts:
            clean = validate_stage_workdir(raw_artifact, allow_system=True)
            parsed = PurePosixPath(clean)
            if is_outside_expected_root(parsed, expected_root):
                raise ValueError(
                    f"sidecar {name!r} artifact {raw_artifact!r} must stay strictly under {expected_root.as_posix()!r}"
                )
            if any(paths_overlap(parsed, prev) for prev in seen_artifacts):
                raise ValueError(
                    f"sidecar {name!r} artifact {raw_artifact!r} overlaps another sidecar artifact"
                )
            seen_artifacts.append(parsed)


def normalize_submissions(
    entries: Sequence[str | submission],
) -> tuple[submission, ...]:
    normalized: list[submission] = []
    seen_paths: list[PurePosixPath] = []
    for entry in entries:
        match entry:
            case str():
                item = submission(path=entry)
            case submission():
                item = entry
        parsed = PurePosixPath(item.path)
        for prev in seen_paths:
            if parsed == prev:
                raise ValueError(f"duplicate submission path: {item.path!r}")
            if paths_overlap(parsed, prev):
                raise ValueError(
                    f"overlapping submission paths: {prev.as_posix()!r} and {item.path!r}"
                )
        seen_paths.append(parsed)
        normalized.append(item)
    return tuple(normalized)


def is_verifier_only_artifact_sidecar(
    sc: sidecar,
    agent_sidecars: Mapping[str, sidecar],
    name: str,
) -> bool:
    return bool(sc.artifacts) and agent_sidecars.get(name) != sc


def is_sidecar_submission_namespace(sub_path: str) -> bool:
    return PurePosixPath(sub_path).parts[0] == "sidecar"


class setup_config(BaseModel):
    """Root-phase setup timeout and allowlisted hosts."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    timeout_sec: float = default_stage_timeout_sec
    hosts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_timeout(self) -> Self:
        if is_invalid_positive_finite_number(self.timeout_sec):
            raise ValueError(
                f"setup timeout_sec must be finite and > 0, got {self.timeout_sec}"
            )
        _ = validate_allowed_hosts(self.hosts)
        return self


def is_non_path_env_step(step: image_step) -> bool:
    return step.kind == "env" and step.args[0] != "PATH"


def is_invalid_submission_text(path: str) -> bool:
    return (
        not path
        or path != path.strip()
        or has_control_chars(path)
        or any(ch.isspace() for ch in path)
        or "\\" in path
        or "$" in path
    )


def has_invalid_submission_parts(raw_parts: list[str]) -> bool:
    return not raw_parts or any(part in {"", ".", ".."} for part in raw_parts)


class stage(BaseModel):
    """Per-stage Harbor runtime config for agent or verifier."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    container: container
    timeout_sec: float = default_stage_timeout_sec
    user: str | int | None = None
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    hosts: list[str] = Field(default_factory=list)
    sidecars: dict[str, sidecar] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_stage(self) -> Self:
        if is_invalid_positive_finite_number(self.timeout_sec):
            raise ValueError(
                f"stage timeout_sec must be finite and > 0, got {self.timeout_sec}"
            )
        workdir = self.workdir
        if workdir is not None:
            _ = validate_stage_workdir(workdir, allow_system=True)
        for key in self.container.env:
            _ = validate_stage_env_key(key, label="container env var")
        for key in self.env:
            _ = validate_stage_env_key(key, label="stage env var")
        _ = validate_allowed_hosts(self.hosts)
        validate_stage_sidecars(self.sidecars)
        return self


class submission(BaseModel):
    """Declared agent submission path and custody limits."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    path: str
    max_depth: int = default_submission_max_depth
    max_files: int = default_submission_max_files
    max_bytes: int = default_submission_max_bytes

    @model_validator(mode="after")
    def check_submission(self) -> Self:
        if is_invalid_submission_text(self.path):
            raise ValueError(
                f"submission path must be a clean relative POSIX path, got {self.path!r}"
            )
        if self.path.startswith("/"):
            raise ValueError(
                f"submission path must be relative to agent workdir, got {self.path!r}"
            )
        if "//" in self.path:
            raise ValueError(
                f"submission path must not contain repeated slashes, got {self.path!r}"
            )
        trimmed = self.path.removesuffix("/")
        raw_parts = trimmed.split("/")
        if has_invalid_submission_parts(raw_parts):
            raise ValueError(f"invalid submission path: {self.path!r}")
        if is_invalid_positive_int(self.max_depth):
            raise ValueError(f"max_depth must be > 0, got {self.max_depth}")
        if is_invalid_positive_int(self.max_files):
            raise ValueError(f"max_files must be > 0, got {self.max_files}")
        if is_invalid_positive_int(self.max_bytes):
            raise ValueError(f"max_bytes must be > 0, got {self.max_bytes}")
        return self


def artifact_overlaps_workdirs(
    parsed: PurePosixPath,
    agent_wd_path: PurePosixPath,
    verifier_wd_path: PurePosixPath,
) -> bool:
    return paths_overlap(parsed, agent_wd_path) or paths_overlap(
        parsed, verifier_wd_path
    )


class harbor(BaseModel):
    """Harbor task specification returned by `task.build()`."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    agent: stage
    verifier: stage
    solve: Path | None = None
    setup: setup_config = Field(default_factory=setup_config)
    submissions: Sequence[str | submission] = ()
    metadata: dict[str, object] = Field(default_factory=dict)
    extra_toml: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def apply_defaults_and_validate(self) -> Self:
        agent_user = validate_agent_user(
            self.agent.user if self.agent.user is not None else default_agent_user
        )
        agent_workdir = validate_stage_workdir(
            self.agent.workdir or default_agent_workdir, allow_system=False
        )
        verifier_user = validate_stage_user(
            self.verifier.user
            if self.verifier.user is not None
            else default_verifier_user,
            allow_root=True,
        )
        if verifier_user != default_verifier_user:
            raise ValueError(
                f"verifier stage must run as 'root' in separate mode, got {verifier_user!r}"
            )
        for key in self.agent.container.env:
            _ = validate_agent_env_key(key, label="agent container env var")
        for key in self.agent.env:
            _ = validate_agent_env_key(key, label="agent stage env var")
        for step in self.agent.container.image.steps:
            if is_non_path_env_step(step):
                _ = validate_agent_env_key(step.args[0], label="agent image env var")
        verifier_workdir = validate_stage_workdir(
            self.verifier.workdir or default_verifier_workdir, allow_system=True
        )
        validate_harbor_metadata(self.metadata)
        validate_extra_toml(self.extra_toml)
        normalized_subs = normalize_submissions(self.submissions)

        for name, sc in self.verifier.sidecars.items():
            if is_verifier_only_artifact_sidecar(
                sc,
                self.agent.sidecars,
                name,
            ):
                raise ValueError(
                    f"verifier-only sidecar {name!r} cannot declare artifacts; declare artifacts on agent.sidecars"
                )

        agent_wd_path = PurePosixPath(agent_workdir)
        verifier_wd_path = PurePosixPath(verifier_workdir)
        sub_targets = [agent_wd_path / sub.path for sub in normalized_subs]
        if verifier_workdir_overlaps_agent(
            verifier_wd_path,
            agent_wd_path,
            sub_targets,
        ):
            raise ValueError(
                f"verifier.workdir {verifier_workdir!r} cannot overlap agent.workdir {agent_workdir!r}, submissions, or qa dir"
            )
        has_sidecar_artifacts = any(sc.artifacts for sc in self.agent.sidecars.values())
        if has_sidecar_artifacts:
            for sub in normalized_subs:
                if is_sidecar_submission_namespace(sub.path):
                    raise ValueError(
                        f"submission {sub.path!r} collides with reserved out/sidecar/ namespace when sidecar artifacts are declared"
                    )
        for name, sc in self.agent.sidecars.items():
            for raw_artifact in sc.artifacts:
                parsed = PurePosixPath(raw_artifact)
                if artifact_overlaps_workdirs(
                    parsed,
                    agent_wd_path,
                    verifier_wd_path,
                ):
                    raise ValueError(
                        f"sidecar {name!r} artifact {raw_artifact!r} overlaps stage workdir"
                    )
                if any(paths_overlap(parsed, sub_p) for sub_p in sub_targets):
                    raise ValueError(
                        f"sidecar {name!r} artifact {raw_artifact!r} overlaps declared submission"
                    )

        object.__setattr__(
            self,
            "agent",
            self.agent.model_copy(
                update={"user": agent_user, "workdir": agent_workdir}
            ),
        )
        object.__setattr__(
            self,
            "verifier",
            self.verifier.model_copy(
                update={"user": verifier_user, "workdir": verifier_workdir}
            ),
        )
        object.__setattr__(
            self,
            "submissions",
            normalized_subs,
        )
        return self
