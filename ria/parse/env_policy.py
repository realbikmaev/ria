import re

from ria.parse.dockerfile_ref import validate_env_key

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


def is_blocked_host_env_key(key: str) -> bool:
    upper = key.upper()
    return (
        key in blocked_host_env_names
        or upper in blocked_host_env_names
        or key.startswith(blocked_host_env_prefixes)
        or upper.startswith(blocked_host_env_prefixes)
    )


def is_unpaired_dollar_at(
    text: str,
    idx: int,
    length: int,
) -> bool:
    return idx + 1 >= length or text[idx + 1] != "$"


def is_dollar_at(text: str, idx: int) -> bool:
    return text[idx] == "$"


def validate_stage_env_key(key: str, *, label: str) -> str:
    clean = validate_env_key(key, label=label)
    if is_blocked_host_env_key(clean):
        raise ValueError(f"{label} cannot set restricted env key: {clean!r}")
    return clean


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


def validate_agent_env_key(key: str, *, label: str) -> str:
    clean = validate_env_key(key, label=label)
    if is_blocked_agent_env_key(clean):
        raise ValueError(f"{label} cannot set restricted agent env key: {clean!r}")
    return clean
