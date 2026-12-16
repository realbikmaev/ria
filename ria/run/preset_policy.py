import math
import re
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Literal

from ria.parse.network import has_control_chars

agent_name_re = re.compile(r"[a-z0-9][a-z0-9._-]*")

kwarg_key_re = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")

kwarg_kind = Literal["bool", "pos_int", "version", "effort", "parser", "scalar"]

strict_version_re = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}(?:[-+][0-9A-Za-z.]{1,32})?")

vanilla_kwarg_str_re = re.compile(r"[A-Za-z0-9_.+-]{1,128}")

allowed_reasoning_efforts = frozenset(
    {"minimal", "low", "medium", "high", "xhigh", "max"}
)

allowed_parser_names = frozenset({"json", "xml"})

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


def is_valid_agent_identifier(agent: str) -> bool:
    return (
        bool(agent)
        and agent_name_re.fullmatch(agent) is not None
        and agent in vanilla_allowed_agents
        and ".." not in agent
    )


def is_valid_parser_value(value: object) -> bool:
    return isinstance(value, str) and value in allowed_parser_names


def is_valid_effort_value(value: object) -> bool:
    return isinstance(value, str) and value in allowed_reasoning_efforts


def is_valid_version_value(value: object) -> bool:
    return isinstance(value, str) and strict_version_re.fullmatch(value) is not None


def is_positive_int_value(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def is_valid_kwarg_key(key: str) -> bool:
    return kwarg_key_re.fullmatch(key) is not None and not key.startswith("-")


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


def validate_effort_value(value: str) -> str:
    cleaned = validate_cli_scalar(value, label="agent effort")
    if cleaned not in allowed_reasoning_efforts:
        allowed = ", ".join(sorted(allowed_reasoning_efforts))
        raise ValueError(
            f"invalid agent effort {value!r}: must be one of {{{allowed}}}"
        )
    return cleaned


def validate_agent_identifier(agent: str) -> str:
    if not is_valid_agent_identifier(agent):
        raise ValueError(
            f"invalid Harbor agent identifier {agent!r}: only audited container-isolated Harbor agents are allowed"
        )
    return agent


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


def format_kwarg(value: str | float | bool) -> str:
    match value:
        case bool():
            return "true" if value else "false"
        case _:
            return str(value)
