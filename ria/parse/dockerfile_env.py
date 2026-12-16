from pathlib import PurePosixPath

from ria.parse.dockerfile_flags import (
    buildkit_ws,
    buildkit_ws_set,
)
from ria.parse.dockerfile_lex import parse_dockerfile
from ria.parse.dockerfile_ref import env_key_re
from ria.parse.env_policy import is_blocked_agent_env_key

unsafe_dockerfile_path_prefixes = (
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/home",
    "/root",
)


legacy_env_parts_count = 2


env_or_arg_opcodes = frozenset({"ENV", "ARG"})


def is_allowed_agy_auto_update_disable(
    opcode: str,
    key: str,
    val: str,
) -> bool:
    return (
        opcode == "ENV"
        and key == "AGY_CLI_DISABLE_AUTO_UPDATE"
        and val.strip().strip('"').strip("'").lower() == "true"
    )


def is_under_unsafe_path_prefix(norm_str: str, bad: str) -> bool:
    return norm_str == bad or norm_str.startswith(f"{bad}/")


allowed_path_var_refs = frozenset({"$PATH", "${PATH}"})


def is_allowed_path_var_ref(seg: str) -> bool:
    return seg in allowed_path_var_refs


def validate_agent_dockerfile_path_value(
    raw_val: str,
    *,
    label: str,
    opcode: str,
    extra_unsafe_prefixes: tuple[str, ...] = (),
) -> None:
    cleaned = raw_val.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError(f"{label} cannot set empty PATH via {opcode}")
    blocked_prefixes = (*unsafe_dockerfile_path_prefixes, *extra_unsafe_prefixes)
    for seg in cleaned.split(":"):
        if not seg:
            raise ValueError(
                f"{label} cannot include empty PATH entry in {opcode}: {raw_val!r}"
            )
        if is_allowed_path_var_ref(seg):
            continue
        if "$" in seg:
            raise ValueError(
                f"{label} cannot include variable expansion in PATH entry in {opcode}: {seg!r}"
            )
        if not seg.startswith("/"):
            raise ValueError(
                f"{label} cannot include relative PATH entry in {opcode}: {seg!r}"
            )
        norm = PurePosixPath(seg)
        if ".." in norm.parts:
            raise ValueError(
                f"{label} cannot include '..' in PATH entry in {opcode}: {seg!r}"
            )
        norm_str = norm.as_posix()
        for bad in blocked_prefixes:
            if is_under_unsafe_path_prefix(norm_str, bad):
                raise ValueError(
                    f"{label} cannot add untrusted directory {seg!r} to PATH via {opcode}"
                )


def is_legacy_env_pair(legacy: list[str]) -> bool:
    return len(legacy) == legacy_env_parts_count


def is_key_value_env_tokens(tokens: list[str]) -> bool:
    return bool(tokens) and "=" in tokens[0]


def is_preserved_double_escape_target(nxt: str, escape_char: str) -> bool:
    return nxt in {'"', escape_char, "$"}


def is_double_quote_escape(
    ch: str,
    escape_char: str,
    idx: int,
    length: int,
) -> bool:
    return ch == escape_char and idx + 1 < length


def tokenize_dockerfile_env_words(body: str, *, escape_char: str) -> list[str] | None:
    tokens: list[str] = []
    n = len(body)
    idx = 0
    while idx < n:
        while idx < n and body[idx] in buildkit_ws_set:
            idx += 1
        if idx >= n:
            break
        chars: list[str] = []
        in_single = False
        in_double = False
        while idx < n:
            ch = body[idx]
            if in_single:
                if ch == "'":
                    in_single = False
                else:
                    chars.append(ch)
                idx += 1
                continue
            if in_double:
                if is_double_quote_escape(
                    ch,
                    escape_char,
                    idx,
                    n,
                ):
                    nxt = body[idx + 1]
                    if is_preserved_double_escape_target(nxt, escape_char):
                        chars.append(nxt)
                    else:
                        chars.append(ch)
                        chars.append(nxt)
                    idx += 2
                    continue
                if ch == '"':
                    in_double = False
                    idx += 1
                    continue
                chars.append(ch)
                idx += 1
                continue
            if ch in buildkit_ws_set:
                break
            if ch == "'":
                in_single = True
                idx += 1
                continue
            if ch == '"':
                in_double = True
                idx += 1
                continue
            if ch == escape_char:
                if idx + 1 >= n:
                    return None
                chars.append(body[idx + 1])
                idx += 2
                continue
            chars.append(ch)
            idx += 1
        if in_single or in_double:
            return None
        tokens.append("".join(chars))
    return tokens


def is_skipped_env_instruction(opcode: str, rest: str) -> bool:
    return opcode not in env_or_arg_opcodes or not rest


def validate_agent_dockerfile_env_keys(
    df_text: str,
    *,
    label: str,
    extra_unsafe_path_prefixes: tuple[str, ...] = (),
) -> None:
    parsed = parse_dockerfile(df_text)
    for entry in parsed.entries:
        if entry.kind != "instruction":
            continue
        line = entry.logical_line.lstrip(buildkit_ws)
        parts = line.split(None, 1)
        if not parts:
            continue
        opcode = parts[0].upper()
        rest = parts[1].lstrip(buildkit_ws) if len(parts) > 1 else ""
        if opcode == "ONBUILD":
            sub_parts = rest.split(None, 1)
            if not sub_parts:
                continue
            opcode = sub_parts[0].upper()
            rest = sub_parts[1].lstrip(buildkit_ws) if len(sub_parts) > 1 else ""
        if is_skipped_env_instruction(opcode, rest):
            continue
        pairs: list[tuple[str, str, bool]] = []
        if opcode == "ARG":
            tokens = tokenize_dockerfile_env_words(rest, escape_char=parsed.escape_char)
            if tokens is None:
                raise ValueError(f"{label} has unparseable ARG instruction")
            for tok in tokens:
                key, sep, val = tok.partition("=")
                pairs.append((key, val, bool(sep)))
        else:
            tokens = tokenize_dockerfile_env_words(rest, escape_char=parsed.escape_char)
            if tokens is None:
                raise ValueError(f"{label} has unparseable ENV instruction")
            if is_key_value_env_tokens(tokens):
                for tok in tokens:
                    if "=" not in tok:
                        raise ValueError(f"{label} has malformed ENV instruction")
                    key, _, val = tok.partition("=")
                    pairs.append((key, val, True))
            else:
                legacy = rest.split(None, 1)
                if is_legacy_env_pair(legacy):
                    pairs.append((legacy[0], legacy[1], True))
        for key, val, has_value in pairs:
            if not env_key_re.fullmatch(key):
                continue
            if key == "PATH":
                if has_value:
                    validate_agent_dockerfile_path_value(
                        val,
                        label=label,
                        opcode=opcode,
                        extra_unsafe_prefixes=extra_unsafe_path_prefixes,
                    )
                continue
            if is_allowed_agy_auto_update_disable(
                opcode,
                key,
                val,
            ):
                continue
            if is_blocked_agent_env_key(key):
                raise ValueError(
                    f"{label} cannot set restricted agent {opcode} key: {key!r}"
                )
