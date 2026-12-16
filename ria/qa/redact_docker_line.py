import json
import re
from pathlib import PurePosixPath
from typing import cast

from ria.core.dotenv import is_env_secret_filename
from ria.parse.dockerfile_flags import (
    buildkit_ws,
    buildkit_ws_set,
)
from ria.parse.dockerfile_ref import env_key_re
from ria.qa.leak_scan import (
    meets_secret_scan_len,
    min_quoted_scalar_len,
    placeholder_env_re,
    redacted_placeholder,
    unquote_scalar_literal,
)

dockerfile_env_or_arg_re = re.compile(
    r"^[ \t\x0b\x0c\r]*(ONBUILD[ \t\x0b\x0c\r]+)?(ENV|ARG)(?:[ \t\x0b\x0c\r]+(.*))?$",
    re.IGNORECASE,
)

dockerfile_legacy_env_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)[ \t\x0b\x0c\r]+(.+)$")

unicode_escape_len = 6

surrogate_pair_escape_len = 12

copy_or_add_opcodes = frozenset({"COPY", "ADD"})

hex_chars = frozenset("0123456789abcdefABCDEF")

utf16_high_surrogate_end = 0xDBFF

utf16_high_surrogate_start = 0xD800


def is_escaped_char_at(
    ch: str,
    escape_char: str,
    idx: int,
    length: int,
) -> bool:
    return ch == escape_char and idx + 1 < length


def unescape_legacy_dockerfile_value(raw: str, *, escape_char: str) -> str:
    out: list[str] = []
    idx = 0
    n = len(raw)
    while idx < n:
        ch = raw[idx]
        if is_escaped_char_at(
            ch,
            escape_char,
            idx,
            n,
        ):
            out.append(raw[idx + 1])
            idx += 2
            continue
        out.append(ch)
        idx += 1
    return "".join(out)


def is_redactable_env_value(key: str, val: str) -> bool:
    return (
        key != "PATH"
        and bool(val)
        and placeholder_env_re.fullmatch(val.strip()) is None
    )


def split_first_raw_word(body: str) -> str:
    idx = 0
    n = len(body)
    while idx < n and body[idx] not in buildkit_ws_set:
        idx += 1
    return body[:idx]


def is_new_decoded_variant(decoded: str | None, variants: list[str]) -> bool:
    return decoded is not None and decoded not in variants


def is_hex_quad(hex4: str) -> bool:
    return all(ch in hex_chars for ch in hex4)


def has_low_surrogate_pair_at(
    hex4: str,
    inner: str,
    idx: int,
    length: int,
) -> bool:
    return (
        utf16_high_surrogate_start <= int(hex4, 16) <= utf16_high_surrogate_end
        and idx + surrogate_pair_escape_len <= length
        and inner[idx + unicode_escape_len : idx + unicode_escape_len + 2] == "\\u"
        and is_hex_quad(
            inner[idx + unicode_escape_len + 2 : idx + surrogate_pair_escape_len]
        )
    )


def has_unicode_escape_at(
    nxt: str,
    idx: int,
    length: int,
) -> bool:
    return nxt == "u" and idx + unicode_escape_len <= length


def decode_double_quoted_escapes(inner: str) -> str:
    simple_map = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "b": "\b",
        "f": "\f",
        '"': '"',
        "\\": "\\",
        "/": "/",
        "$": "$",
    }
    out: list[str] = []
    idx = 0
    n = len(inner)
    while idx < n:
        ch = inner[idx]
        if is_escaped_char_at(
            ch,
            "\\",
            idx,
            n,
        ):
            nxt = inner[idx + 1]
            mapped = simple_map.get(nxt)
            if mapped is not None:
                out.append(mapped)
                idx += 2
                continue
            if has_unicode_escape_at(
                nxt,
                idx,
                n,
            ):
                hex4 = inner[idx + 2 : idx + unicode_escape_len]
                if is_hex_quad(hex4):
                    chunk_len = unicode_escape_len
                    if has_low_surrogate_pair_at(
                        hex4,
                        inner,
                        idx,
                        n,
                    ):
                        chunk_len = surrogate_pair_escape_len
                    try:
                        decoded = cast(
                            object, json.loads('"' + inner[idx : idx + chunk_len] + '"')
                        )
                    except json.JSONDecodeError:
                        decoded = None
                    if isinstance(decoded, str):
                        out.append(decoded)
                        idx += chunk_len
                        continue
        out.append(ch)
        idx += 1
    return "".join(out)


def is_double_quoted_str(text: str) -> bool:
    return len(text) >= min_quoted_scalar_len and text[0] == '"' and text[-1] == '"'


def decode_dockerfile_secret_variants(val: str, raw_rhs: str) -> list[str]:
    variants = [val]
    stripped = raw_rhs.strip()
    if is_double_quoted_str(stripped):
        decoded: str | None = None
        try:
            parsed = cast(object, json.loads(stripped))
            if isinstance(parsed, str):
                decoded = parsed
        except json.JSONDecodeError:
            decoded = decode_double_quoted_escapes(stripped[1:-1])
        if is_new_decoded_variant(decoded, variants):
            assert decoded is not None
            variants.append(decoded)
    return variants


def record_unparseable_dockerfile_secrets(
    body: str,
    *,
    label: str,
    redacted: list[tuple[str, str]],
) -> None:
    cleaned = body.strip()
    if meets_secret_scan_len(cleaned):
        redacted.append((label, cleaned))
    for frag in cleaned.split():
        if "=" in frag:
            key_part, rhs = frag.split("=", 1)
            val_label = f"{label}.{key_part}" if key_part else label
            if meets_secret_scan_len(rhs):
                redacted.append((val_label, rhs))
            stripped = rhs.strip("'\"")
            if is_distinct_scannable_secret(stripped, rhs):
                redacted.append((val_label, stripped))
        else:
            if meets_secret_scan_len(frag):
                redacted.append((label, frag))
            stripped = frag.strip("'\"")
            if is_distinct_scannable_secret(stripped, frag):
                redacted.append((label, stripped))
    legacy = dockerfile_legacy_env_re.match(cleaned)
    if legacy is not None:
        key_part, rhs = legacy.groups()
        if meets_secret_scan_len(rhs):
            redacted.append((f"{label}.{key_part}", rhs))
        stripped = rhs.strip("'\"")
        if is_distinct_scannable_secret(stripped, rhs):
            redacted.append((f"{label}.{key_part}", stripped))


def is_nonempty_tokens(tokens: list[tuple[str, str]] | None) -> bool:
    return tokens is not None and bool(tokens)


def is_double_escape_target(nxt: str, escape_char: str) -> bool:
    return nxt in {'"', escape_char, "$"}


def tokenize_dockerfile_words(
    body: str, *, escape_char: str
) -> list[tuple[str, str]] | None:
    tokens: list[tuple[str, str]] = []
    n = len(body)
    idx = 0
    while idx < n:
        while idx < n and body[idx] in buildkit_ws_set:
            idx += 1
        if idx >= n:
            break
        start = idx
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
                if is_escaped_char_at(
                    ch,
                    escape_char,
                    idx,
                    n,
                ):
                    nxt = body[idx + 1]
                    if is_double_escape_target(nxt, escape_char):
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
        tokens.append(("".join(chars), body[start:idx]))
    return tokens


def is_ignored_copy_token(tok: str) -> bool:
    return not tok or tok.startswith("--")


def is_non_copy_or_empty(opcode: str, rest: str) -> bool:
    return opcode not in copy_or_add_opcodes or not rest


def redact_dockerfile_env_or_arg_line(
    logical_line: str,
    *,
    escape_char: str,
    rel_label: str,
    redacted: list[tuple[str, str]],
) -> tuple[str, bool]:
    match = dockerfile_env_or_arg_re.match(logical_line)
    if match is None:
        return logical_line, False
    prefix = "ONBUILD " if match.group(1) else ""
    opcode = match.group(2).upper()
    body = (match.group(3) or "").strip(buildkit_ws)
    if not body:
        return f"# {redacted_placeholder}", True

    if opcode == "ARG":
        tokens = tokenize_dockerfile_words(body, escape_char=escape_char)
        if not is_nonempty_tokens(tokens):
            record_unparseable_dockerfile_secrets(
                body,
                label=f"{rel_label}.ARG",
                redacted=redacted,
            )
            return f"# {redacted_placeholder}", True
        assert tokens is not None
        changed = False
        rendered: list[str] = []
        for tok, raw_tok in tokens:
            if "=" not in tok:
                if not env_key_re.fullmatch(tok):
                    record_unparseable_dockerfile_secrets(
                        body,
                        label=f"{rel_label}.ARG",
                        redacted=redacted,
                    )
                    return f"# {redacted_placeholder}", True
                rendered.append(tok)
                continue
            key, val = tok.split("=", 1)
            _, _, raw_rhs = raw_tok.partition("=")
            if not env_key_re.fullmatch(key):
                record_unparseable_dockerfile_secrets(
                    body,
                    label=f"{rel_label}.ARG",
                    redacted=redacted,
                )
                return f"# {redacted_placeholder}", True
            if is_redactable_arg_value(val):
                for candidate in decode_dockerfile_secret_variants(val, raw_rhs):
                    if meets_secret_scan_len(candidate):
                        redacted.append((f"{rel_label}.ARG.{key}", candidate))
                rendered.append(f'{key}="{redacted_placeholder}"')
                changed = True
            else:
                rendered.append(f"{key}={json.dumps(val)}")
        if changed:
            return f"{prefix}ARG " + " ".join(rendered), True
        return logical_line, False

    first_word = split_first_raw_word(body)
    if "=" in first_word:
        tokens = tokenize_dockerfile_words(body, escape_char=escape_char)
        if not is_nonempty_tokens(tokens):
            record_unparseable_dockerfile_secrets(
                body,
                label=f"{rel_label}.ENV",
                redacted=redacted,
            )
            return f"# {redacted_placeholder}", True
        assert tokens is not None
        changed = False
        rendered = []
        for tok, raw_tok in tokens:
            if "=" not in tok:
                record_unparseable_dockerfile_secrets(
                    body,
                    label=f"{rel_label}.ENV",
                    redacted=redacted,
                )
                return f"# {redacted_placeholder}", True
            key, val = tok.split("=", 1)
            _, _, raw_rhs = raw_tok.partition("=")
            if not env_key_re.fullmatch(key):
                record_unparseable_dockerfile_secrets(
                    body,
                    label=f"{rel_label}.ENV",
                    redacted=redacted,
                )
                return f"# {redacted_placeholder}", True
            if is_redactable_env_value(key, val):
                for candidate in decode_dockerfile_secret_variants(val, raw_rhs):
                    if meets_secret_scan_len(candidate):
                        redacted.append((f"{rel_label}.ENV.{key}", candidate))
                rendered.append(f'{key}="{redacted_placeholder}"')
                changed = True
            else:
                rendered.append(f"{key}={json.dumps(val)}")
        if changed:
            return f"{prefix}ENV " + " ".join(rendered), True
        return logical_line, False

    legacy = dockerfile_legacy_env_re.match(body)
    if legacy is None:
        record_unparseable_dockerfile_secrets(
            body,
            label=f"{rel_label}.ENV",
            redacted=redacted,
        )
        return f"# {redacted_placeholder}", True
    key, raw_val = legacy.groups()
    val = unquote_scalar_literal(raw_val)
    unescaped = unescape_legacy_dockerfile_value(raw_val, escape_char=escape_char)
    if is_redactable_env_value(key, val):
        for candidate in (val, raw_val, unescaped):
            if meets_secret_scan_len(candidate):
                redacted.append((f"{rel_label}.ENV.{key}", candidate))
        return f'{prefix}ENV {key}="{redacted_placeholder}"', True
    return logical_line, False


def is_redactable_arg_value(val: str) -> bool:
    return bool(val) and placeholder_env_re.fullmatch(val.strip()) is None


def is_dotenv_copy_line(line: str) -> bool:
    stripped = line.lstrip(buildkit_ws)
    parts = stripped.split(None, 1)
    if not parts:
        return False
    opcode = parts[0].upper()
    rest = parts[1].lstrip(buildkit_ws) if len(parts) > 1 else ""
    if opcode == "ONBUILD":
        sub = rest.split(None, 1)
        if not sub:
            return False
        opcode = sub[0].upper()
        rest = sub[1].lstrip(buildkit_ws) if len(sub) > 1 else ""
    if is_non_copy_or_empty(opcode, rest):
        return False
    raw_tokens: list[str] = []
    body = rest
    while body.startswith("--"):
        flag_parts = body.split(None, 1)
        body = flag_parts[1].lstrip(buildkit_ws) if len(flag_parts) > 1 else ""
    if body.startswith("["):
        try:
            parsed = cast(object, json.loads(body))
        except json.JSONDecodeError, RecursionError:
            parsed = None
        if isinstance(parsed, list):
            for item in cast(list[object], parsed):
                if isinstance(item, str):
                    raw_tokens.append(item)
        else:
            raw_tokens.extend(
                tok.strip("[]\",'") for tok in body.replace(",", " ").split()
            )
    else:
        raw_tokens.extend(tok.strip("[]\",'") for tok in body.split())
    for tok in raw_tokens:
        if is_ignored_copy_token(tok):
            continue
        if any(is_env_secret_filename(part) for part in PurePosixPath(tok).parts):
            return True
    return False


def is_distinct_scannable_secret(candidate: str, original: str) -> bool:
    return candidate != original and meets_secret_scan_len(candidate)
