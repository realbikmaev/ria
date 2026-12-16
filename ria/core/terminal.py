import unicodedata

max_misbehavior_chars = 512

unsafe_diagnostic_categories = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})

bmp_escape_limit = 0x10000

byte_escape_limit = 0x100


def exceeds_max_chars(escaped: str, max_chars: int | None) -> bool:
    return max_chars is not None and len(escaped) > max_chars


def is_safe_diagnostic_char(ch: str) -> bool:
    return unicodedata.category(ch) not in unsafe_diagnostic_categories


def escape_diagnostic_char(ch: str) -> str:
    match ch:
        case "\n":
            return "\\n"
        case "\r":
            return "\\r"
        case "\t":
            return "\\t"
        case _:
            if is_safe_diagnostic_char(ch):
                return ch
            code = ord(ch)
            if code < byte_escape_limit:
                return f"\\x{code:02x}"
            if code < bmp_escape_limit:
                return f"\\u{code:04x}"
            return f"\\U{code:08x}"


def sanitize_utf8_text(text: str) -> str:
    return text.encode("utf-8", errors="surrogateescape").decode(
        "utf-8", errors="replace"
    )


def sanitize_terminal_text(text: str, *, max_chars: int | None = None) -> str:
    repaired = sanitize_utf8_text(text)
    escaped = "".join(escape_diagnostic_char(ch) for ch in repaired)
    if exceeds_max_chars(escaped, max_chars):
        assert max_chars is not None
        return f"{escaped[: max(0, max_chars - 3)]}..."
    return escaped


def sanitize_diagnostic_text(text: str) -> str:
    return sanitize_terminal_text(text, max_chars=max_misbehavior_chars)


def has_unsafe_terminal_chars(text: str) -> bool:
    return any(unicodedata.category(ch) in unsafe_diagnostic_categories for ch in text)
