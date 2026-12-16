import re

sha256_prefix = "@sha256:"

sha256_digest_re = re.compile(r"[0-9a-f]{64}")

env_key_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

ascii_del = 127

ascii_space = 32

oci_ref_name_re = re.compile(
    r"^(?:[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*(?::[0-9]+)?/)?[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*(?:/[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*)*(?::[A-Za-z0-9_][A-Za-z0-9._-]{0,127})?$"
)


def has_control_chars(value: str) -> bool:
    return any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in value)


def has_whitespace_or_control(value: str) -> bool:
    return has_control_chars(value) or any(ch.isspace() for ch in value)


def is_invalid_digest_parts(
    name: str,
    sep: str,
    digest: str,
) -> bool:
    return not sep or not name or not sha256_digest_re.fullmatch(digest)


def is_digest_pinned_ref(ref: str) -> bool:
    name, sep, digest = ref.partition(sha256_prefix)
    if is_invalid_digest_parts(
        name,
        sep,
        digest,
    ):
        return False
    if has_whitespace_or_control(name):
        return False
    return oci_ref_name_re.fullmatch(name) is not None


def validate_env_key(key: str, *, label: str = "env var") -> str:
    if not env_key_re.fullmatch(key):
        raise ValueError(f"invalid {label} name: {key!r}")
    return key


def is_dockerfile_name(name: str) -> bool:
    lower = name.lower()
    return (
        lower == "dockerfile"
        or lower.startswith("dockerfile.")
        or lower.endswith(".dockerfile")
    )
