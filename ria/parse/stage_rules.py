import math
import re
from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import PurePosixPath
from typing import cast

from ria.parse.network import has_control_chars

default_agent_user = "agent"

default_verifier_user = "root"

default_agent_workdir = "/home/agent"

default_verifier_workdir = "/verifier"

default_stage_timeout_sec = 1800.0

default_submission_max_depth = 16

default_submission_max_files = 1000

default_submission_max_bytes = 10 * 1024 * 1024

sidecar_artifact_root = PurePosixPath("/sidecar")

reserved_metadata_keys = frozenset({"task_id", "harbor", "ria"})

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

posix_account_re = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,31}")

sidecar_name_re = re.compile(r"[a-z][a-z0-9-]{0,62}")

ascii_digits_re = re.compile(r"[0-9]+")


def is_invalid_sidecar_name(name: str) -> bool:
    return (
        not sidecar_name_re.fullmatch(name)
        or name == "main"
        or name.startswith("harbor-")
    )


def paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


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


def is_root_token(token: str) -> bool:
    return token.lower() == "root"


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


def is_invalid_user_text(user: str) -> bool:
    return (
        not user
        or user != user.strip()
        or has_control_chars(user)
        or any(ch.isspace() for ch in user)
    )


def is_disallowed_int_uid(user: int, *, allow_root: bool) -> bool:
    return user < 0 or (not allow_root and user == 0)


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


def is_blocked_system_user(user: str) -> bool:
    return user.lower() in blocked_system_users


def is_numeric_or_colon_user(user: str) -> bool:
    return ":" in user or bool(ascii_digits_re.fullmatch(user))


def validate_sidecar_name(name: str) -> str:
    if is_invalid_sidecar_name(name):
        raise ValueError(
            f"invalid sidecar service name {name!r}: must match {sidecar_name_re.pattern}, not 'main' or 'harbor-*'"
        )
    return name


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
