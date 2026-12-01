from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ria.container import container

default_agent_user = "agent"
default_verifier_user = "root"
default_agent_workdir = "/home/agent"
default_stage_timeout_sec = 1800.0
default_submission_max_depth = 16
default_submission_max_files = 1000
default_submission_max_bytes = 10 * 1024 * 1024
ascii_space = 32
ascii_del = 127

reserved_agent_workdir_exact = frozenset(
    {
        PurePosixPath("/"),
        PurePosixPath("/var"),
        PurePosixPath("/private/var"),
    }
)

reserved_agent_workdir_roots = (
    PurePosixPath("/ria"),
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


def has_control_chars(value: str) -> bool:
    return any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in value)


def validate_stage_workdir(workdir: str, *, allow_system: bool) -> str:
    if not workdir or workdir != workdir.strip() or has_control_chars(workdir):
        raise ValueError(f"stage workdir must be a clean POSIX path, got {workdir!r}")
    if not workdir.startswith("/"):
        raise ValueError(
            f"stage workdir must be an absolute POSIX path, got {workdir!r}"
        )
    raw_parts = [part for part in workdir.split("/") if part]
    if "." in raw_parts or ".." in raw_parts:
        raise ValueError(
            f"stage workdir must not contain '.' or '..' segments, got {workdir!r}"
        )

    parsed = PurePosixPath(workdir)
    if allow_system:
        return parsed.as_posix()
    if parsed in reserved_agent_workdir_exact:
        raise ValueError(f"agent workdir cannot be reserved system path: {workdir!r}")
    for root in reserved_agent_workdir_roots:
        if parsed == root or parsed.is_relative_to(root):
            raise ValueError(
                f"agent workdir cannot be under protected path {root.as_posix()!r}: {workdir!r}"
            )
    return parsed.as_posix()


def reject_root_id_token(token: str, *, label: str) -> None:
    if not token:
        raise ValueError(f"invalid agent {label}: empty")
    if token.lower() == "root":
        raise ValueError("agent stage cannot run as root")
    try:
        numeric = int(token)
    except ValueError:
        return
    if numeric <= 0:
        raise ValueError("agent stage cannot run as root or non-positive uid")


def validate_agent_user(user: str | int) -> str | int:
    match user:
        case bool():
            raise TypeError("agent user cannot be a boolean")
        case int() if user <= 0:
            raise ValueError("agent stage cannot run as root or non-positive uid")
        case int():
            return user
        case str():
            if (
                not user
                or user != user.strip()
                or has_control_chars(user)
                or any(ch.isspace() for ch in user)
            ):
                raise ValueError(f"invalid agent user: {user!r}")
            match user.split(":"):
                case [user_token]:
                    reject_root_id_token(user_token, label="user")
                case [user_token, group_token]:
                    reject_root_id_token(user_token, label="user")
                    reject_root_id_token(group_token, label="group")
                case _:
                    raise ValueError(f"invalid agent user: {user!r}")
            return user


class setup_config(BaseModel):
    """Root-phase setup timeout, allowlisted hosts, and private env."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    timeout_sec: float = default_stage_timeout_sec
    env: dict[str, str] = Field(default_factory=dict)
    hosts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_timeout(self) -> Self:
        if self.timeout_sec <= 0:
            raise ValueError(f"setup timeout_sec must be > 0, got {self.timeout_sec}")
        return self


class stage(BaseModel):
    """Per-stage Harbor runtime config for agent or verifier."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    container: container
    timeout_sec: float = default_stage_timeout_sec
    user: str | int | None = None
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    hosts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_stage(self) -> Self:
        if self.timeout_sec <= 0:
            raise ValueError(f"stage timeout_sec must be > 0, got {self.timeout_sec}")
        if self.workdir is not None:
            _ = validate_stage_workdir(self.workdir, allow_system=True)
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
        raw = self.path.strip()
        if not raw or raw != self.path:
            raise ValueError(f"submission path must be non-empty, got {self.path!r}")
        if raw.startswith("/"):
            raise ValueError(
                f"submission path must be relative to agent workdir, got {self.path!r}"
            )
        parsed = PurePosixPath(raw)
        if not parsed.parts or parsed.parts == (".",) or ".." in parsed.parts:
            raise ValueError(f"invalid submission path: {self.path!r}")
        if self.max_depth <= 0:
            raise ValueError(f"max_depth must be > 0, got {self.max_depth}")
        if self.max_files <= 0:
            raise ValueError(f"max_files must be > 0, got {self.max_files}")
        if self.max_bytes <= 0:
            raise ValueError(f"max_bytes must be > 0, got {self.max_bytes}")
        return self


def normalize_submissions(
    entries: Sequence[str | submission],
) -> tuple[submission, ...]:
    normalized: list[submission] = []
    seen_paths: set[str] = set()
    for entry in entries:
        match entry:
            case str():
                item = submission(path=entry)
            case submission():
                item = entry
        key = PurePosixPath(item.path).as_posix()
        if key in seen_paths:
            raise ValueError(f"duplicate submission path: {item.path!r}")
        seen_paths.add(key)
        normalized.append(item)
    return tuple(normalized)


class harbor(BaseModel):
    """Harbor task specification returned by `task.build()`."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    agent: stage
    verifier: stage
    sidecar: container | None = None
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
        verifier_user = (
            self.verifier.user
            if self.verifier.user is not None
            else default_verifier_user
        )
        verifier_workdir = validate_stage_workdir(
            self.verifier.workdir or default_agent_workdir, allow_system=True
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
        object.__setattr__(self, "submissions", normalize_submissions(self.submissions))
        return self
