from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import (
    ClassVar,
    Self,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from ria.model.container import (
    container,
    image_step,
    sidecar,
)
from ria.parse.env_policy import (
    has_only_paired_dollars,
    is_blocked_host_env_key,
    sidecar_whole_env_var_re,
    validate_agent_env_key,
    validate_stage_env_key,
)
from ria.parse.network import (
    has_control_chars,
    validate_allowed_hosts,
)
from ria.parse.stage_rules import (
    default_agent_user,
    default_agent_workdir,
    default_stage_timeout_sec,
    default_submission_max_bytes,
    default_submission_max_depth,
    default_submission_max_files,
    default_verifier_user,
    default_verifier_workdir,
    is_invalid_positive_finite_number,
    is_invalid_positive_int,
    paths_overlap,
    sidecar_artifact_root,
    validate_agent_user,
    validate_extra_toml,
    validate_harbor_metadata,
    validate_sidecar_name,
    validate_stage_user,
    validate_stage_workdir,
    verifier_workdir_overlaps_agent,
)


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


def is_outside_expected_root(
    parsed: PurePosixPath,
    expected_root: PurePosixPath,
) -> bool:
    return parsed == expected_root or not parsed.is_relative_to(expected_root)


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


def artifact_overlaps_workdirs(
    parsed: PurePosixPath,
    agent_wd_path: PurePosixPath,
    verifier_wd_path: PurePosixPath,
) -> bool:
    return paths_overlap(parsed, agent_wd_path) or paths_overlap(
        parsed, verifier_wd_path
    )
