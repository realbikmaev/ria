import json
import math
from dataclasses import (
    dataclass,
    replace,
)
from pathlib import Path
from typing import (
    ClassVar,
    Literal,
    Protocol,
    Self,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    model_validator,
)

from ria.parse.agent_lock import (
    agent_name,
    agent_stage_name,
    has_native_agent_binaries,
)
from ria.parse.dockerfile_check import (
    dockerfile_unpinned_refs,
    dockerfile_unpinned_refs_text,
)
from ria.parse.dockerfile_ref import (
    has_control_chars,
    validate_env_key,
)

min_port = 1

max_port = 65_535

harbor_gost_port = 12_345

env_step_arity = 2

copy_step_arity = 2

run_step_arity = 1


class resource_spec(Protocol):
    @property
    def cpus(self) -> int | float | None: ...

    @property
    def gpus(self) -> int | None: ...

    @property
    def memory_mb(self) -> int | None: ...

    @property
    def gpu_types(self) -> list[str]: ...

    @property
    def env(self) -> dict[str, str]: ...


@dataclass(frozen=True, slots=True)
class image_step:
    """Single immutable Dockerfile layer operation."""

    kind: Literal["apt", "env", "run", "copy"]
    args: tuple[str, ...]

    def __post_init__(self) -> None:
        match self.kind:
            case "apt":
                if not self.args:
                    raise ValueError("image.apt() requires at least one package")
                for pkg in self.args:
                    if is_invalid_apt_pkg(pkg):
                        raise ValueError(f"invalid apt package name: {pkg!r}")
            case "env":
                if not has_arity(self.args, env_step_arity):
                    raise ValueError("image.env() step requires (key, value)")
                _ = validate_env_key(self.args[0], label="image env var")
            case "run":
                if is_invalid_run_args(self.args):
                    raise ValueError("image.run() command must be non-empty")
                if has_run_line_break_or_nul(self.args[0]):
                    raise ValueError(
                        "image.run() command must be a single line without newlines"
                    )
                if self.args[0].rstrip(" \t\r").endswith("\\"):
                    raise ValueError(
                        "image.run() command cannot end with a trailing backslash continuation"
                    )
            case "copy":
                if not has_arity(self.args, copy_step_arity):
                    raise ValueError("image.copy() step requires (src, dst)")
                src_str, dst_str = self.args
                if is_invalid_copy_pair(src_str, dst_str):
                    raise ValueError(
                        f"image.copy() requires clean non-empty src and dst, got {(src_str, dst_str)!r}"
                    )


@dataclass(frozen=True, slots=True)
class image:
    """Immutable Dockerfile DSL or raw Dockerfile reference."""

    base: str | None = None
    dockerfile: Path | None = None
    steps: tuple[image_step, ...] = ()
    agents: tuple[agent_name, ...] = ()

    def __post_init__(self) -> None:
        if has_both_or_neither_source(self):
            raise ValueError("image requires exactly one of 'base' or 'dockerfile'")
        if has_layers_on_dockerfile(self):
            raise ValueError(
                "cannot layer steps or agents onto image.from_dockerfile()"
            )
        if has_invalid_base_ref(self.base):
            raise ValueError(f"invalid base image ref: {self.base!r}")
        if has_duplicate_agents(self.agents):
            raise ValueError(f"duplicate agent builder on image: {self.agents!r}")

    @classmethod
    def from_base(cls, ref: str) -> Self:
        return cls(base=ref)

    @classmethod
    def from_dockerfile(cls, path: str | Path) -> Self:
        return cls(dockerfile=Path(path))

    def append_steps(self, *new_steps: image_step) -> Self:
        return replace(self, steps=(*self.steps, *new_steps))

    def apt(self, *packages: str) -> Self:
        if not packages:
            raise ValueError("image.apt() requires at least one package")
        for pkg in packages:
            if not is_clean_token(pkg):
                raise ValueError(f"invalid apt package name: {pkg!r}")
        return self.append_steps(image_step(kind="apt", args=packages))

    def env(self, **vars: str) -> Self:
        if not vars:
            raise ValueError("image.env() requires at least one variable")
        return self.append_steps(
            *(image_step(kind="env", args=(key, value)) for key, value in vars.items())
        )

    def run(self, *commands: str) -> Self:
        if not commands:
            raise ValueError("image.run() requires at least one command")
        for cmd in commands:
            if not cmd.strip():
                raise ValueError("image.run() command must be non-empty")
        return self.append_steps(
            *(image_step(kind="run", args=(cmd,)) for cmd in commands)
        )

    def copy(
        self,
        src: str | Path,
        dst: str,
    ) -> Self:
        src_str = str(src)
        if has_empty_copy_endpoint(src_str, dst):
            raise ValueError("image.copy() requires non-empty src and dst")
        return self.append_steps(image_step(kind="copy", args=(src_str, dst)))

    def append_agent(self, name: agent_name) -> Self:
        dockerfile = self.dockerfile
        if dockerfile is not None:
            raise ValueError("cannot layer agent builders onto image.from_dockerfile()")
        if name in self.agents:
            raise ValueError(f"agent builder {name!r} already added to image")
        return replace(self, agents=(*self.agents, name))

    def claude_code(self) -> Self:
        return self.append_agent(agent_name.claude_code)

    def codex(self) -> Self:
        return self.append_agent(agent_name.codex)

    def antigravity(self) -> Self:
        return self.append_agent(agent_name.antigravity_cli)

    def terminus_2(self) -> Self:
        return self.append_agent(agent_name.terminus_2)

    def unpinned_refs(self) -> tuple[str, ...]:
        """Return unpinned external image refs across base, steps, and raw Dockerfiles."""
        base = self.base
        if base is not None:
            lines: list[str] = []
            if has_native_agent_binaries(self.agents):
                lines.append(f"FROM {base} AS {agent_stage_name}")
            lines.append(f"FROM {base}")
            for step in self.steps:
                match step.kind:
                    case "env":
                        lines.append(f"ENV {step.args[0]}={json.dumps(step.args[1])}")
                    case "run":
                        lines.append(f"RUN {step.args[0]}")
                    case "copy":
                        lines.append(f"COPY {json.dumps([step.args[0], step.args[1]])}")
                    case "apt":
                        pass
            return dockerfile_unpinned_refs_text("\n".join(lines) + "\n")
        assert self.dockerfile is not None
        return dockerfile_unpinned_refs(self.dockerfile)

    @property
    def is_pinned(self) -> bool:
        """True if every external image ref uses an immutable `@sha256:<64-hex>` digest."""
        if is_missing_dockerfile(self.dockerfile):
            return False
        return not self.unpinned_refs()


class container(BaseModel):
    """Container image, uv venv directory, and hardware resource config."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    image: image
    venv: Path | None = None
    cpus: int | float | None = None
    gpus: int | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpu_types: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_resources(self) -> Self:
        check_container_resources(
            self,
            storage_mb=self.storage_mb,
            env_label="container env var",
        )
        return self


class sidecar(BaseModel):
    """Compose sidecar service attached to a stage."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    image: image
    cpus: int | float | None = None
    gpus: int | None = None
    memory_mb: int | None = None
    gpu_types: list[str] = Field(default_factory=list)
    ports: list[StrictInt] = Field(default_factory=list)
    command: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_sidecar(self) -> Self:
        if self.image.agents:
            raise ValueError("sidecar image cannot use agent CLI builders")
        check_container_resources(self, env_label="sidecar env var")
        seen_ports: set[int] = set()
        for port in self.ports:
            if is_invalid_port(port):
                raise ValueError(f"port must be in {min_port}..{max_port}, got {port}")
            if port == harbor_gost_port:
                raise ValueError(
                    f"port {harbor_gost_port} is reserved by Harbor's egress proxy"
                )
            if port in seen_ports:
                raise ValueError(f"duplicate sidecar port: {port}")
            seen_ports.add(port)
        for token in self.command:
            if is_invalid_sidecar_command_token(token):
                raise ValueError(
                    f"sidecar command items must be non-empty without control chars, got {token!r}"
                )
        for artifact in self.artifacts:
            if is_invalid_sidecar_artifact(artifact):
                raise ValueError(
                    f"sidecar artifact must be a clean absolute path under /sidecar/<name>/: {artifact!r}"
                )
            parts = split_nonempty_slash_parts(artifact)
            if has_dot_segments(parts):
                raise ValueError(
                    f"sidecar artifact must not contain '.' or '..': {artifact!r}"
                )
        return self


def is_clean_token(value: str) -> bool:
    return (
        bool(value.strip())
        and not has_control_chars(value)
        and not any(ch.isspace() for ch in value)
    )


def is_invalid_gpu_type(gpu_type: str) -> bool:
    return not gpu_type.strip() or has_control_chars(gpu_type)


def has_gpu_types_without_gpus(spec: resource_spec) -> bool:
    return bool(spec.gpu_types) and (spec.gpus is None or spec.gpus <= 0)


def is_invalid_positive_int(value: int | None) -> bool:
    return isinstance(value, bool) or (value is not None and value <= 0)


def is_invalid_gpus(gpus: int | None) -> bool:
    return isinstance(gpus, bool) or (gpus is not None and gpus < 0)


def is_invalid_cpus(cpus: float | None) -> bool:
    return isinstance(cpus, bool) or (
        cpus is not None and (not math.isfinite(cpus) or cpus <= 0)
    )


def split_nonempty_slash_parts(path_str: str) -> list[str]:
    return [part for part in path_str.split("/") if part]


def is_missing_dockerfile(dockerfile: Path | None) -> bool:
    return dockerfile is not None and not dockerfile.is_file()


def is_invalid_sidecar_command_token(token: str) -> bool:
    return not token or has_control_chars(token)


def is_invalid_sidecar_artifact(artifact: str) -> bool:
    return (
        not artifact
        or artifact != artifact.strip()
        or has_control_chars(artifact)
        or any(ch.isspace() for ch in artifact)
        or "\\" in artifact
        or "$" in artifact
        or "//" in artifact
        or not artifact.startswith("/sidecar/")
    )


def is_invalid_run_args(args: tuple[str, ...]) -> bool:
    return len(args) != run_step_arity or not args[0].strip()


def is_invalid_port(port: int) -> bool:
    return isinstance(port, bool) or not min_port <= port <= max_port


def is_invalid_copy_pair(src_str: str, dst_str: str) -> bool:
    return (
        not src_str.strip()
        or not dst_str.strip()
        or has_control_chars(src_str)
        or has_control_chars(dst_str)
    )


def is_invalid_apt_pkg(pkg: str) -> bool:
    return not is_clean_token(pkg) or pkg.startswith("-")


def has_run_line_break_or_nul(cmd: str) -> bool:
    return "\n" in cmd or "\r" in cmd or "\x00" in cmd


def has_layers_on_dockerfile(img: image) -> bool:
    return img.dockerfile is not None and bool(img.steps or img.agents)


def has_invalid_base_ref(base: str | None) -> bool:
    return base is not None and not is_clean_token(base)


def has_empty_copy_endpoint(src_str: str, dst: str) -> bool:
    return not src_str.strip() or not dst.strip()


def has_duplicate_agents(agents: tuple[agent_name, ...]) -> bool:
    return len(set(agents)) != len(agents)


def has_dot_segments(parts: list[str]) -> bool:
    return "." in parts or ".." in parts


def has_both_or_neither_source(img: image) -> bool:
    return (img.base is None) == (img.dockerfile is None)


def has_arity(args: tuple[str, ...], expected: int) -> bool:
    return len(args) == expected


def check_container_resources(
    spec: resource_spec,
    *,
    storage_mb: int | None = None,
    env_label: str,
) -> None:
    if is_invalid_cpus(spec.cpus):
        raise ValueError(f"cpus must be > 0 and finite, got {spec.cpus}")
    if is_invalid_gpus(spec.gpus):
        raise ValueError(f"gpus must be >= 0, got {spec.gpus}")
    if is_invalid_positive_int(spec.memory_mb):
        raise ValueError(f"memory_mb must be > 0, got {spec.memory_mb}")
    if is_invalid_positive_int(storage_mb):
        raise ValueError(f"storage_mb must be > 0, got {storage_mb}")
    if has_gpu_types_without_gpus(spec):
        raise ValueError("gpu_types requires gpus > 0")
    for gpu_type in spec.gpu_types:
        if is_invalid_gpu_type(gpu_type):
            raise ValueError(
                f"gpu_types entries must be non-empty strings without control chars, got {gpu_type!r}"
            )
    for key in spec.env:
        _ = validate_env_key(key, label=env_label)
