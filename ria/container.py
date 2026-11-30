from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass(frozen=True)
class image_step:
    """Single immutable Dockerfile layer operation."""

    kind: Literal["apt", "env", "run", "copy"]
    args: tuple[str, ...]


@dataclass(frozen=True)
class image:
    """Immutable Dockerfile DSL or raw Dockerfile reference."""

    base: str | None = None
    dockerfile: Path | None = None
    steps: tuple[image_step, ...] = ()

    def __post_init__(self) -> None:
        if (self.base is None) == (self.dockerfile is None):
            raise ValueError("image requires exactly one of 'base' or 'dockerfile'")
        if self.dockerfile is not None and self.steps:
            raise ValueError("cannot layer steps onto image.from_dockerfile()")
        if self.base is not None and (
            not self.base.strip() or any(ch.isspace() for ch in self.base)
        ):
            raise ValueError(f"invalid base image ref: {self.base!r}")

    @classmethod
    def from_base(cls, ref: str) -> Self:
        return cls(base=ref)

    @classmethod
    def from_dockerfile(cls, path: str | Path) -> Self:
        return cls(dockerfile=Path(path))

    def append_steps(self, *new_steps: image_step) -> Self:
        if self.dockerfile is not None:
            raise ValueError("cannot layer steps onto image.from_dockerfile()")
        return replace(self, steps=(*self.steps, *new_steps))

    def apt(self, *packages: str) -> Self:
        if not packages:
            raise ValueError("image.apt() requires at least one package")
        cleaned: list[str] = []
        for pkg in packages:
            if not pkg.strip() or any(ch.isspace() for ch in pkg):
                raise ValueError(f"invalid apt package name: {pkg!r}")
            cleaned.append(pkg)
        return self.append_steps(image_step(kind="apt", args=tuple(cleaned)))

    def env(self, **vars: str) -> Self:
        if not vars:
            raise ValueError("image.env() requires at least one variable")
        new_steps = tuple(
            image_step(kind="env", args=(key, value)) for key, value in vars.items()
        )
        return self.append_steps(*new_steps)

    def run(self, *commands: str) -> Self:
        if not commands:
            raise ValueError("image.run() requires at least one command")
        new_steps: list[image_step] = []
        for cmd in commands:
            if not cmd.strip():
                raise ValueError("image.run() command must be non-empty")
            new_steps.append(image_step(kind="run", args=(cmd,)))
        return self.append_steps(*new_steps)

    def copy(self, src: str | Path, dst: str) -> Self:
        src_str = str(src)
        if not src_str.strip() or not dst.strip():
            raise ValueError("image.copy() requires non-empty src and dst")
        return self.append_steps(image_step(kind="copy", args=(src_str, dst)))

    @property
    def is_pinned(self) -> bool:
        """True if image uses a digest, explicit non-latest tag, or raw Dockerfile."""
        if self.dockerfile is not None:
            return True
        assert self.base is not None
        if "@sha256:" in self.base:
            _, digest = self.base.split("@sha256:", 1)
            return bool(digest)
        last_slash = self.base.rfind("/")
        last_colon = self.base.rfind(":")
        if last_colon <= last_slash:
            return False
        tag = self.base[last_colon + 1 :]
        return bool(tag) and tag.lower() != "latest"


class container(BaseModel):
    """Container image, uv venv directory, resources, and sidecar runtime config."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    image: image
    venv: Path | None = None
    cpus: int | float | None = None
    gpus: int | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpu_types: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    ports: list[int] = Field(default_factory=list)
    command: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_resources(self) -> Self:
        if self.cpus is not None and self.cpus <= 0:
            raise ValueError(f"cpus must be > 0, got {self.cpus}")
        if self.gpus is not None and self.gpus < 0:
            raise ValueError(f"gpus must be >= 0, got {self.gpus}")
        if self.memory_mb is not None and self.memory_mb <= 0:
            raise ValueError(f"memory_mb must be > 0, got {self.memory_mb}")
        if self.storage_mb is not None and self.storage_mb <= 0:
            raise ValueError(f"storage_mb must be > 0, got {self.storage_mb}")
        if self.gpu_types and (self.gpus is None or self.gpus <= 0):
            raise ValueError("gpu_types requires gpus > 0")
        for port in self.ports:
            if not 1 <= port <= 65535:
                raise ValueError(f"port must be in 1..65535, got {port}")
        return self
