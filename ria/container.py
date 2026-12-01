import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

sha256_prefix = "@sha256:"
sha256_digest_re = re.compile(r"[0-9a-f]{64}")
min_port = 1
max_port = 65_535


def is_clean_token(value: str) -> bool:
    return bool(value.strip()) and not any(ch.isspace() for ch in value)


@dataclass(frozen=True, slots=True)
class image_step:
    """Single immutable Dockerfile layer operation."""

    kind: Literal["apt", "env", "run", "copy"]
    args: tuple[str, ...]


@dataclass(frozen=True, slots=True)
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
        if self.base is not None and not is_clean_token(self.base):
            raise ValueError(f"invalid base image ref: {self.base!r}")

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

    def copy(self, src: str | Path, dst: str) -> Self:
        src_str = str(src)
        if not src_str.strip() or not dst.strip():
            raise ValueError("image.copy() requires non-empty src and dst")
        return self.append_steps(image_step(kind="copy", args=(src_str, dst)))

    @property
    def is_pinned(self) -> bool:
        """True if image uses an immutable `@sha256:<64-hex>` digest or raw Dockerfile."""
        if self.base is None:
            return True
        _, sep, digest = self.base.partition(sha256_prefix)
        return bool(sep and sha256_digest_re.fullmatch(digest))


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
            if not min_port <= port <= max_port:
                raise ValueError(f"port must be in {min_port}..{max_port}, got {port}")
        return self
