import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

sha256_prefix = "@sha256:"
sha256_digest_re = re.compile(r"[0-9a-f]{64}")
min_port = 1
max_port = 65_535
copy_from_flag_prefix = "--from="
dockerfile_as_min_tokens = 3


def is_clean_token(value: str) -> bool:
    return bool(value.strip()) and not any(ch.isspace() for ch in value)


def is_digest_pinned_ref(ref: str) -> bool:
    _, sep, digest = ref.partition(sha256_prefix)
    return bool(sep and sha256_digest_re.fullmatch(digest))


def logical_dockerfile_lines(text: str) -> list[str]:
    logical: list[str] = []
    pending = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not pending and (not stripped or stripped.startswith("#")):
            continue
        if pending and stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        logical.append((pending + stripped).strip())
        pending = ""
    if pending.strip():
        logical.append(pending.strip())
    return logical


def dockerfile_unpinned_refs(path: Path) -> tuple[str, ...]:
    """Return unpinned external image refs from `FROM` and `COPY --from=` lines."""
    stages: set[str] = set()
    unpinned: list[str] = []
    for line in logical_dockerfile_lines(path.read_text(encoding="utf-8")):
        tokens = line.split()
        if not tokens:
            continue
        match tokens[0].upper():
            case "FROM":
                args = [tok for tok in tokens[1:] if not tok.startswith("--")]
                if not args:
                    continue
                ref = args[0]
                if (
                    ref.lower() != "scratch"
                    and ref.lower() not in stages
                    and not is_digest_pinned_ref(ref)
                ):
                    unpinned.append(ref)
                if len(args) >= dockerfile_as_min_tokens and args[1].upper() == "AS":
                    stages.add(args[2].lower())
            case "COPY":
                for tok in tokens[1:]:
                    if not tok.startswith("--"):
                        break
                    if not tok.lower().startswith(copy_from_flag_prefix):
                        continue
                    source = tok[len(copy_from_flag_prefix) :]
                    if (
                        source
                        and not source.isdigit()
                        and source.lower() not in stages
                        and not is_digest_pinned_ref(source)
                    ):
                        unpinned.append(source)
            case _:
                pass
    return tuple(unpinned)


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
        """True if every external image ref uses an immutable `@sha256:<64-hex>` digest."""
        if self.base is not None:
            return is_digest_pinned_ref(self.base)
        assert self.dockerfile is not None
        if not self.dockerfile.is_file():
            return False
        return not dockerfile_unpinned_refs(self.dockerfile)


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
