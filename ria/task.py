from pathlib import Path
from typing import ClassVar, Self, cast

from pydantic import BaseModel, ConfigDict

from ria.axis import axis
from ria.generator import generate_tasks, generator


class phase(axis):
    """Runtime phase passed to `task.setup`."""

    agent = ...
    verifier = ...


class task(BaseModel):
    """Base class for a typed ria task template."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    @classmethod
    def field_names(cls) -> set[str]:
        """Return all declared Pydantic field names on this task template."""
        return set(cls.model_fields)

    @classmethod
    def axis_fields(cls) -> list[tuple[str, type[axis]]]:
        """Return declared `(field_name, axis_type)` pairs in field declaration order."""
        found: list[tuple[str, type[axis]]] = []
        for name, field in cls.model_fields.items():
            ann = field.annotation
            if isinstance(ann, type) and issubclass(ann, axis):
                found.append((name, ann))
        return found

    @property
    def id(self) -> str:
        """Deterministic task id built from axis field values in declaration order."""
        fields = self.axis_fields()
        if not fields:
            return type(self).__name__
        return "-".join(str(cast(axis, getattr(self, name))) for name, _ in fields)

    def instruction(self) -> str:
        raise NotImplementedError(
            f"{type(self).__name__}.instruction() must be implemented"
        )

    def hints(self) -> str | None:
        return None

    def qa(self) -> str | None:
        return None

    def build(self) -> object:
        raise NotImplementedError(f"{type(self).__name__}.build() must be implemented")

    def setup(self, phase: phase, workdir: Path) -> None:
        _ = (phase, workdir)

    def grade(self, out: Path) -> float:
        _ = out
        raise NotImplementedError(f"{type(self).__name__}.grade() must be implemented")

    @classmethod
    def generate(cls, *, prune: bool = True, **knobs: object) -> generator[Self]:
        """Enumerate all axis combinations, group invalid combos, and run optional prune."""
        return generate_tasks(cls, prune=prune, **knobs)

    def dump_config(self) -> str:
        """Serialize real model fields (excluding computed fields) to JSON."""
        computed = set(type(self).model_computed_fields)
        return self.model_dump_json(exclude=computed, indent=2)

    @classmethod
    def load_config(cls, source: str | Path) -> Self:
        """Validate a `{task.id}.json` payload or file path back into this task class."""
        raw = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
        return cls.model_validate_json(raw)
