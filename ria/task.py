import hashlib
import json
import random
import secrets
from pathlib import Path
from typing import ClassVar, Self, cast, final, override

from pydantic import BaseModel, ConfigDict, PrivateAttr

from ria.axis import axis
from ria.generator import generate_tasks, generator
from ria.harbor import harbor

seed_bits = 64
derived_seed_bytes = 4
config_json_indent = 2
config_envelope_keys = frozenset({"seed", "config"})


class phase(axis):
    """Runtime phase passed to `task.setup`."""

    agent = ...
    verifier = ...


@final
class rng_holder:
    """Lazy per-task RNG container ignored by model equality."""

    __slots__ = ("rng", "seed")

    def __init__(self) -> None:
        self.seed: int | None = None
        self.rng: random.Random | None = None

    def bind(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def ensure(self) -> tuple[int, random.Random]:
        if self.seed is None or self.rng is None:
            seed = secrets.randbits(seed_bits)
            rng = random.Random(seed)
            self.seed = seed
            self.rng = rng
            return seed, rng
        return self.seed, self.rng

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other, rng_holder)


class task(BaseModel):
    """Base class for a typed ria task template."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    _rng: rng_holder = PrivateAttr(default_factory=rng_holder)

    @classmethod
    def field_names(cls) -> set[str]:
        """Return all declared Pydantic field names on this task template."""
        return set(cls.model_fields)

    @classmethod
    def axis_fields(cls) -> list[tuple[str, type[axis]]]:
        """Return declared `(field_name, axis_type)` pairs in field declaration order."""
        return [
            (name, field.annotation)
            for name, field in cls.model_fields.items()
            if isinstance(field.annotation, type) and issubclass(field.annotation, axis)
        ]

    @property
    def id(self) -> str:
        """Deterministic task id built from axis field values in declaration order."""
        fields = self.axis_fields()
        if not fields:
            return type(self).__name__.replace("_", "-")
        return "-".join(
            str(cast(axis, getattr(self, name))).replace("_", "-") for name, _ in fields
        )

    def bind_seed(self, seed: int) -> Self:
        """Bind a deterministic RNG seed to this task instance."""
        self._rng.bind(seed)
        return self

    @property
    def rng(self) -> random.Random:
        """Per-instance deterministic RNG seeded from `{task.id}.json`."""
        return self._rng.ensure()[1]

    def seed_for(self, tag: str = "") -> int:
        """Derive a deterministic uint32 seed for external RNGs (numpy, torch, jax)."""
        seed = self._rng.ensure()[0]
        digest = hashlib.sha256(f"{seed}:{self.id}:{tag}".encode()).digest()
        return int.from_bytes(digest[:derived_seed_bytes], "big")

    def instruction(self) -> str:
        raise NotImplementedError(
            f"{type(self).__name__}.instruction() must be implemented"
        )

    def hints(self) -> str | None:
        return None

    def qa(self) -> str | None:
        return None

    def build(self) -> harbor:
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

    def dump_config(self, *, seed: int | None = None) -> str:
        """Serialize `{seed, config}` envelope (excluding computed fields) to JSON."""
        if seed is not None:
            _ = self.bind_seed(seed)
        actual_seed = self._rng.ensure()[0]
        computed = set(type(self).model_computed_fields)
        config = self.model_dump(mode="json", exclude=computed)
        return json.dumps(
            {"seed": actual_seed, "config": config}, indent=config_json_indent
        )

    @classmethod
    def load_config(cls, source: str | Path) -> Self:
        """Validate a `{task.id}.json` envelope or file path back into this task class."""
        raw = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
        parsed = cast(object, json.loads(raw))
        if not isinstance(parsed, dict):
            raise TypeError(
                "task config JSON must be an object with 'seed' and 'config'"
            )
        payload = cast(dict[str, object], parsed)
        if frozenset(payload) != config_envelope_keys:
            raise ValueError(
                "task config JSON must contain exactly 'seed' and 'config'"
            )
        match payload["seed"]:
            case bool():
                raise TypeError("task config 'seed' must be an integer")
            case int() as seed:
                return cls.model_validate(payload["config"]).bind_seed(seed)
            case _:
                raise TypeError("task config 'seed' must be an integer")
