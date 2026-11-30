from collections import Counter
from collections.abc import Sequence
from itertools import product
from typing import ClassVar, Protocol, Self, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from ria.axis import axis


class task_template(Protocol):
    @classmethod
    def axis_fields(cls) -> list[tuple[str, type[axis]]]: ...

    @classmethod
    def field_names(cls) -> set[str]: ...

    @classmethod
    def model_validate(cls, obj: object) -> Self: ...

    @property
    def id(self) -> str: ...


class pruner[T: task_template](Protocol):
    def __call__(self, tasks: list[T]) -> Sequence[T]: ...


def clean_error(err: ValidationError) -> str:
    reasons: list[str] = []
    for item in err.errors():
        msg = item["msg"]
        for prefix in ("Value error, ", "Assertion failed, "):
            if msg.startswith(prefix):
                msg = msg.removeprefix(prefix)
                break
        if msg not in reasons:
            reasons.append(msg)
    return "; ".join(reasons)


class generator[T](BaseModel):
    """Result of enumerating, validating, and pruning a task template."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    template: str
    total: int
    valid: list[T]
    invalid: dict[str, int]
    tasks: list[T]
    pruned: int

    def stats(self) -> str:
        invalid_count = sum(self.invalid.values())
        header = f"{self.template}: {self.total} total -> {len(self.valid)} valid, {invalid_count} invalid, {self.pruned} pruned -> {len(self.tasks)} tasks"
        if not self.invalid:
            return header
        lines = [header, "invalid:"]
        for reason, count in self.invalid.items():
            lines.append(f"  {count}x {reason}")
        return "\n".join(lines)


def generate_tasks[T: task_template](
    cls: type[T],
    *,
    prune: bool = True,
    **knobs: object,
) -> generator[T]:
    axis_fields = cls.axis_fields()
    axis_names = {name for name, _ in axis_fields}
    declared = cls.field_names()

    unknown = sorted(set(knobs) - declared)
    if unknown:
        raise ValueError(f"unknown knob(s) for {cls.__name__}: {', '.join(unknown)}")

    overlap = sorted(set(knobs) & axis_names)
    if overlap:
        raise ValueError(
            f"cannot pass axis field(s) as knobs for {cls.__name__}: {', '.join(overlap)}"
        )

    domains: list[list[axis]] = []
    for name, axis_type in axis_fields:
        members = list(axis_type)
        if not members:
            raise ValueError(
                f"axis {axis_type.__name__} on {cls.__name__}.{name} has no members"
            )
        domains.append(members)

    names = [name for name, _ in axis_fields]
    valid: list[T] = []
    counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    total = 0

    for values in product(*domains):
        total += 1
        payload: dict[str, object] = {**knobs, **dict(zip(names, values, strict=True))}
        try:
            item = cls.model_validate(payload)
        except ValidationError as err:
            counts[clean_error(err)] += 1
            continue
        if item.id in seen_ids:
            raise ValueError(f"duplicate task id {item.id!r} in {cls.__name__}")
        seen_ids.add(item.id)
        valid.append(item)

    sorted_invalid = dict(sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])))
    prune_fn = cast(pruner[T] | None, getattr(cls, "prune", None)) if prune else None
    tasks = list(prune_fn(list(valid))) if prune_fn is not None else list(valid)

    pruned_ids: set[str] = set()
    for item in tasks:
        if item.id in pruned_ids:
            raise ValueError(
                f"duplicate task id {item.id!r} after {cls.__name__}.prune()"
            )
        pruned_ids.add(item.id)

    return generator(
        template=cls.__name__,
        total=total,
        valid=valid,
        invalid=sorted_invalid,
        tasks=tasks,
        pruned=len(valid) - len(tasks),
    )
