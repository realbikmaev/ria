from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Protocol, Self, cast

from pydantic import ValidationError

from ria.model.axis import axis

pydantic_error_prefixes = ("Value error, ", "Assertion failed, ")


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


@dataclass(frozen=True, slots=True)
class generator[T]:
    """Result of enumerating, validating, and pruning a task template."""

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
        lines.extend(f"  {count}x {reason}" for reason, count in self.invalid.items())
        return "\n".join(lines)


def reject_duplicate_task_ids[T: task_template](
    items: Sequence[T], *, context: str
) -> None:
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"duplicate task id {item.id!r} {context}")
        seen.add(item.id)


def apply_optional_pruner[T: task_template](
    cls: type[T],
    valid: Sequence[T],
    *,
    prune: bool,
) -> list[T]:
    prune_fn = (
        cast(
            pruner[T] | None,
            getattr(
                cls,
                "prune",
                None,
            ),
        )
        if prune
        else None
    )
    tasks = list(prune_fn(list(valid))) if prune_fn is not None else list(valid)
    reject_duplicate_task_ids(tasks, context=f"after {cls.__name__}.prune()")
    return tasks


def clean_error(err: ValidationError) -> str:
    reasons: list[str] = []
    for item in err.errors():
        msg = item["msg"]
        for prefix in pydantic_error_prefixes:
            if msg.startswith(prefix):
                msg = msg.removeprefix(prefix)
                break
        if msg not in reasons:
            reasons.append(msg)
    return "; ".join(reasons)


def expand_and_validate_grid[T: task_template](
    cls: type[T],
    axis_fields: Sequence[tuple[str, type[axis]]],
    domains: Sequence[Sequence[axis]],
    knobs: Mapping[str, object],
) -> tuple[int, list[T], dict[str, int]]:
    names = [name for name, _ in axis_fields]
    valid: list[T] = []
    counts: Counter[str] = Counter()
    total = 0
    for values in product(*domains):
        total += 1
        payload: dict[str, object] = {
            **knobs,
            **dict(
                zip(
                    names,
                    values,
                    strict=True,
                )
            ),
        }
        try:
            valid.append(cls.model_validate(payload))
        except ValidationError as err:
            counts[clean_error(err)] += 1
    reject_duplicate_task_ids(valid, context=f"in {cls.__name__}")
    sorted_invalid = dict(sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])))
    return total, valid, sorted_invalid


def collect_axis_domains(
    cls: type[task_template],
    axis_fields: Sequence[tuple[str, type[axis]]],
) -> list[list[axis]]:
    domains: list[list[axis]] = []
    for name, axis_type in axis_fields:
        members = list(axis_type)
        if not members:
            raise ValueError(
                f"axis {axis_type.__name__} on {cls.__name__}.{name} has no members"
            )
        domains.append(members)
    return domains


def validate_knobs(
    cls: type[task_template],
    axis_fields: Sequence[tuple[str, type[axis]]],
    knobs: Mapping[str, object],
) -> None:
    axis_names = {name for name, _ in axis_fields}
    unknown = sorted(set(knobs) - cls.field_names())
    if unknown:
        raise ValueError(f"unknown knob(s) for {cls.__name__}: {', '.join(unknown)}")
    overlap = sorted(set(knobs) & axis_names)
    if overlap:
        raise ValueError(
            f"cannot pass axis field(s) as knobs for {cls.__name__}: {', '.join(overlap)}"
        )


def generate_tasks[T: task_template](
    cls: type[T],
    *,
    prune: bool = True,
    **knobs: object,
) -> generator[T]:
    axis_fields = cls.axis_fields()
    validate_knobs(
        cls,
        axis_fields,
        knobs,
    )
    domains = collect_axis_domains(cls, axis_fields)
    total, valid, sorted_invalid = expand_and_validate_grid(
        cls,
        axis_fields,
        domains,
        knobs,
    )
    tasks = apply_optional_pruner(
        cls,
        valid,
        prune=prune,
    )
    return generator(
        template=cls.__name__,
        total=total,
        valid=valid,
        invalid=sorted_invalid,
        tasks=tasks,
        pruned=len(valid) - len(tasks),
    )
