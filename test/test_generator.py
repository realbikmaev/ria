from typing import Self

import pytest
from pydantic import model_validator

from ria import axis, generator, task


class op(axis):
    mha = ...
    gqa = ...
    mqa = ...


class dtype(axis):
    nvfp4 = ...
    fp8 = ...
    bf16 = ...


class shape(axis):
    s1k = "1k"
    s8k = "8k"
    s32k = "32k"


def test_zero_axis_and_knob_forwarding() -> None:
    gen = smoke.generate(warmup=12)
    assert gen.total == 1
    assert len(gen.tasks) == 1
    assert gen.tasks[0].id == "smoke"
    assert gen.tasks[0].warmup == 12

    grid = sdpa.generate(warmup=20)
    assert all(item.warmup == 20 for item in grid.tasks)


def test_stats_formatting() -> None:
    gen = pruned_sdpa.generate()
    assert (
        gen.stats()
        == """pruned_sdpa: 27 total -> 20 valid, 7 invalid, 9 pruned -> 11 tasks
invalid:
  6x nvfp4/fp8 not supported on 32k
  1x mqa nvfp4 8k requires tcgen05 split-k"""
    )

    clean = smoke.generate()
    assert clean.stats() == "smoke: 1 total -> 1 valid, 0 invalid, 0 pruned -> 1 tasks"


def test_prune_flag_and_valid_list_isolation() -> None:
    gen = pruned_sdpa.generate()
    assert gen.total == 27
    assert len(gen.valid) == 20
    assert len(gen.tasks) == 11
    assert gen.pruned == 9
    assert all(item.shape is not shape.s1k for item in gen.tasks)

    unpruned = pruned_sdpa.generate(prune=False)
    assert unpruned.pruned == 0
    assert len(unpruned.tasks) == 20
    assert unpruned.tasks == unpruned.valid


class sdpa(task):
    op: op
    dtype: dtype
    shape: shape
    warmup: int = 5

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if is_unsupported_low_precision_32k(self):
            raise ValueError("nvfp4/fp8 not supported on 32k")
        if is_unsupported_mqa_nvfp4_8k(self):
            raise ValueError("mqa nvfp4 8k requires tcgen05 split-k")
        return self


class pruned_sdpa(sdpa):
    @classmethod
    def prune(cls, tasks: list[Self]) -> list[Self]:
        kept = keep_non_1k_tasks(tasks)
        tasks.clear()
        return kept


class smoke(task):
    warmup: int = 1


def test_invalid_knobs_fail_loudly() -> None:
    with pytest.raises(ValueError, match="unknown knob"):
        _ = sdpa.generate(bogus=1)

    with pytest.raises(ValueError, match="cannot pass axis field"):
        _ = sdpa.generate(dtype=dtype.bf16)


def test_empty_axis_fails_loudly() -> None:
    class empty(axis):
        pass

    class broken(task):
        x: empty

    with pytest.raises(ValueError, match="has no members"):
        _ = broken.generate()


def test_duplicate_task_ids_fail_loudly() -> None:
    class left(axis):
        xy = "x-y"
        x = "x"

    class right(axis):
        z = "z"
        yz = "y-z"

    class colliding(task):
        lhslhs: left
        rhsrhs: right

    with pytest.raises(ValueError, match="duplicate task id 'x-y-z'"):
        _ = colliding.generate()


def test_duplicate_ids_after_prune_fail_loudly() -> None:
    class dup_prune(smoke):
        @classmethod
        def prune(cls, tasks: list[Self]) -> list[Self]:
            return [*tasks, *tasks]

    with pytest.raises(ValueError, match="duplicate task id 'dup-prune' after"):
        _ = dup_prune.generate()


def test_cartesian_order_and_invalid_grouping() -> None:
    gen = sdpa.generate()
    assert isinstance(gen, generator)
    assert gen.template == "sdpa"
    assert gen.total == 27
    assert len(gen.valid) == 20
    assert gen.pruned == 0
    assert gen.tasks == gen.valid
    assert len(gen.valid) + sum(gen.invalid.values()) == gen.total

    assert list(gen.invalid.items()) == [
        ("nvfp4/fp8 not supported on 32k", 6),
        ("mqa nvfp4 8k requires tcgen05 split-k", 1),
    ]

    preview_count = 4
    assert [item.id for item in gen.tasks[:preview_count]] == [
        "mha-nvfp4-1k",
        "mha-nvfp4-8k",
        "mha-fp8-1k",
        "mha-fp8-8k",
    ]
    assert gen.tasks[-1].id == "mqa-bf16-32k"


def keep_non_1k_tasks[T: sdpa](tasks: list[T]) -> list[T]:
    return [item for item in tasks if item.shape is not shape.s1k]


def is_unsupported_mqa_nvfp4_8k(spec: sdpa) -> bool:
    return spec.op is op.mqa and spec.dtype is dtype.nvfp4 and spec.shape is shape.s8k


def is_unsupported_low_precision_32k(spec: sdpa) -> bool:
    return spec.dtype in {dtype.nvfp4, dtype.fp8} and spec.shape is shape.s32k
