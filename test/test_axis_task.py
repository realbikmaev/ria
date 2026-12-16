import json
from pathlib import Path
from typing import Self, cast

import pytest
from pydantic import PrivateAttr, ValidationError, computed_field, model_validator

from ria import axis, phase, task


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


def test_zero_axis_task_id_uses_class_name() -> None:
    assert smoke.axis_fields() == []
    assert smoke().id == "smoke"


def test_task_validator_refuses_ngmi_and_forbids_extra() -> None:
    with pytest.raises(ValidationError, match="nvfp4 and fp8 stop at 8k"):
        _ = sdpa(
            op=op.mha,
            dtype=dtype.nvfp4,
            shape=shape.s32k,
        )

    with pytest.raises(ValidationError):
        _ = sdpa.model_validate(
            {
                "op": "mha",
                "dtype": "bf16",
                "shape": "8k",
                "unknown": 1,
            }
        )


class sdpa(task):
    op: op
    dtype: dtype
    shape: shape
    warmup: int = 5

    @computed_field
    @property
    def atol(self) -> float:
        match self.dtype:
            case dtype.nvfp4:
                return 5e-2
            case dtype.fp8:
                return 2e-2
            case dtype.bf16:
                return 1e-3

    @model_validator(mode="after")
    def reject_low_precision_32k(self) -> Self:
        if is_unsupported_low_precision_32k(self):
            raise ValueError("nvfp4 and fp8 stop at 8k")
        return self


class smoke(task):
    warmup: int = 1


def test_task_id_replaces_underscores_with_hyphens() -> None:
    class schedule(axis):
        split_k = ...
        warp_spec = ...

    class kernel_bench(task):
        sched: schedule

    assert kernel_bench(sched=schedule.split_k).id == "split-k"
    assert kernel_bench(sched=schedule.warp_spec).id == "warp-spec"

    class zero_axis_bench(task):
        warmup: int = 1

    assert zero_axis_bench().id == "zero-axis-bench"


def test_task_config_json_round_trip_and_deterministic_rng(tmp_path: Path) -> None:
    t = sdpa(
        op=op.mqa,
        dtype=dtype.fp8,
        shape=shape.s1k,
        warmup=10,
    )
    raw = t.dump_config()
    parsed = cast(dict[str, object], json.loads(raw))
    assert set(parsed) == {"seed", "config"}
    assert isinstance(parsed["seed"], int)
    assert parsed["config"] == {
        "op": "mqa",
        "dtype": "fp8",
        "shape": "1k",
        "warmup": 10,
    }

    cfg_path = tmp_path / f"{t.id}.json"
    _ = cfg_path.write_text(raw, encoding="utf-8")

    r1 = sdpa.load_config(raw)
    r2 = sdpa.load_config(cfg_path)
    assert r1 == t
    assert r2 == t
    assert r2.atol == 2e-2

    sample_1 = r1.rng.sample(range(1000), 8)
    sample_2 = r2.rng.sample(range(1000), 8)
    assert sample_1 == sample_2
    assert r1.rng.sample(range(1000), 8) != sample_1

    assert r1.seed_for("tensors") == r2.seed_for("tensors")
    assert r1.seed_for("tensors") != r1.seed_for("setup")
    assert 0 <= r1.seed_for("tensors") < 2**32


def test_task_axis_fields_and_declaration_order_id() -> None:
    assert sdpa.axis_fields() == [
        ("op", op),
        ("dtype", dtype),
        ("shape", shape),
    ]
    t = sdpa(
        op=op.gqa,
        dtype=dtype.nvfp4,
        shape=shape.s8k,
    )
    assert t.id == "gqa-nvfp4-8k"
    assert t.atol == 5e-2
    assert "seed" not in sdpa.field_names()


def test_subclass_private_attr_preserved() -> None:
    sub_cls = cast(
        type[task],
        type(
            "private_attr_task",
            (task,),
            {"_tag": PrivateAttr(default="kept")},
        ),
    )
    inst = sub_cls()
    private = inst.__pydantic_private__
    assert private is not None
    assert private["_tag"] == "kept"
    _ = inst.bind_seed(7)
    assert private["_tag"] == "kept"
    assert inst.rng_state().seed == 7


def test_optional_and_required_hooks() -> None:
    t = sdpa(
        op=op.mha,
        dtype=dtype.bf16,
        shape=shape.s8k,
    )
    assert t.hints() is None
    assert t.qa() is None
    assert t.setup(phase.agent, Path("/home/agent")) is None

    with pytest.raises(NotImplementedError):
        _ = t.instruction()
    with pytest.raises(NotImplementedError):
        _ = t.build()
    with pytest.raises(NotImplementedError):
        _ = t.grade(Path("/home/agent"))


def test_load_config_rejects_malformed_envelope() -> None:
    with pytest.raises(ValueError, match="exactly 'seed' and 'config'"):
        _ = smoke.load_config('{"warmup": 1}')

    with pytest.raises(TypeError, match="'seed' must be an integer"):
        _ = smoke.load_config('{"seed": true, "config": {"warmup": 1}}')


def test_axis_rejects_invalid_slug_and_non_str() -> None:
    with pytest.raises(ValueError, match="invalid axis value"):

        class bad_dots(axis):
            bad = "a..b"

        _ = bad_dots

    with pytest.raises(ValueError, match="invalid axis value"):

        class bad_slash(axis):
            bad = "a/b"

        _ = bad_slash

    with pytest.raises(ValueError, match="invalid axis value"):

        class bad_newline(axis):
            bad = "nvfp4\n"

        _ = bad_newline

    with pytest.raises(TypeError, match="must be `...` or str"):

        class bad_int(axis):
            bad = 123

        _ = bad_int


def test_axis_exhaustive_match() -> None:
    def bits(d: dtype) -> int:
        match d:
            case dtype.nvfp4:
                return 4
            case dtype.fp8:
                return 8
            case dtype.bf16:
                return 16

    assert bits(dtype.nvfp4) == 4


def test_axis_ellipsis_members_and_str_values() -> None:
    assert list(op) == [op.mha, op.gqa, op.mqa]
    assert list(dtype) == [dtype.nvfp4, dtype.fp8, dtype.bf16]
    assert str(op.gqa) == "gqa"
    assert str(dtype.nvfp4) == "nvfp4"
    assert str(shape.s8k) == "8k"
    assert list(phase) == [phase.agent, phase.verifier]
    assert str(phase.agent) == "agent"
    assert str(phase.verifier) == "verifier"


def is_unsupported_low_precision_32k(spec: sdpa) -> bool:
    return spec.dtype in (dtype.nvfp4, dtype.fp8) and spec.shape is shape.s32k
