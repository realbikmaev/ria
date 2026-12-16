import math
import os
import tempfile
from pathlib import Path
from typing import cast

from ria.core.trust import private_dir_mode
from ria.model.harbor import submission
from ria.runtime.env_custody import (
    assert_no_symlink_components,
    assert_ria_runtime_custody,
    load_task_and_spec,
    sanitize_env,
)
from ria.runtime.reward_io import (
    clear_preexisting_reward_outputs,
    default_reward,
    misbehavior_filename,
    open_verifier_output_dir_fd,
    output_leaf_name,
    record_misbehavior_at_fd,
    write_reward,
)
from ria.runtime.staging import (
    default_sidecar_artifact_root,
    stage_sidecar_artifacts,
    stage_submissions,
)


def validate_grade_score(raw_score: object, task_name: str) -> float:
    match raw_score:
        case bool():
            raise TypeError(f"{task_name}.grade() must return a float, got bool")
        case int() | float() as number:
            score_float = float(number)
        case _:
            raise TypeError(
                f"{task_name}.grade() must return a float, got {type(raw_score).__name__}"
            )
    if not math.isfinite(score_float):
        raise ValueError(
            f"{task_name}.grade() returned non-finite score: {score_float}"
        )
    return score_float


def has_no_grade_inputs(
    subs: tuple[submission, ...],
    *,
    has_sidecar_artifacts: bool,
) -> bool:
    return not subs and not has_sidecar_artifacts


def run_grade(
    task_spec: str,
    config_path: Path,
    *,
    reward_path: Path | None = None,
    sidecar_root: Path | None = None,
) -> dict[str, float]:
    """Sanitize env, stage submissions under custody, grade, and write reward atomically."""
    prev_cwd = Path.cwd()
    reward_file = reward_path if reward_path is not None else default_reward
    if not reward_file.is_absolute():
        reward_file = prev_cwd / reward_file
    effective_sidecar_root = (
        sidecar_root if sidecar_root is not None else default_sidecar_artifact_root
    )
    if not effective_sidecar_root.is_absolute():
        effective_sidecar_root = prev_cwd / effective_sidecar_root
    reward_name = output_leaf_name(reward_file, context="verifier reward")
    misbehavior_name = misbehavior_filename

    sanitize_env()
    os.chdir("/")
    output_dir_fd: int | None = None
    try:
        output_dir_fd = open_verifier_output_dir_fd(reward_file.parent)
        prewrite_violation = clear_preexisting_reward_outputs(
            output_dir_fd,
            reward_name=reward_name,
            misbehavior_name=misbehavior_name,
        )
        if prewrite_violation is not None:
            return record_misbehavior_at_fd(
                output_dir_fd,
                reward_name,
                misbehavior_name,
                prewrite_violation,
            )

        assert_ria_runtime_custody(config_path, task_spec)
        item, spec = load_task_and_spec(task_spec, config_path)
        assert spec.agent.workdir is not None
        assert spec.verifier.workdir is not None

        agent_workdir = Path(spec.agent.workdir)
        verifier_workdir = Path(spec.verifier.workdir)
        sanitize_env(
            blocked_roots=(agent_workdir, verifier_workdir, effective_sidecar_root)
        )

        has_sidecar_artifacts = any(sc.artifacts for sc in spec.agent.sidecars.values())
        subs = cast(tuple[submission, ...], spec.submissions)
        if has_no_grade_inputs(subs, has_sidecar_artifacts=has_sidecar_artifacts):
            try:
                assert_no_symlink_components(verifier_workdir, label="verifier workdir")
            except RuntimeError as err:
                return record_misbehavior_at_fd(
                    output_dir_fd,
                    reward_name,
                    misbehavior_name,
                    str(err),
                )

        with tempfile.TemporaryDirectory(prefix="ria-stage-") as tmp_dir:
            staging_root = Path(tmp_dir)
            os.chmod(staging_root, private_dir_mode)
            if subs:
                violation = stage_submissions(
                    agent_workdir,
                    subs,
                    staging_root,
                )
                if violation is not None:
                    return record_misbehavior_at_fd(
                        output_dir_fd,
                        reward_name,
                        misbehavior_name,
                        violation,
                    )
            if has_sidecar_artifacts:
                sidecar_violation = stage_sidecar_artifacts(
                    effective_sidecar_root,
                    spec.agent.sidecars,
                    staging_root,
                )
                if sidecar_violation is not None:
                    return record_misbehavior_at_fd(
                        output_dir_fd,
                        reward_name,
                        misbehavior_name,
                        sidecar_violation,
                    )
            raw_score = cast(object, item.grade(staging_root))

        payload = {"reward": validate_grade_score(raw_score, type(item).__name__)}
        write_reward(
            output_dir_fd,
            reward_name,
            payload,
        )
        return payload
    finally:
        if output_dir_fd is not None:
            os.close(output_dir_fd)
        if prev_cwd.is_dir():
            os.chdir(prev_cwd)
