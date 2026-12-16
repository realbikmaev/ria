import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import container, harbor, image, init_project, stage
from test.sec_helpers import pinned_image, write_minimal_task


def test_disjoint_verifier_workdir_default_and_overlap_rejection(
    tmp_path: Path,
) -> None:
    from ria.policy.strict_bundle import collect_strict_task_violations

    box = container(image=image.from_base(pinned_image))
    default_spec = harbor(agent=stage(container=box), verifier=stage(container=box))
    assert default_spec.agent.workdir == "/home/agent"
    assert default_spec.verifier.workdir == "/verifier"

    for bad_vwd in ("/home/agent", "/home/agent/sub", "/home", "/"):
        with pytest.raises(ValidationError, match="cannot overlap"):
            _ = harbor(
                agent=stage(container=box, workdir="/home/agent"),
                verifier=stage(container=box, workdir=bad_vwd),
            )

    project = init_project("sdpa", into=tmp_path)
    overlap_task = write_minimal_task(project, "overlap_vwd")
    toml_path = overlap_task / "task.toml"
    mutated = toml_path.read_text(encoding="utf-8").replace(
        'workdir = "/verifier"',
        'workdir = "/home/agent"',
        1,
    )
    _ = toml_path.write_text(mutated, encoding="utf-8")
    violations = collect_strict_task_violations(overlap_task, tomllib.loads(mutated))
    assert any("cannot overlap" in v for v in violations)
