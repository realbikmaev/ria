import json
import os
import shutil
from pathlib import Path
from typing import cast

import pytest

from ria import image, init_project, run_task, run_tests, sidecar
from ria.build.render_sidecar import render_compose
from ria.qa.tree_copy import copy_task_tree_safe
from test.sec_helpers import fake_which, pinned_image, write_minimal_task


def test_run_blocks_passthrough_dotenv_task_toml_and_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    _ = (project / ".env").write_text(
        "EXPERIENTIAL_LABS_TOKEN=xpl-secret\n", encoding="utf-8"
    )
    os.chmod(project / ".env", 0o600)
    monkeypatch.delenv("EXPERIENTIAL_LABS_TOKEN", raising=False)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "modal-secret")

    task_dir = write_minimal_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )
    compose_path = task_dir / "environment" / "docker-compose.yaml"

    _ = compose_path.write_text(
        render_compose(
            {
                "judge": sidecar(
                    image=image.from_base(pinned_image),
                    gpus=1,
                    ports=[8000],
                    command=["vllm", "serve", "org/judge", "--cost=$0"],
                )
            }
        ),
        encoding="utf-8",
    )
    ok_gpu_compose = run_task(
        task_dir,
        agent="oracle",
        dry_run=True,
    )
    assert ok_gpu_compose.returncode == 0
    assert "--cost=$$0" in compose_path.read_text(encoding="utf-8")

    stage_target = tmp_path / "canonical_stage"
    copy_task_tree_safe(task_dir, stage_target)
    from ria.run.preflight import validate_task_before_harbor

    validate_task_before_harbor(
        stage_target,
        child_env={},
        allowed_vars=frozenset(),
    )
    staged_compose_text = (
        stage_target / "environment" / "docker-compose.yaml"
    ).read_text(encoding="utf-8")
    staged_json = cast(dict[str, object], json.loads(staged_compose_text))
    assert "services" in staged_json
    assert "judge" in cast(dict[str, object], staged_json["services"])

    compose_path.unlink()
    step_tests_dir = task_dir / "steps" / "s1" / "tests"
    step_tests_dir.mkdir(parents=True)
    _ = (step_tests_dir / ".env").write_text(
        "ALIAS=${OPENAI_API_KEY}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="steps/ directory is forbidden"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
            root=project,
        )
    (step_tests_dir / ".env").unlink()

    _ = (step_tests_dir / "Dockerfile").write_text(
        "FROM python:3.12-slim\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unpinned"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )
    shutil.rmtree(task_dir / "steps")

    _ = (task_dir / "environment" / ".env").write_text(
        "ALIAS=${OPENAI_API_KEY}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )
    (task_dir / "environment" / ".env").unlink()

    for bad_task_toml in (
        """schema_version = "1.4"
artifacts = ["/ria/nvfp4.json"]
[metadata]
task_id = "nvfp4"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[artifacts]]
source = "/ria/nvfp4.json"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[agent]
user = "agent"
network_mode = "public"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[verifier]
environment_mode = "separate"
network_mode = "public"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[agent]
user = "agent"
allowed_hosts = ["169.254.169.254"]
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
[steps.verifier]
environment_mode = "shared"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
[steps.verifier.environment]
docker_image = "python:3.12-slim"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
[steps.agent]
user = "root"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
[steps.agent]
user = "agent"
network_mode = "public"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
artifacts = ["/ria/nvfp4.json"]
""",
    ):
        _ = (task_dir / "task.toml").write_text(bad_task_toml, encoding="utf-8")
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )

    _ = (task_dir / "task.toml").write_text(
        """schema_version = "1.4"

[metadata]
task_id = "nvfp4"

[agent]
user = "agent"

[verifier]
environment_mode = "separate"

[verifier.env]
LEAKED = "${MODAL_TOKEN_SECRET}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="task.toml interpolates unapproved"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
        )

    _ = (task_dir / "task.toml").write_text(
        """schema_version = "1.4"

[metadata]
task_id = "nvfp4"

[agent]
user = "root"

[verifier]
environment_mode = "separate"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="agent stage cannot run as root"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )

    clean_task = write_minimal_task(tmp_path / "sym_case", "nvfp4")
    host_secret = tmp_path / "host_secret.txt"
    _ = host_secret.write_text("secret", encoding="utf-8")
    os.symlink(host_secret, clean_task / "environment" / "leak.txt")
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_task(
            clean_task,
            agent="oracle",
            dry_run=True,
        )

    tests_proj = init_project("sdpa", into=tmp_path / "test_sym_proj")
    ok_task = write_minimal_task(tests_proj, "nvfp4")
    pass_script = tests_proj / "sdpa" / "test" / "pass" / "pass.sh"
    pass_script.unlink()
    os.symlink(host_secret, pass_script)
    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_tests(
            ok_task,
            jobs=1,
            root=tests_proj,
        )

    ext_dir = tmp_path / "ext_tests"
    (ext_dir / "pass").mkdir(parents=True)
    _ = (ext_dir / "pass" / "steal.sh").write_text(
        "#!/bin/sh\necho hi\n", encoding="utf-8"
    )

    dir_sym_proj = init_project("sdpa", into=tmp_path / "test_dir_sym_proj")
    dir_sym_task = write_minimal_task(dir_sym_proj, "nvfp4")
    pass_dir = dir_sym_proj / "sdpa" / "test" / "pass"
    for item in pass_dir.iterdir():
        item.unlink()
    pass_dir.rmdir()
    os.symlink(ext_dir / "pass", pass_dir)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_tests(
            dir_sym_task,
            jobs=1,
            root=dir_sym_proj,
        )

    tests_root_link = tmp_path / "tests_root_link"
    os.symlink(ext_dir, tests_root_link)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_tests(
            dir_sym_task,
            tests=tests_root_link,
            jobs=1,
            root=dir_sym_proj,
        )
