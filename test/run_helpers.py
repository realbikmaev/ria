import json
from pathlib import Path

from ria.parse.agent_lock import agent_name, format_baked_agent_spec
from ria.policy.bundle import render_agent_setup_command, render_verifier_test_sh


def write_fake_task(
    root: Path,
    task_id: str = "nvfp4",
    *,
    with_verifier_context: bool = False,
) -> Path:
    task_dir = root / "tasks" / task_id
    task_spec = "/ria/src/sdpa/task.py:sdpa"
    setup_cmd = render_agent_setup_command(
        ria_bin="/opt/ria/bin/ria",
        task_spec=task_spec,
        task_id=task_id,
    )
    test_sh = render_verifier_test_sh(
        ria_bin="/opt/ria/bin/ria",
        task_spec=task_spec,
        task_id=task_id,
        agent_workdir="/home/agent",
        verifier_workdir="/verifier",
    )
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    (task_dir / "environment" / "ria" / "runtime").mkdir(parents=True, exist_ok=True)
    (task_dir / "environment" / "ria" / "src" / "sdpa").mkdir(
        parents=True, exist_ok=True
    )
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    _ = (task_dir / "instruction.md").write_text("implement nvfp4\n", encoding="utf-8")
    baked_specs = json.dumps([format_baked_agent_spec(item) for item in agent_name])
    _ = (task_dir / "task.toml").write_text(
        f"""schema_version = "1.4"

[metadata]
task_id = "{task_id}"

[metadata.ria]
agents = {baked_specs}

[environment]
network_mode = "no-network"
workdir = "/home/agent"

[environment.healthcheck]
command = {json.dumps(setup_cmd)}
timeout_sec = 60.0
retries = 1

[agent]
user = "agent"
timeout_sec = 600.0
network_mode = "no-network"

[verifier]
environment_mode = "separate"
user = "root"
timeout_sec = 120.0
network_mode = "no-network"

[verifier.environment]
network_mode = "no-network"
workdir = "/verifier"
""",
        encoding="utf-8",
    )
    _ = (task_dir / "environment" / "Dockerfile").write_text(
        f"FROM {pinned_image}\n", encoding="utf-8"
    )
    _ = (task_dir / "environment" / "ria" / f"{task_id}.json").write_text(
        "{}\n", encoding="utf-8"
    )
    _ = (task_dir / "environment" / "ria" / "runtime" / "install.py").write_text(
        "pass\n", encoding="utf-8"
    )
    _ = (task_dir / "environment" / "ria" / "src" / "sdpa" / "task.py").write_text(
        "class sdpa:\n    pass\n", encoding="utf-8"
    )
    test_sh_path = task_dir / "tests" / "test.sh"
    _ = test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o700)
    if with_verifier_context:
        (task_dir / "tests" / "ria" / "runtime").mkdir(parents=True, exist_ok=True)
        (task_dir / "tests" / "ria" / "src" / "sdpa").mkdir(parents=True, exist_ok=True)
        _ = (task_dir / "tests" / "Dockerfile").write_text(
            f"FROM {pinned_image}\n", encoding="utf-8"
        )
        _ = (task_dir / "tests" / "ria" / f"{task_id}.json").write_text(
            "{}\n", encoding="utf-8"
        )
        _ = (task_dir / "tests" / "ria" / "runtime" / "install.py").write_text(
            "pass\n", encoding="utf-8"
        )
        _ = (task_dir / "tests" / "ria" / "src" / "sdpa" / "task.py").write_text(
            "class sdpa:\n    pass\n", encoding="utf-8"
        )
    _ = (task_dir / "solution" / "solve.sh").write_text(
        "#!/usr/bin/env bash\necho ok\n",
        encoding="utf-8",
    )
    return task_dir


def fake_which(name: str, *, path: str | None = None) -> str:
    _ = (name, path)
    return "/bin/sh"


pinned_digest = "a" * 64


pinned_image = f"nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}"


def write_trial_result(
    job_dir: Path,
    *,
    reward: float | None,
    exc: dict[str, object] | None = None,
) -> None:
    trial_dir = job_dir / "2026-11-30__22-00-00" / "nvfp4__abc"
    (trial_dir / "verifier").mkdir(parents=True, exist_ok=True)
    _ = (trial_dir / "result.json").write_text(
        json.dumps({"exception_info": exc}),
        encoding="utf-8",
    )
    if reward is not None:
        _ = (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": reward}),
            encoding="utf-8",
        )
