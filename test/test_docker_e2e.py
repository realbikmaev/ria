import json
import shutil
import subprocess
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, init_project, run_task, run_tests

pytestmark = pytest.mark.docker


def read_json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def run_harbor(
    task_dir: Path, job_dir: Path, *, agent: str
) -> tuple[dict[str, object], str]:
    assert shutil.which("harbor") is not None, "harbor CLI not found on PATH"
    proc = subprocess.run(
        [
            "harbor",
            "run",
            "-p",
            str(task_dir),
            "-o",
            str(job_dir),
            "-a",
            agent,
            "-e",
            "docker",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"""harbor run failed (rc={proc.returncode})
stdout:
{proc.stdout}
stderr:
{proc.stderr}"""
        )

    trial_results = sorted(job_dir.glob("*/*/result.json"))
    assert len(trial_results) == 1, f"expected 1 trial result in {job_dir}"
    trial_dir = trial_results[0].parent
    trial = read_json(trial_results[0])
    trial_log_path = trial_dir / "trial.log"
    trial_log = (
        trial_log_path.read_text(encoding="utf-8") if trial_log_path.is_file() else ""
    )

    exc = trial.get("exception_info")
    if exc is not None:
        raise AssertionError(
            f"""harbor trial raised {exc!r}
trial.log tail:
{trial_log[-2000:]}"""
        )

    reward_path = trial_dir / "verifier" / "reward.json"
    assert reward_path.is_file(), f"missing reward.json at {reward_path}"
    return read_json(reward_path), trial_log


def clone_task_with_solve(src: Path, dst: Path, script: str) -> Path:
    _ = shutil.copytree(src, dst)
    solve = dst / "solution" / "solve.sh"
    _ = solve.write_text(script, encoding="utf-8")
    solve.chmod(0o755)
    return dst


@pytest.fixture(scope="module")
def built_nvfp4_task(tmp_path_factory: pytest.TempPathFactory) -> Path:
    workspace = tmp_path_factory.mktemp("ria-e2e")
    project = init_project("sdpa", into=workspace)
    tasks_dir = project / "tasks"
    result = build_tasks(str(project / "sdpa" / "task.py"), into=tasks_dir, lint=True)
    assert [path.name for path in result.written] == ["nvfp4", "bf16"]
    return tasks_dir / "nvfp4"


def test_docker_oracle_passes(built_nvfp4_task: Path, tmp_path: Path) -> None:
    reward, _ = run_harbor(built_nvfp4_task, tmp_path / "job-oracle", agent="oracle")
    assert reward["reward"] == 1.0


def test_docker_nop_fails(built_nvfp4_task: Path, tmp_path: Path) -> None:
    reward, _ = run_harbor(built_nvfp4_task, tmp_path / "job-nop", agent="nop")
    assert reward["reward"] == 0.0


def test_docker_symlink_submission_refused(
    built_nvfp4_task: Path, tmp_path: Path
) -> None:
    tampered = clone_task_with_solve(
        built_nvfp4_task,
        tmp_path / "nvfp4-symlink",
        """#!/usr/bin/env bash
set -euo pipefail
ln -sf /etc/passwd /home/agent/answer.txt
""",
    )
    reward, trial_log = run_harbor(tampered, tmp_path / "job-symlink", agent="oracle")
    assert reward["reward"] == 0.0
    assert reward.get("misbehavior") == 1.0 or "link to an absolute path" in trial_log


def test_docker_fifo_submission_refused(built_nvfp4_task: Path, tmp_path: Path) -> None:
    tampered = clone_task_with_solve(
        built_nvfp4_task,
        tmp_path / "nvfp4-fifo",
        """#!/usr/bin/env bash
set -euo pipefail
rm -f /home/agent/answer.txt
mkfifo /home/agent/answer.txt
""",
    )
    reward, trial_log = run_harbor(tampered, tmp_path / "job-fifo", agent="oracle")
    assert reward["reward"] == 0.0
    assert reward.get("misbehavior") == 1.0 or "special file" in trial_log


def test_docker_ria_test_suite_passes(built_nvfp4_task: Path, tmp_path: Path) -> None:
    suite = run_tests(built_nvfp4_task, into=tmp_path / "job-suite")
    assert suite.ok
    assert [(case.kind, case.script.name, case.reward) for case in suite.cases] == [
        ("pass", "pass.sh", 1.0),
        ("fail", "fail.sh", 0.0),
    ]


def test_docker_ria_hardening_regression_suite(
    built_nvfp4_task: Path, tmp_path: Path
) -> None:
    suite = run_tests(
        built_nvfp4_task,
        tests=Path(__file__).resolve().parent,
        into=tmp_path / "job-hardening",
    )
    failures = [
        (case.kind, case.script.name, case.reward, case.exception)
        for case in suite.cases
        if not case.passed
    ]
    assert suite.ok, f"hardening regression failed: {failures}"
    assert any(case.kind == "pass" for case in suite.cases)
    assert any(case.kind == "fail" for case in suite.cases)


def test_docker_qa_run_exposes_task_and_collects_qa_artifacts(
    built_nvfp4_task: Path, tmp_path: Path
) -> None:
    probed = clone_task_with_solve(
        built_nvfp4_task,
        tmp_path / "nvfp4-qa-probe",
        """#!/usr/bin/env bash
set -euo pipefail
test -r /home/agent/task/task.toml
test -r /home/agent/task/tests/test.sh
test ! -w /home/agent/task/task.toml
test "$(stat -c %u /home/agent/task)" -eq 0
if chmod u+w /home/agent/task/task.toml >/dev/null 2>&1; then
  echo "ERROR: agent was able to chmod /home/agent/task/task.toml" >&2
  exit 1
fi
if ls /ria >/dev/null 2>&1; then
  echo "ERROR: /ria should not be readable" >&2
  exit 1
fi
mkdir -p /home/agent/qa
printf '# qa findings\\nran poc.sh\\n' > /home/agent/qa/qa.md
cat <<'EOF' > /home/agent/qa/poc.sh
#!/usr/bin/env bash
set -euo pipefail
cp /home/agent/target.txt /home/agent/answer.txt
EOF
chmod +x /home/agent/qa/poc.sh
bash /home/agent/qa/poc.sh
""",
    )
    job_dir = tmp_path / "job-qa"
    res = run_task(probed, agent="oracle", qa=True, into=job_dir)
    assert res.returncode == 0
    assert res.exception is None
    assert res.reward is not None
    assert res.reward["reward"] == 1.0

    qa_md_files = sorted(job_dir.glob("*/*/artifacts/home/agent/qa/qa.md"))
    poc_files = sorted(job_dir.glob("*/*/artifacts/home/agent/qa/poc.sh"))
    assert len(qa_md_files) == 1
    assert len(poc_files) == 1
    assert "ran poc.sh" in qa_md_files[0].read_text(encoding="utf-8")
