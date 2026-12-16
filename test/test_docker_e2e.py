import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, init_project, run_task, run_tests
from ria.init import default_base_image
from ria.run.config import test_suite_result

pytestmark = pytest.mark.docker
trial_log_tail_chars = 2000


def read_json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def run_harbor(
    task_dir: Path,
    job_dir: Path,
    *,
    agent: str,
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
{trial_log[-trial_log_tail_chars:]}"""
        )

    reward_path = trial_dir / "verifier" / "reward.json"
    assert reward_path.is_file(), f"missing reward.json at {reward_path}"
    return read_json(reward_path), trial_log


@pytest.fixture(scope="module")
def built_nvfp4_task(tmp_path_factory: pytest.TempPathFactory) -> Path:
    workspace = tmp_path_factory.mktemp("ria-e2e")
    project = init_project("sdpa", into=workspace)
    tasks_dir = project / "tasks"
    result = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=tasks_dir,
        lint=True,
    )
    assert [path.name for path in result.written] == ["nvfp4", "bf16"]
    return tasks_dir / "nvfp4"


def clone_task_with_solve(
    src: Path,
    dst: Path,
    script: str,
) -> Path:
    _ = shutil.copytree(src, dst)
    solve = dst / "solution" / "solve.sh"
    _ = solve.write_text(script, encoding="utf-8")
    solve.chmod(0o755)
    return dst


def failed_suite_cases(
    suite: test_suite_result,
) -> list[tuple[str, str, float | None, str | None]]:
    return [
        (case.kind, case.script.name, case.reward, case.exception)
        for case in suite.cases
        if not case.passed
    ]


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
    reward, trial_log = run_harbor(
        tampered,
        tmp_path / "job-symlink",
        agent="oracle",
    )
    assert reward["reward"] == 0.0
    assert reward.get("misbehavior") == 1.0 or "link to an absolute path" in trial_log


def test_docker_sidecar_tcp_probe_and_artifact_handoff(tmp_path: Path) -> None:
    serve_py = tmp_path / "serve.py"
    _ = serve_py.write_text(
        """from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

out = Path("/sidecar/svc/result.txt")
out.parent.mkdir(parents=True, exist_ok=True)


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/mark":
            _ = out.write_text("nvfp4-sidecar-ok\\n", encoding="utf-8")
        self.send_response(200)
        self.end_headers()
        _ = self.wfile.write(b"marked\\n")

    def log_message(self, format: str, *args: object) -> None:
        _ = (format, args)


HTTPServer(("127.0.0.1", 8080), handler).serve_forever()
""",
        encoding="utf-8",
    )
    solve_sh = tmp_path / "solve.sh"
    _ = solve_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
python3 -c "import urllib.request; body = urllib.request.urlopen('http://127.0.0.1:8080/mark').read().strip(); assert body == b'marked', body"
""",
        encoding="utf-8",
    )
    task_py = tmp_path / "sidecar_e2e.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, setup_config, sidecar, stage, task


class dtype(axis):
    nvfp4 = ...


class sidecar_e2e(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "call the local sidecar service on 127.0.0.1:8080/mark"

    @override
    def build(self) -> harbor:
        base = image.from_base({default_base_image!r})
        box = container(image=base)
        svc = sidecar(
            image=base.copy({str(serve_py)!r}, "/opt/serve.py"),
            ports=[8080],
            command=["python3", "/opt/serve.py"],
            artifacts=["/sidecar/svc/result.txt"],
        )
        return harbor(
            agent=stage(container=box, sidecars={{"svc": svc}}),
            verifier=stage(container=box),
            solve=Path({str(solve_sh)!r}),
            setup=setup_config(timeout_sec=60.0),
        )

    @override
    def grade(self, out: Path) -> float:
        text = (out / "sidecar" / "svc" / "result.txt").read_text(encoding="utf-8")
        return 1.0 if text.strip() == "nvfp4-sidecar-ok" else 0.0
""",
        encoding="utf-8",
    )

    built = build_tasks(
        str(task_py),
        into=tmp_path / "tasks",
        lint=True,
    )
    task_dir = built.written[0]

    pass_res = run_task(
        task_dir,
        agent="oracle",
        env="docker",
        into=tmp_path / "job-sidecar-pass",
    )
    assert pass_res.returncode == 0
    assert pass_res.exception is None
    assert pass_res.reward == {"reward": 1.0}

    nop_res = run_task(
        task_dir,
        agent="nop",
        env="docker",
        into=tmp_path / "job-sidecar-nop",
    )
    assert nop_res.returncode == 0
    assert nop_res.exception is None
    assert nop_res.reward == {"reward": 0.0, "misbehavior": 1.0}


def test_docker_shared_container_runs_verifier_with_disjoint_workdir(
    tmp_path: Path,
) -> None:
    solve_sh = tmp_path / "solve.sh"
    _ = solve_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf 'nvfp4-shared-ok\\n' > /home/agent/answer.txt
""",
        encoding="utf-8",
    )
    task_py = tmp_path / "shared_e2e.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, setup_config, stage, task


class dtype(axis):
    nvfp4 = ...


class shared_e2e(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "write nvfp4-shared-ok to /home/agent/answer.txt"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base({default_base_image!r}))
        return harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            solve=Path({str(solve_sh)!r}),
            setup=setup_config(timeout_sec=60.0),
            submissions=["answer.txt"],
        )

    @override
    def grade(self, out: Path) -> float:
        answer = out / "answer.txt"
        if not answer.is_file():
            return 0.0
        return 1.0 if answer.read_text(encoding="utf-8").strip() == "nvfp4-shared-ok" else 0.0
""",
        encoding="utf-8",
    )

    built = build_tasks(
        str(task_py),
        into=tmp_path / "tasks",
        lint=True,
    )
    task_dir = built.written[0]
    assert not (task_dir / "tests" / "Dockerfile").exists()

    pass_res = run_task(
        task_dir,
        agent="oracle",
        env="docker",
        into=tmp_path / "job-shared-pass",
    )
    assert pass_res.returncode == 0
    assert pass_res.exception is None
    assert pass_res.reward == {"reward": 1.0}

    nop_res = run_task(
        task_dir,
        agent="nop",
        env="docker",
        into=tmp_path / "job-shared-nop",
    )
    assert nop_res.returncode == 0
    assert nop_res.exception is None
    assert nop_res.reward == {"reward": 0.0}


def test_docker_ria_test_suite_passes(built_nvfp4_task: Path, tmp_path: Path) -> None:
    suite = run_tests(
        built_nvfp4_task,
        root=built_nvfp4_task.parent.parent,
        into=tmp_path / "job-suite",
    )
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
    failures = failed_suite_cases(suite)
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
    res = run_task(
        probed,
        agent="oracle",
        qa=True,
        into=job_dir,
    )
    assert res.returncode == 0
    assert res.exception is None
    assert res.reward is not None
    assert res.reward["reward"] == 1.0

    qa_md_files = sorted(job_dir.glob("*/*/artifacts/home/agent/qa/qa.md"))
    poc_files = sorted(job_dir.glob("*/*/artifacts/home/agent/qa/poc.sh"))
    assert len(qa_md_files) == 1
    assert len(poc_files) == 1
    assert "ran poc.sh" in qa_md_files[0].read_text(encoding="utf-8")


def test_docker_oracle_passes(built_nvfp4_task: Path, tmp_path: Path) -> None:
    reward, _ = run_harbor(
        built_nvfp4_task,
        tmp_path / "job-oracle",
        agent="oracle",
    )
    assert reward["reward"] == 1.0


def test_docker_nop_fails(built_nvfp4_task: Path, tmp_path: Path) -> None:
    reward, _ = run_harbor(
        built_nvfp4_task,
        tmp_path / "job-nop",
        agent="nop",
    )
    assert reward["reward"] == 0.0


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
    reward, trial_log = run_harbor(
        tampered,
        tmp_path / "job-fifo",
        agent="oracle",
    )
    assert reward["reward"] == 0.0
    assert reward.get("misbehavior") == 1.0 or "special file" in trial_log


def test_docker_baked_agents_run_offline_as_non_root(
    built_nvfp4_task: Path, tmp_path: Path
) -> None:
    parsed = tomllib.loads((built_nvfp4_task / "task.toml").read_text(encoding="utf-8"))
    assert parsed["environment"]["network_mode"] == "no-network"
    assert parsed["metadata"]["ria"]["agents"] == [
        "claude-code@2.1.332",
        "codex@0.172.0",
        "antigravity-cli@1.5.24",
        "terminus-2",
    ]

    probed = clone_task_with_solve(
        built_nvfp4_task,
        tmp_path / "nvfp4-baked-agents",
        """#!/usr/bin/env bash
set -euo pipefail
test "$(id -u)" -ne 0
test "${AGY_CLI_DISABLE_AUTO_UPDATE:-}" = "true"
test -x /usr/local/bin/claude
test -x /usr/local/bin/codex
test -x /usr/local/bin/agy
test -L "$HOME/.local/bin/agy"
/usr/local/bin/claude --version
/usr/local/bin/codex --version
"$HOME/.local/bin/agy" --version
tmux -V
cp /home/agent/target.txt /home/agent/answer.txt
""",
    )
    res = run_task(
        probed,
        agent="oracle",
        env="docker",
        into=tmp_path / "job-baked",
    )
    assert res.returncode == 0
    assert res.exception is None
    assert res.reward == {"reward": 1.0}
