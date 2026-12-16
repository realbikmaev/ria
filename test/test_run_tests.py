import os
import stat
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from ria import init_project, run_task, run_tests
from ria.run.suite import discover_tests_dir
from test.run_helpers import fake_which, write_fake_task, write_trial_result


def test_stage_agy_oauth_adapter_accepts_uv_hardlinked_package_file(
    tmp_path: Path,
) -> None:
    from ria.run.agy_auth import stage_agy_oauth_adapter

    agent_src_dir = Path(__file__).resolve().parent.parent / "ria" / "agent"
    real_adapter = (agent_src_dir / "agy.py").read_text(encoding="utf-8")
    real_shell = (agent_src_dir / "agy_shell.py").read_text(encoding="utf-8")
    cache_file = tmp_path / "cache_agy.py"
    cache_shell = tmp_path / "cache_agy_shell.py"
    _ = cache_file.write_text(real_adapter, encoding="utf-8")
    _ = cache_shell.write_text(real_shell, encoding="utf-8")
    linked_dir = tmp_path / "site_agent"
    linked_dir.mkdir()
    linked_adapter = linked_dir / "agy.py"
    os.link(cache_file, linked_adapter)
    os.link(cache_shell, linked_dir / "agy_shell.py")
    assert os.lstat(linked_adapter).st_nlink == 2

    harbor_cwd = tmp_path / "harbor_cwd"
    harbor_cwd.mkdir()
    os.chmod(harbor_cwd, 0o700)
    staged_dir = stage_agy_oauth_adapter(harbor_cwd, adapter_path=linked_adapter)
    staged_file = staged_dir / "ria_agy" / "agy.py"
    assert staged_file.is_file()
    assert staged_file.read_text(encoding="utf-8") == real_adapter
    assert (staged_dir / "ria_agy" / "agy_shell.py").read_text(
        encoding="utf-8"
    ) == real_shell


def test_run_tests_runs_cases_concurrently_and_preserves_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    fail_dir = project / "sdpa" / "test" / "fail"
    _ = (fail_dir / "fail_two.sh").write_text(
        "#!/usr/bin/env bash\necho fail2\n",
        encoding="utf-8",
    )
    _ = (fail_dir / "fail_three.sh").write_text(
        "#!/usr/bin/env bash\necho fail3\n",
        encoding="utf-8",
    )
    task_dir = write_fake_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )

    lock = threading.Lock()
    active = 0
    peak_active = 0

    def fake_run(
        cmd: list[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        stdin: object = None,
        stdout: object = None,
        stderr: object = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal active, peak_active
        _ = (env, cwd, stdout, stderr, check)
        assert stdin == subprocess.DEVNULL
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        out_dir = Path(cmd[cmd.index("-o") + 1])
        reward = 1.0 if out_dir.name.startswith("pass-") else 0.0
        write_trial_result(out_dir, reward=reward)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.outcome.subprocess.run", fake_run)

    suite = run_tests(
        task_dir,
        jobs=4,
        root=project,
    )
    assert suite.ok
    min_parallel_workers = 2
    assert peak_active >= min_parallel_workers
    assert [(c.kind, c.script.name) for c in suite.cases] == [
        ("pass", "pass.sh"),
        ("fail", "fail.sh"),
        ("fail", "fail_three.sh"),
        ("fail", "fail_two.sh"),
    ]

    with pytest.raises(ValueError, match="jobs must be >= 1"):
        _ = run_tests(
            task_dir,
            jobs=0,
            root=project,
        )


def test_run_tests_flags_cheating_fail_script_and_broken_pass_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    task_dir = write_fake_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )

    def fake_run(
        cmd: list[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        stdin: object = None,
        stdout: object = None,
        stderr: object = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = (env, cwd, stdout, stderr, check)
        assert stdin == subprocess.DEVNULL
        out_dir = Path(cmd[cmd.index("-o") + 1])
        if out_dir.name.startswith("pass-"):
            write_trial_result(out_dir, reward=0.0)
        else:
            write_trial_result(out_dir, reward=1.0)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.outcome.subprocess.run", fake_run)

    suite = run_tests(
        task_dir,
        jobs=1,
        root=project,
    )
    assert not suite.ok
    assert [case.passed for case in suite.cases] == [False, False]
    assert all((case.job_dir / "harbor.log").is_file() for case in suite.cases)
    assert all(
        stat.S_IMODE(os.lstat(case.job_dir / "harbor.log").st_mode) == 0o600
        for case in suite.cases
    )


def test_run_tests_discovers_scripts_and_scores_pass_and_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    task_dir = write_fake_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )
    assert discover_tests_dir(project) == project / "sdpa" / "test"

    seen_scripts: list[str] = []

    def fake_run(
        cmd: list[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        stdin: object = None,
        stdout: object = None,
        stderr: object = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = (env, cwd, stdout, stderr, check)
        assert stdin == subprocess.DEVNULL
        staged = Path(cmd[cmd.index("-p") + 1])
        out_dir = Path(cmd[cmd.index("-o") + 1])
        script_body = (staged / "solution" / "solve.sh").read_text(encoding="utf-8")
        seen_scripts.append(script_body)
        assert cmd[cmd.index("-a") + 1] == "oracle"
        reward = 1.0 if "cp /home/agent/target.txt" in script_body else 0.0
        write_trial_result(out_dir, reward=reward)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.outcome.subprocess.run", fake_run)

    suite = run_tests(task_dir, root=project)
    assert suite.ok
    assert len(suite.cases) == 2
    assert [(c.kind, c.script.name, c.passed, c.reward) for c in suite.cases] == [
        ("pass", "pass.sh", True, 1.0),
        ("fail", "fail.sh", True, 0.0),
    ]
    assert len(seen_scripts) == 2
    assert all((case.job_dir / "harbor.log").is_file() for case in suite.cases)


def test_run_task_rejects_unknown_preset_and_missing_task_toml(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    with pytest.raises(FileNotFoundError, match="task.toml"):
        _ = run_task(
            project / "tasks" / "missing",
            dry_run=True,
            root=project,
        )

    task_dir = write_fake_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )
    with pytest.raises(ValueError, match="unknown agent preset"):
        _ = run_task(
            task_dir,
            agent="bogus",
            dry_run=True,
            root=project,
        )


def test_run_task_dry_run_builds_harbor_command_from_ria_toml_and_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    _ = (project / ".env").write_text(
        "EXPERIENTIAL_LABS_TOKEN=xpl-secret\n",
        encoding="utf-8",
    )
    os.chmod(project / ".env", 0o600)
    monkeypatch.delenv("EXPERIENTIAL_LABS_TOKEN", raising=False)
    task_dir = write_fake_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )

    res = run_task(
        task_dir,
        agent="deepseek",
        dry_run=True,
        root=project,
    )
    assert res.returncode == 0
    assert res.job_dir.parent == project / "job"
    assert res.job_dir.name.startswith("nvfp4-")
    assert res.env_keys == ("OPENAI_API_KEY", "OPENAI_BASE_URL")
    cmd_prefix_len = 4
    assert res.command[:cmd_prefix_len] == (
        "harbor",
        "run",
        "-p",
        str(task_dir.resolve()),
    )
    assert "-a" in res.command
    assert "terminus-2" in res.command
    assert "-m" in res.command
    assert "openai/deepseek-v4.1-flash-1214" in res.command
    assert "--yes" in res.command
    assert "--allow-agent-host" not in res.command
    assert "--ak" in res.command
    assert "record_terminal_session=false" in res.command

    codex = run_task(
        task_dir,
        agent="codex",
        effort="low",
        model="openai/custom-model",
        dry_run=True,
        root=project,
    )
    assert "--effort" in codex.command
    assert "low" in codex.command
    assert "openai/custom-model" in codex.command
    assert "skip_install=true" in codex.command
    assert "disable_web_search=true" in codex.command
    assert "chatgpt.com" in codex.command

    fake_home = tmp_path / "agy_home"
    tok_path = fake_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    tok_path.parent.mkdir(parents=True)
    _ = tok_path.write_text(
        '{"auth_method": "consumer", "token": {"access_token": "dummy-oauth-access"}}\n',
        encoding="utf-8",
    )
    tok_path.chmod(0o600)
    monkeypatch.setenv("HOME", str(fake_home))
    agy = run_task(
        task_dir,
        agent="agy",
        dry_run=True,
        root=project,
    )
    assert agy.returncode == 0
    assert "ria_agy:AntigravityOAuthCli" in agy.command
    assert "daily-cloudcode-pa.googleapis.com" in agy.command
    assert "skip_install=true" in agy.command
    assert "disable_web_search=false" in agy.command
    assert agy.env_keys == ("RIA_AGY_OAUTH_TOKEN_PATH",)

    oracle = run_task(
        task_dir,
        agent="oracle",
        dry_run=True,
        root=project,
    )
    assert oracle.command[oracle.command.index("-a") + 1] == "oracle"
