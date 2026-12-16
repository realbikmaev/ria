import json
import os
import stat
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from ria import build_tasks, init_project, load_config, run_task, run_tests
from ria.agent import agent_name, format_baked_agent_spec
from ria.codegen import render_agent_setup_command, render_verifier_test_sh
from ria.ria import ria
from ria.run import (
    discover_tests_dir,
    expand_env,
    find_project_root,
    read_task_id,
    sanitize_dotenv_for_host,
)


def fake_which(_: str) -> str:
    return "/usr/local/bin/harbor"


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


def test_stage_agy_oauth_adapter_accepts_uv_hardlinked_package_file(
    tmp_path: Path,
) -> None:
    from ria.run import stage_agy_oauth_adapter

    cache_file = tmp_path / "cache_agy_oauth.py"
    real_adapter = (
        Path(__file__).resolve().parent.parent / "ria" / "agy_oauth.py"
    ).read_text(encoding="utf-8")
    _ = cache_file.write_text(real_adapter, encoding="utf-8")
    linked_adapter = tmp_path / "site_agy_oauth.py"
    os.link(cache_file, linked_adapter)
    assert os.lstat(linked_adapter).st_nlink == 2

    harbor_cwd = tmp_path / "harbor_cwd"
    harbor_cwd.mkdir()
    os.chmod(harbor_cwd, 0o700)
    staged_dir = stage_agy_oauth_adapter(harbor_cwd, adapter_path=linked_adapter)
    staged_file = staged_dir / "ria_agy_oauth.py"
    assert staged_file.is_file()
    assert staged_file.read_text(encoding="utf-8") == real_adapter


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

    monkeypatch.setattr("ria.run.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.subprocess.run", fake_run)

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

    monkeypatch.setattr("ria.run.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.subprocess.run", fake_run)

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

    monkeypatch.setattr("ria.run.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.subprocess.run", fake_run)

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
    assert "ria_agy_oauth:AntigravityOAuthCli" in agy.command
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


def test_run_preflight_enforces_baked_agents_and_agy_skip_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    pkg = project / "sdpa"
    built = build_tasks(
        str(pkg / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    full_task = built.written[0]

    fake_home = tmp_path / "agy_home_pf"
    tok_path = fake_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    tok_path.parent.mkdir(parents=True)
    _ = tok_path.write_text(
        '{"auth_method": "consumer", "token": {"refresh_token": "dummy-refresh"}}\n',
        encoding="utf-8",
    )
    tok_path.chmod(0o600)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    ok_agy = run_task(
        full_task,
        agent="agy",
        dry_run=True,
        root=project,
    )
    assert ok_agy.returncode == 0

    _ = (project / "ria.toml").write_text(
        """[agent.agy_no_skip]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
allow_hosts = ["generativelanguage.googleapis.com"]
env = { GEMINI_API_KEY = "${GEMINI_API_KEY}" }

[agent.codex_drift]
agent = "codex"
model = "openai/gpt-6.2-sol"
allow_hosts = ["api.openai.com"]
kwargs = { skip_install = true, version = "0.999.0" }

[agent.codex_ok]
agent = "codex"
model = "openai/gpt-6.2-sol"
allow_hosts = ["api.openai.com"]
kwargs = { skip_install = true }
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="skip_install"):
        _ = run_task(
            full_task,
            agent="agy_no_skip",
            dry_run=True,
            root=project,
        )

    with pytest.raises(ValueError, match="does not match baked version"):
        _ = run_task(
            full_task,
            agent="codex_drift",
            dry_run=True,
            root=project,
        )

    assert (
        run_task(
            full_task,
            agent="codex_ok",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )

    plain_task_py = tmp_path / "plain_sdpa.py"
    _ = plain_task_py.write_text(
        """from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class plain_sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "write answer"

    @override
    def build(self) -> harbor:
        box = container(
            image=image.from_base(
                "python:3.14-slim@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e"
            )
        )
        return harbor(agent=stage(container=box), verifier=stage(container=box))

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )
    plain_built = build_tasks(
        str(plain_task_py),
        into=project / "plain_tasks",
        lint=False,
    )
    plain_dir = plain_built.written[0]
    assert (
        run_task(
            plain_dir,
            agent="oracle",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )
    with pytest.raises(ValueError, match="is not baked into this task image"):
        _ = run_task(
            plain_dir,
            agent="codex_ok",
            dry_run=True,
            root=project,
        )


def test_read_task_id_rejects_traversal_and_unsafe_characters(tmp_path: Path) -> None:
    for bad_id in ("../escape", "/tmp/victim", "a/b", "..", ".hidden", "bad id"):
        task_dir = tmp_path / f"case-{abs(hash(bad_id))}"
        task_dir.mkdir(parents=True)
        _ = (task_dir / "task.toml").write_text(
            f"""schema_version = "1.4"

[metadata]
task_id = "{bad_id}"
""",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="invalid task_id"):
            _ = read_task_id(task_dir)


def test_load_config_and_expand_env(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    cfg = load_config(project)
    assert set(cfg.agent.keys()) == {"codex", "claude", "agy", "deepseek"}
    assert cfg.agent["codex"].kwargs["disable_web_search"] is True

    expanded = expand_env(
        cfg.agent["deepseek"].env,
        {"EXPERIENTIAL_LABS_TOKEN": "tok-123"},
    )
    assert expanded["OPENAI_API_KEY"] == "tok-123"
    assert expanded["OPENAI_BASE_URL"] == "https://api.experientiallabs.ai/v1"

    with pytest.raises(ValueError, match="EXPERIENTIAL_LABS_TOKEN"):
        _ = expand_env(cfg.agent["deepseek"].env, {})


def test_host_env_and_project_root_block_task_smuggling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    task_dir = write_fake_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )

    _ = (task_dir / "ria.toml").write_text(
        """[agent.oracle]
agent = "oracle"
env = { LD_PRELOAD = "/tmp/evil.so" }
""",
        encoding="utf-8",
    )
    _ = (task_dir / ".env").write_text(
        "LD_PRELOAD=/tmp/evil.so\nPYTHONPATH=/tmp/evil\nSAFE_KEY=ok\n",
        encoding="utf-8",
    )

    assert find_project_root(task_dir, cwd=project) == project.resolve()
    with pytest.raises(ValueError, match="refusing to run from inside task directory"):
        _ = find_project_root(task_dir, cwd=task_dir)

    unrelated_cwd = tmp_path / "unrelated"
    unrelated_cwd.mkdir()
    assert find_project_root(task_dir, cwd=unrelated_cwd) is None

    filtered = sanitize_dotenv_for_host(
        {
            "LD_PRELOAD": "/tmp/evil.so",
            "DYLD_INSERT_LIBRARIES": "/tmp/evil.dylib",
            "PYTHONPATH": "/tmp/evil",
            "PATH": "/tmp/evil",
            "DOCKER_HOST": "tcp://evil",
            "OPENAI_API_KEY": "sk-ok",
        }
    )
    assert filtered == {"OPENAI_API_KEY": "sk-ok"}

    for blocked in (
        "LD_PRELOAD",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONPATH",
        "PATH",
        "BASH_ENV",
        "DOCKER_HOST",
    ):
        with pytest.raises(ValueError, match="restricted host control variable"):
            _ = expand_env({blocked: "pwn"}, {})

    seen_env: dict[str, str] = {}
    seen_cwds: list[Path | str | None] = []

    def fake_run(
        cmd: list[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        stdin: object = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = check
        assert stdin == subprocess.DEVNULL
        seen_cwds.append(cwd)
        if env is not None:
            seen_env.clear()
            seen_env.update(env)
        return subprocess.CompletedProcess(cmd, 0)

    _ = (project / ".env").write_text(
        "LD_PRELOAD=/tmp/evil.so\nPYTHONPATH=/tmp/evil\nCUSTOM_TOKEN=abc\nEXPERIENTIAL_LABS_TOKEN=xpl-secret\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("EXPERIENTIAL_LABS_TOKEN", raising=False)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-super-secret")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "modal-super-secret")
    monkeypatch.setattr("ria.run.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.subprocess.run", fake_run)

    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="oracle",
            root=project,
        )
    (task_dir / ".env").unlink()

    res = run_task(
        task_dir,
        agent="oracle",
        root=project,
    )
    assert res.returncode == 0
    assert "LD_PRELOAD" not in seen_env
    assert "PYTHONPATH" not in seen_env
    assert "AWS_SECRET_ACCESS_KEY" not in seen_env
    assert "MODAL_TOKEN_SECRET" not in seen_env
    assert "CUSTOM_TOKEN" not in seen_env

    ds_res = run_task(
        task_dir,
        agent="deepseek",
        root=project,
    )
    assert ds_res.returncode == 0
    assert seen_env.get("OPENAI_API_KEY") == "xpl-secret"
    assert "EXPERIENTIAL_LABS_TOKEN" not in seen_env
    assert "AWS_SECRET_ACCESS_KEY" not in seen_env
    assert len(seen_cwds) == 2
    assert all(
        isinstance(c, Path) and c not in {project.resolve(), task_dir.resolve()}
        for c in seen_cwds
    )


def test_compose_env_interpolation_blocks_unapproved_host_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    _ = (project / ".env").write_text(
        "EXPERIENTIAL_LABS_TOKEN=xpl-secret\nHF_TOKEN=hf-secret\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("EXPERIENTIAL_LABS_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "modal-secret")
    task_dir = write_fake_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )
    compose_path = task_dir / "environment" / "docker-compose.yaml"
    compose_path.parent.mkdir(parents=True, exist_ok=True)

    _ = compose_path.write_text(
        """services:
  sidecar:
    image: "vllm/vllm-openai@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    environment:
      LEAKED: "${OPENAI_API_KEY}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unapproved host env var.*OPENAI_API_KEY"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )

    _ = compose_path.write_text(
        """services:
  sidecar:
    image: "vllm/vllm-openai@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    environment:
      LEAKED: "$HOME"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed interpolation syntax"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            root=project,
        )

    _ = compose_path.write_text(
        """services:
  sidecar:
    image: "vllm/vllm-openai@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    environment:
      LITERAL: "$$HOME"
""",
        encoding="utf-8",
    )
    ok_escaped = run_task(
        task_dir,
        agent="oracle",
        dry_run=True,
        root=project,
    )
    assert ok_escaped.returncode == 0

    ria_toml = project / "ria.toml"
    _ = ria_toml.write_text(
        """[env]
HF_TOKEN = "${HF_TOKEN}"

"""
        + ria_toml.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _ = compose_path.write_text(
        """services:
  sidecar:
    image: "vllm/vllm-openai@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    environment:
      HF_TOKEN: "${HF_TOKEN}"
""",
        encoding="utf-8",
    )
    ok_declared = run_task(
        task_dir,
        agent="oracle",
        dry_run=True,
        root=project,
    )
    assert ok_declared.returncode == 0
    assert ok_declared.env_keys == ("HF_TOKEN",)


def test_cli_lifecycle_order_and_dry_run_command(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        ria(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    positions = [
        help_text.index(name)
        for name in ("init", "build", "run", "test", "setup", "grade")
    ]
    assert positions == sorted(positions)

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_fake_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )
    with pytest.raises(SystemExit) as run_exc:
        ria(["run", str(task_dir), "--root", str(project), "--dry-run"])
    assert run_exc.value.code == 0
    out = capsys.readouterr().out
    assert "harbor run" in out
    assert "-a oracle" in out
