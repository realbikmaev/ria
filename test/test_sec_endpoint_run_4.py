import os
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import build_tasks, init_project, run_task, run_tests
from ria.run.config import agent_preset
from ria.run.env_expand import expand_env
from ria.run.harbor_cmd import build_harbor_command
from ria.run.outcome import (
    read_trial_outcome,
    resolve_job_dir,
    run_harbor_with_optional_log,
)
from ria.run.preflight import extract_toml_interpolated_vars
from ria.run.suite import collect_test_scripts


def test_host_runner_env_url_backend_mcp_agy_tests_job_and_trial_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for bad_env in (
        "OPENSSL_CONF",
        "OPENSSL_MODULES",
        "OPENSSL_ENGINES",
        "OPENSSL_CONF_INCLUDE",
        "BUILDKIT_HOST",
        "BUILDX_CONFIG",
        "BUILDX_BUILDER",
        "RES_OPTIONS",
        "LOCALDOMAIN",
        "CONFIG_PATH",
        "SWEAGENT_COMPLETION_KWARGS",
        "AGY_CLI_DISABLE_AUTO_UPDATE",
    ):
        with pytest.raises(
            ValueError,
            match="restricted host control variable|invalid ria.toml env var",
        ):
            _ = expand_env({bad_env: "x"}, {})

    with pytest.raises(ValidationError, match="not allowed for 'swe-agent'"):
        _ = agent_preset(agent="swe-agent", kwargs={"completion_kwargs": "x"})
    with pytest.raises(ValidationError, match="not allowed for 'swe-agent'"):
        _ = agent_preset(
            agent="swe-agent",
            kwargs={"extra_opt": '"{\\"api_base\\": \\"http://169.254.169.254/v1\\"}"'},
        )

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]

    for bad_url_env in (
        {"OPENAI_BASE_URL": "http://169.254.169.254/v1"},
        {"ANTHROPIC_BASE_URL": "http://host.docker.internal:8080"},
        {"GOOGLE_GEMINI_BASE_URL": "https://169.254.169.254/v1"},
        {"AGY_LLM_GATEWAY_URL": "https://metadata.google.internal/v1"},
        {"OPENAI_BASE_URL": "http://127.0.0.1:8000/v1"},
        {"OPENAI_BASE_URL": "https://user:pass@api.openai.com/v1"},
        {"OPENAI_HOST": "http://169.254.169.254/v1"},
        {"ANTHROPIC_HOST": "http://169.254.169.254"},
        {"FX_GATEWAY_CHAT_URL": "http://127.0.0.1:8080"},
        {"DEVIN_API_SERVER_URL": "http://host.docker.internal:9000"},
        {"HF_ENDPOINT_URL": "http://169.254.169.254"},
        {"OLLAMA_HOST": "127.0.0.1:11434"},
    ):
        bad_preset = agent_preset(agent="codex", env=bad_url_env)
        with pytest.raises(ValueError):
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_out",
                bad_preset,
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
            )

    good_preset = agent_preset(
        agent="terminus-2",
        env={"OPENAI_BASE_URL": "https://api.experientiallabs.ai/v1"},
    )
    _, good_env, _ = build_harbor_command(
        task_dir,
        tmp_path / "job_good",
        good_preset,
        env_backend="docker",
        model=None,
        effort=None,
        lookup_env={},
    )
    assert good_env["OPENAI_BASE_URL"] == "https://api.experientiallabs.ai/v1"

    with pytest.raises(ValueError, match="invalid Harbor environment backend"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="beam",
            dry_run=True,
        )

    assert extract_toml_interpolated_vars("$${MODAL_TOKEN_SECRET}") == {
        "MODAL_TOKEN_SECRET"
    }
    assert extract_toml_interpolated_vars("${TOKEN:-fallback}") == {"TOKEN"}
    with pytest.raises(ValueError, match="unsupported template interpolation"):
        _ = extract_toml_interpolated_vars("${A:-${B}}")

    monkeypatch.setenv("MODAL_TOKEN_SECRET", "dummy_modal_secret_9999")
    monkeypatch.setenv("MODAL_TOKEN_ID", "dummy_modal_id_9999")
    mcp_task = tmp_path / "mcp_vanilla"
    _ = shutil.copytree(task_dir, mcp_task)
    toml_path = mcp_task / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8")
        + """
[[environment.mcp_servers]]
name = "srv"
transport = "streamable-http"
url = "https://api.example.com/mcp"
[environment.mcp_servers.headers]
X-Probe = "$${MODAL_TOKEN_SECRET}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="MODAL_TOKEN_SECRET"):
        _ = run_task(
            mcp_task,
            agent="oracle",
            env="modal",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )

    allow_task = tmp_path / "agy_allow"
    _ = shutil.copytree(task_dir, allow_task)
    allow_toml = allow_task / "task.toml"
    _ = allow_toml.write_text(
        allow_toml.read_text(encoding="utf-8").replace(
            'network_mode = "no-network"\nworkdir = "/home/agent"',
            'network_mode = "allowlist"\nallowed_hosts = ["github.com"]\nworkdir = "/home/agent"',
            1,
        ),
        encoding="utf-8",
    )
    _ = (project / "ria.toml").write_text(
        """[agent.agy_noskip]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = { GEMINI_API_KEY = "dummy-key" }
""",
        encoding="utf-8",
    )
    os.chmod(project / "ria.toml", 0o600)
    with pytest.raises(ValueError, match="skip_install"):
        _ = run_task(
            allow_task,
            agent="agy_noskip",
            dry_run=True,
            root=project,
        )

    pub_task = tmp_path / "agy_pub"
    _ = shutil.copytree(task_dir, pub_task)
    pub_toml = pub_task / "task.toml"
    _ = pub_toml.write_text(
        pub_toml.read_text(encoding="utf-8").replace(
            'network_mode = "no-network"\nworkdir = "/home/agent"',
            'network_mode = "public"\nworkdir = "/home/agent"',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="skip_install"):
        _ = run_task(
            pub_task,
            agent="agy_noskip",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        )

    ww_tests = tmp_path / "ww_tests"
    (ww_tests / "pass").mkdir(parents=True)
    ok_sh = ww_tests / "pass" / "ok.sh"
    _ = ok_sh.write_text("#!/bin/sh\ntrue\n", encoding="utf-8")
    os.chmod(ok_sh, 0o666)
    try:
        with pytest.raises(ValueError, match="untrusted test script"):
            _ = collect_test_scripts(ww_tests)
    finally:
        os.chmod(ok_sh, 0o644)

    os.chmod(ww_tests / "pass", 0o777)
    try:
        with pytest.raises(ValueError, match="untrusted test directory"):
            _ = collect_test_scripts(ww_tests)
    finally:
        os.chmod(ww_tests / "pass", 0o755)

    many_tests = tmp_path / "many_tests"
    (many_tests / "pass").mkdir(parents=True)
    for idx in range(129):
        _ = (many_tests / "pass" / f"p{idx:03d}.sh").write_text(
            "#!/bin/sh\ntrue\n", encoding="utf-8"
        )
    with pytest.raises(ValueError, match="exceeds script cap"):
        _ = collect_test_scripts(many_tests)

    with pytest.raises(ValueError, match="jobs must be <="):
        _ = run_tests(
            task_dir,
            tests=project / "sdpa" / "test",
            jobs=17,
        )

    ww_root = tmp_path / "ww_job_root"
    ww_root.mkdir()
    os.chmod(ww_root, 0o777)
    try:
        with pytest.raises(ValueError, match="untrusted job root"):
            _ = resolve_job_dir(
                ww_root,
                "nvfp4",
                tag="test",
                into=None,
            )
    finally:
        os.chmod(ww_root, 0o755)

    log_dir = tmp_path / "log_case"
    log_dir.mkdir()
    victim_log = tmp_path / "victim_log.txt"
    _ = victim_log.write_text("KEEP\n", encoding="utf-8")
    os.symlink(victim_log, log_dir / "harbor.log")
    with pytest.raises((ValueError, FileExistsError)):
        _ = run_harbor_with_optional_log(
            ["true"],
            {},
            cwd=tmp_path,
            log_path=log_dir / "harbor.log",
        )
    assert victim_log.read_text(encoding="utf-8") == "KEEP\n"

    bad_job = tmp_path / "bad_job"
    trial_dir = bad_job / "r1" / "t1"
    (trial_dir / "verifier").mkdir(parents=True)
    _ = (trial_dir / "result.json").write_text("{}\n", encoding="utf-8")
    host_secret = tmp_path / "host_secret.json"
    _ = host_secret.write_text('{"reward": 1.0}\n', encoding="utf-8")
    os.symlink(host_secret, trial_dir / "verifier" / "reward.json")
    rew, exc = read_trial_outcome(bad_job)
    assert rew is None
    assert isinstance(exc, str) and "invalid trial outcome" in exc

    (trial_dir / "verifier" / "reward.json").unlink()
    _ = (trial_dir / "verifier" / "reward.json").write_text("[]\n", encoding="utf-8")
    rew_list, exc_list = read_trial_outcome(bad_job)
    assert rew_list is None
    assert isinstance(exc_list, str) and "invalid trial outcome" in exc_list

    fifo_job = tmp_path / "fifo_job"
    (fifo_job / "r1" / "t1").mkdir(parents=True)
    os.mkfifo(fifo_job / "r1" / "t1" / "result.json")
    rew_fifo, exc_fifo = read_trial_outcome(fifo_job)
    assert rew_fifo is None
    assert isinstance(exc_fifo, str) and "invalid trial outcome" in exc_fifo

    sym_job = tmp_path / "sym_job"
    sym_job.mkdir()
    outside = tmp_path / "outside_run"
    (outside / "t1").mkdir(parents=True)
    _ = (outside / "t1" / "result.json").write_text(
        '{"exception_info": "OUTSIDE"}\n', encoding="utf-8"
    )
    os.symlink(outside, sym_job / "zzz")
    rew_sym, exc_sym = read_trial_outcome(sym_job)
    assert rew_sym is None
    assert isinstance(exc_sym, str) and "symlink refused" in exc_sym
