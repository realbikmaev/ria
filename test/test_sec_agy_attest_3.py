import json
import os
import stat
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

from ria import build_tasks, init_project, run_task
from ria.run.config import agent_preset
from ria.run.harbor_cmd import build_harbor_command
from test.sec_helpers import fake_which


def test_agy_consumer_oauth_validation_conflicts_and_private_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]

    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    with pytest.raises(ValueError, match="AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 agy"):
        _ = run_task(
            task_dir,
            agent="agy",
            dry_run=True,
            root=project,
        )

    token_dir = tmp_path / "tok_home" / ".gemini" / "antigravity-cli"
    token_dir.mkdir(parents=True)
    secret_sentinel = "SECRET-OAUTH-REFRESH-SENTINEL-9999"
    valid_token = token_dir / "antigravity-oauth-token"
    _ = valid_token.write_text(
        json.dumps(
            {
                "auth_method": "consumer",
                "token": {
                    "access_token": "dummy-access",
                    "refresh_token": secret_sentinel,
                },
            }
        ),
        encoding="utf-8",
    )
    valid_token.chmod(0o600)

    sym_token = token_dir / "sym-token"
    os.symlink(valid_token, sym_token)
    _ = (project / "ria.toml").write_text(
        f"""[agent.agy_sym]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = {{ AGY_OAUTH_TOKEN_PATH = "{sym_token}" }}
kwargs = {{ skip_install = true }}

[agent.agy_trav]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = {{ AGY_OAUTH_TOKEN_PATH = "{token_dir}/../antigravity-cli/antigravity-oauth-token" }}
kwargs = {{ skip_install = true }}

[agent.agy_custom]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = {{ AGY_OAUTH_TOKEN_PATH = "{valid_token}" }}
kwargs = {{ skip_install = true }}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_task(
            task_dir,
            agent="agy_sym",
            dry_run=True,
            root=project,
        )
    with pytest.raises(ValueError, match="invalid AGY_OAUTH_TOKEN_PATH"):
        _ = run_task(
            task_dir,
            agent="agy_trav",
            dry_run=True,
            root=project,
        )

    actual_uid = os.lstat(valid_token).st_uid
    foreign_euid = 0 if actual_uid != 0 else 1000
    monkeypatch.setattr(
        os,
        "geteuid",
        lambda: foreign_euid,
    )
    with pytest.raises(ValueError, match="untrusted"):
        _ = run_task(
            task_dir,
            agent="agy_custom",
            dry_run=True,
            root=project,
        )
    monkeypatch.undo()

    for bad_payload in (
        f"not-json-{secret_sentinel}",
        "[]",
        json.dumps({"auth_method": "gcp", "token": {"access_token": secret_sentinel}}),
        json.dumps({"auth_method": "consumer", "token": {}}),
    ):
        bad_file = token_dir / "bad-token"
        _ = bad_file.write_text(bad_payload, encoding="utf-8")
        bad_file.chmod(0o600)
        bad_preset = agent_preset(
            agent="antigravity-cli",
            model="google/gemini-4-neon",
            env={"AGY_OAUTH_TOKEN_PATH": str(bad_file)},
            kwargs={"skip_install": True},
        )
        with pytest.raises(ValueError) as exc_info:
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_bad_tok",
                bad_preset,
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
            )
        assert secret_sentinel not in str(exc_info.value)

    for conflict_key, conflict_val in (
        ("GEMINI_API_KEY", "dummy-key"),
        ("GOOGLE_API_KEY", "dummy-key"),
        ("AGY_ADC_AUTH", "true"),
        ("AGY_LLM_GATEWAY_URL", "https://api.example.com/v1"),
    ):
        conflict_preset = agent_preset(
            agent="antigravity-cli",
            model="google/gemini-4-neon",
            env={
                "AGY_OAUTH_TOKEN_PATH": str(valid_token),
                conflict_key: conflict_val,
            },
            kwargs={"skip_install": True},
        )
        with pytest.raises(ValueError, match="conflicts with"):
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_conflict",
                conflict_preset,
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
            )

    seen_cmd: list[str] = []
    seen_env: dict[str, str] = {}
    staged_adapter_info: list[tuple[int, int, str]] = []

    def fake_live_run(
        cmd: list[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        stdin: object = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = (cwd, check)
        assert stdin == subprocess.DEVNULL
        seen_cmd.extend(cmd)
        if env is not None:
            seen_env.update(env)
            py_path = Path(env["PYTHONPATH"])
            adapter_py = py_path / "ria_agy" / "agy.py"
            shell_py = py_path / "ria_agy" / "agy_shell.py"
            staged_adapter_info.append(
                (
                    stat.S_IMODE(os.lstat(py_path).st_mode),
                    stat.S_IMODE(os.lstat(adapter_py).st_mode),
                    adapter_py.read_text(encoding="utf-8")
                    + "\n"
                    + shell_py.read_text(encoding="utf-8"),
                )
            )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.execute.subprocess.run", fake_live_run)
    live_res = run_task(
        task_dir,
        agent="agy_custom",
        dry_run=False,
        root=project,
    )
    assert live_res.returncode == 0
    assert seen_cmd[seen_cmd.index("-a") + 1] == "ria_agy:AntigravityOAuthCli"
    assert "AGY_OAUTH_TOKEN_PATH" not in seen_env
    assert "AGY_FORCE_OAUTH" not in seen_env
    assert seen_env["RIA_AGY_OAUTH_TOKEN_PATH"] == str(valid_token.resolve())
    assert secret_sentinel not in " ".join(seen_cmd)
    assert all(secret_sentinel not in val for val in seen_env.values())
    assert len(staged_adapter_info) == 1
    dir_mode, file_mode_val, adapter_src = staged_adapter_info[0]
    assert dir_mode == 0o700
    assert file_mode_val == 0o600
    assert "build_antigravity_oauth_cls" in adapter_src
    assert "CLOUD_CODE_URL" in adapter_src
    _ = compile(
        adapter_src,
        "ria_agy.py",
        "exec",
    )
