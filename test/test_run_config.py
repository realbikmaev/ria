import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

from ria import build_tasks, init_project, load_config, run_task
from ria.ria import ria
from ria.run.config import find_project_root, read_task_id, sanitize_dotenv_for_host
from ria.run.env_expand import expand_env
from test.run_helpers import fake_which, write_fake_task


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
    os.chmod(project / ".env", 0o600)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("EXPERIENTIAL_LABS_TOKEN", raising=False)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-super-secret")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "modal-super-secret")
    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.outcome.subprocess.run", fake_run)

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
    os.chmod(project / ".env", 0o600)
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
