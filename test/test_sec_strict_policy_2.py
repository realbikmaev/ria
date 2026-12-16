import shutil
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import build_tasks, init_project, run_task
from ria.run.config import agent_preset
from test.sec_helpers import pinned_image


def test_strict_preset_agent_and_kwargs_allowlist(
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
    fake_home = tmp_path / "agy_oauth_home"
    tok_path = fake_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    tok_path.parent.mkdir(parents=True)
    _ = tok_path.write_text(
        '{"auth_method": "consumer", "token": {"access_token": "dummy-oauth-1234"}}\n',
        encoding="utf-8",
    )
    tok_path.chmod(0o600)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gem-1234")
    monkeypatch.setenv("EXPERIENTIAL_LABS_TOKEN", "dummy-xpl-1234")

    for preset_name in ("codex", "claude", "agy", "deepseek"):
        assert (
            run_task(
                task_dir,
                agent=preset_name,
                dry_run=True,
                root=project,
            ).returncode
            == 0
        )

    _ = (project / "ria.toml").write_text(
        """[agent.third_party]
agent = "goose"
model = "openai/gpt-6.2-sol"
kwargs = { max_steps = 20, temperature = "0.2" }

[agent.claude_ok_kw]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"
kwargs = { skip_install = true, reasoning_effort = "high", disable_web_search = true, max_turns = 25 }

[agent.term_ok_kw]
agent = "terminus-2"
model = "openai/gpt-6.2-sol"
kwargs = { record_terminal_session = false, max_episodes = 40, parser_name = "json", disable_web_search = true, collect_rollout_details = true }
""",
        encoding="utf-8",
    )

    assert (
        run_task(
            task_dir,
            agent="claude_ok_kw",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )
    assert (
        run_task(
            task_dir,
            agent="term_ok_kw",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )

    with pytest.raises(ValueError, match="not allowed in strict mode"):
        _ = run_task(
            task_dir,
            agent="third_party",
            dry_run=True,
            root=project,
        )

    bad_kw_cases: tuple[tuple[str, dict[str, str | int | float | bool]], ...] = (
        ("codex", {"skip_install": True, "extra_opt": "1"}),
        ("codex", {"skip-install": True}),
        ("terminus-2", {"skip_install": True}),
        ("claude-code", {"model_api_key_name": "MODAL_TOKEN_SECRET"}),
        ("goose", {"model_api_key_name": "MODAL_TOKEN_SECRET"}),
        ("claude-code", {"version": "2.0.0 || touch /tmp/pwn"}),
        ("codex", {"skip_install": "true"}),
        ("claude-code", {"max_turns": 0}),
        ("claude-code", {"reasoning_effort": "bogus"}),
        ("terminus-2", {"parser_name": "yaml"}),
        ("goose", {"temperature": "bad value; rm -rf /"}),
    )
    for bad_agent_name, bad_kw in bad_kw_cases:
        with pytest.raises(ValidationError):
            _ = agent_preset(agent=bad_agent_name, kwargs=bad_kw)

    assert (
        run_task(
            task_dir,
            agent="third_party",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        ).returncode
        == 0
    )


def test_mcp_servers_banned_in_strict_and_vanilla(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    base_task = built.written[0]
    base_toml = (base_task / "task.toml").read_text(encoding="utf-8")

    banned_cases: list[tuple[str, str]] = [
        (
            "env_stdio",
            base_toml
            + """
[[environment.mcp_servers]]
name = "local-stdio"
transport = "stdio"
command = "python3"
args = ["-m", "mcp_tool"]
""",
        ),
        (
            "env_http",
            base_toml
            + """
[[environment.mcp_servers]]
name = "public-sse"
transport = "streamable-http"
url = "https://api.example.com/mcp"
""",
        ),
        (
            "env_malformed",
            base_toml.replace(
                "[environment]\n",
                "[environment]\nmcp_servers = {}\n",
                1,
            ),
        ),
        (
            "ver_env_nonempty",
            base_toml
            + """
[[verifier.environment.mcp_servers]]
name = "v"
url = "https://api.example.com/mcp"
""",
        ),
        ("root_mcp", "mcp_servers = []\n" + base_toml),
        (
            "agent_mcp",
            base_toml.replace(
                "[agent]\n",
                "[agent]\nmcp_servers = []\n",
                1,
            ),
        ),
        (
            "verifier_mcp",
            base_toml.replace(
                "[verifier]\n",
                "[verifier]\nmcp_servers = []\n",
                1,
            ),
        ),
        ("solution_mcp", base_toml + "\n[solution]\nmcp_servers = []\n"),
        ("step_root_mcp", base_toml + "\n[[steps]]\nmcp_servers = []\n"),
        (
            "step_env_mcp",
            base_toml + "\n[[steps]]\n[steps.environment]\nmcp_servers = []\n",
        ),
    ]
    for case_name, bad_toml in banned_cases:
        bad_dir = tmp_path / f"ban_mcp_{case_name}"
        _ = shutil.copytree(base_task, bad_dir)
        _ = (bad_dir / "task.toml").write_text(bad_toml, encoding="utf-8")
        for allow_vanilla in (False, True):
            with pytest.raises(ValueError, match="mcp_servers"):
                _ = run_task(
                    bad_dir,
                    agent="oracle",
                    dry_run=True,
                    root=project,
                    dangerously_allow_vanilla_tasks=allow_vanilla,
                )

    for idx, section in enumerate(("[environment]\n", "[verifier.environment]\n")):
        empty_dir = tmp_path / f"empty_mcp_{idx}"
        _ = shutil.copytree(base_task, empty_dir)
        _ = (empty_dir / "task.toml").write_text(
            base_toml.replace(
                section,
                section + "mcp_servers = []\n",
                1,
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unsupported key"):
            _ = run_task(
                empty_dir,
                agent="oracle",
                dry_run=True,
                root=project,
            )
        assert (
            run_task(
                empty_dir,
                agent="oracle",
                dry_run=True,
                root=project,
                dangerously_allow_vanilla_tasks=True,
            ).returncode
            == 0
        )


def test_extra_toml_requires_dangerously_allow_extra_toml(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_py = tmp_path / "extra_task.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa_extra(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "nvfp4 extra toml test"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("{pinned_image}"))
        return harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            extra_toml={{"environment": {{"build_timeout_sec": 300}}}},
        )

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dangerously-allow-extra-toml"):
        _ = build_tasks(
            str(task_py),
            into=tmp_path / "out_denied",
            lint=False,
        )

    _ = capsys.readouterr()
    built = build_tasks(
        str(task_py),
        into=tmp_path / "out_allowed",
        lint=False,
        dangerously_allow_extra_toml=True,
    )
    err = capsys.readouterr().err
    assert "WARNING: --dangerously-allow-extra-toml enabled for nvfp4" in err
    assert "environment" in err
    parsed = tomllib.loads((built.written[0] / "task.toml").read_text(encoding="utf-8"))
    assert parsed["environment"]["build_timeout_sec"] == 300

    bad_task_py = tmp_path / "extra_protected.py"
    _ = bad_task_py.write_text(
        task_py.read_text(encoding="utf-8").replace(
            'extra_toml={"environment": {"build_timeout_sec": 300}}',
            'extra_toml={"agent": {"user": "root"}}',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="protected task.toml"):
        _ = build_tasks(
            str(bad_task_py),
            into=tmp_path / "out_bad",
            lint=False,
            dangerously_allow_extra_toml=True,
        )
