import os
import subprocess
import sys
import tomllib
import types
from pathlib import Path
from typing import cast

import pytest

from ria import init_project
from ria.parse.agent_lock import antigravity_binary_sha256
from test.sec_helpers import commands_for_role, write_minimal_task


def test_agy_oauth_identity_custody_cleanup_order_and_empty_metadata_ria(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import shlex
    from collections.abc import Callable, Coroutine

    from ria.agent.agy import (
        build_antigravity_oauth_cls,
        read_attr,
    )
    from ria.agent.agy_shell import (
        no_python_sentinel,
        render_pinned_token_action_command,
        render_pre_upload_agy_attest_command,
        root_safe_path_prefix,
        validate_remote_agent_identity,
    )
    from ria.policy.strict_bundle import collect_strict_task_violations

    assert validate_remote_agent_identity(0, "1000\t1000\t/home/agent\n") == (
        1000,
        1000,
        "/home/agent",
    )
    for bad_rc, bad_out in (
        (1, "1000\t1000\t/home/agent\n"),
        (0, "0\t1000\t/home/agent\n"),
        (0, "1000\t0\t/home/agent\n"),
        (0, "500\t1000\t/home/agent\n"),
        (0, "65534\t65534\t/home/agent\n"),
        (0, "1000\t1000\t/\n"),
        (0, "1000\t1000\t/home/../etc\n"),
        (0, "1000\t1000\t/home/agent/\n"),
        (0, "1000\t1000\t/home/agent\n/etc\n"),
        (0, "1000\t1000\t/home/agent\x1b[31m\n"),
    ):
        with pytest.raises(ValueError):
            _ = validate_remote_agent_identity(bad_rc, bad_out)

    pre_attest = render_pre_upload_agy_attest_command(
        antigravity_binary_sha256, remote_home="/home/agent"
    )
    assert pre_attest.startswith(root_safe_path_prefix)

    victim_dir = (tmp_path / "victim_etc").resolve()
    victim_dir.mkdir(mode=0o700)
    victim_tok = victim_dir / "antigravity-oauth-token"
    _ = victim_tok.write_text("keep-victim\n", encoding="utf-8")
    sym_home = (tmp_path / "sym_home").resolve()
    (sym_home / ".gemini").mkdir(parents=True)
    os.symlink(victim_dir, sym_home / ".gemini" / "antigravity-cli")
    cleanup_cmd = render_pinned_token_action_command(
        str(sym_home),
        uid=os.getuid(),
        gid=os.getgid(),
        action="cleanup",
    )
    assert cleanup_cmd.startswith(root_safe_path_prefix)
    assert "/usr/local/bin/python3" in cleanup_cmd
    assert no_python_sentinel in cleanup_cmd
    py_suffix = cleanup_cmd.split('"$py" -I -c ', 1)[1]
    cleanup_proc = subprocess.run(
        ["/bin/sh", "-c", f"{shlex.quote(sys.executable)} -I -c {py_suffix}"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cleanup_proc.returncode != 0
    assert victim_tok.read_text(encoding="utf-8") == "keep-victim\n"

    real_home = (tmp_path / "real_home").resolve()
    tok_dir = real_home / ".gemini" / "antigravity-cli"
    tok_dir.mkdir(parents=True)
    tok_dir.chmod(0o700)
    real_tok = tok_dir / "antigravity-oauth-token"
    _ = real_tok.write_text("secret-token\n", encoding="utf-8")
    real_cleanup = render_pinned_token_action_command(
        str(real_home),
        uid=os.getuid(),
        gid=os.getgid(),
        action="cleanup",
    )
    real_py_suffix = real_cleanup.split('"$py" -I -c ', 1)[1]
    real_proc = subprocess.run(
        ["/bin/sh", "-c", f"{shlex.quote(sys.executable)} -I -c {real_py_suffix}"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert real_proc.returncode == 0
    assert not real_tok.exists()

    events: list[tuple[str, str]] = []

    class fake_res:
        def __init__(
            self,
            return_code: int = 0,
            stdout: str = "",
        ) -> None:
            self.return_code: int = return_code
            self.stdout: str = stdout

    class fake_logger:
        def debug(self, msg: str) -> None:
            _ = msg

    class fake_options:
        reasoning_effort: str | None = None

    class fake_env:
        async def upload_file(
            self,
            src: Path,
            dst: str,
        ) -> None:
            _ = src
            events.append(("upload", dst))

    def parse_model_name(self: object, name: str) -> tuple[str | None, str | None]:
        _ = self
        prov, _, mod = name.partition("/")
        return prov, mod

    def forwarded_cli_env(self: object) -> dict[str, str]:
        _ = self
        return {}

    def build_register_skills_command(self: object) -> str | None:
        _ = self
        return None

    def build_settings_command(
        self: object,
        model: str | None,
        *,
        register_model: bool = False,
        activate_mcp: bool = False,
    ) -> str:
        _ = (self, model, register_model, activate_mcp)
        return "true settings"

    def parse_known_models(self: object, stdout: str) -> list[str]:
        _ = (self, stdout)
        return ["gemini-3-flash"]

    def model_is_known(
        self: object,
        model: str,
        known: list[str],
    ) -> bool:
        _ = self
        return model in known

    def build_cli_flags(self: object) -> str:
        _ = self
        return ""

    def build_collect_trajectory_command(self: object, *, scoped: bool) -> str:
        _ = (self, scoped)
        return "COLLECT_TRAJECTORY"

    async def exec_as_agent(
        self: object,
        environment: object,
        *,
        command: str,
        env: object = None,
        timeout_sec: object = None,
    ) -> fake_res:
        _ = (self, environment, env, timeout_sec)
        events.append(("agent", command))
        if '"$(id -u)"' in command:
            return fake_res(0, "1000\t1000\t/home/agent\n")
        return fake_res(0, "")

    async def exec_as_root(
        self: object,
        environment: object,
        *,
        command: str,
    ) -> fake_res:
        _ = (self, environment)
        events.append(("root", command))
        if "sys.exit(0)" in command:
            return fake_res(0, f"{no_python_sentinel}\n")
        return fake_res(0, "")

    fake_base = type(
        "fake_base",
        (),
        {
            "model_name": "gemini/gemini-3-flash",
            "skip_model_parsing": False,
            "logger": fake_logger(),
            "options": fake_options(),
            "build_cli_flags": build_cli_flags,
            "exec_as_agent": exec_as_agent,
            "exec_as_root": exec_as_root,
            "_parse_model_name": parse_model_name,
            "_forwarded_cli_env": forwarded_cli_env,
            "_build_register_skills_command": build_register_skills_command,
            "_build_settings_command": build_settings_command,
            "_parse_known_models": parse_known_models,
            "_model_is_known": model_is_known,
            "_build_collect_trajectory_command": build_collect_trajectory_command,
            "_MODEL_LIST_TIMEOUT_SEC": 5,
            "_PRINT_TIMEOUT": 60,
            "_STDERR_LOG_FILENAME": "stderr.log",
            "_STREAM_LOG_FILENAME": "stream.log",
            "_STDERR_REPLAY_BYTES": 1024,
            "_RUN_MARKER": "/tmp/run.marker",
        },
    )

    def identity(val: object) -> object:
        return val

    fake_auth = types.ModuleType("harbor.agents.agent_auth_resolution")
    fake_auth.__dict__["without_inferred_endpoint"] = identity
    fake_agy = types.ModuleType("harbor.agents.installed.antigravity_cli")
    fake_agy.__dict__["AntigravityCli"] = fake_base
    fake_base_mod = types.ModuleType("harbor.agents.installed.base")
    fake_base_mod.__dict__["with_prompt_template"] = identity

    monkeypatch.setitem(
        sys.modules,
        "harbor.agents.agent_auth_resolution",
        fake_auth,
    )
    monkeypatch.setitem(
        sys.modules,
        "harbor.agents.installed.antigravity_cli",
        fake_agy,
    )
    monkeypatch.setitem(
        sys.modules,
        "harbor.agents.installed.base",
        fake_base_mod,
    )
    build_antigravity_oauth_cls.cache_clear()

    host_tok = tmp_path / "host_oauth_tok"
    _ = host_tok.write_text('{"token":{}}\n', encoding="utf-8")
    monkeypatch.setenv("RIA_AGY_OAUTH_TOKEN_PATH", str(host_tok))
    monkeypatch.setenv(
        "RIA_AGY_BINARY_SHA256",
        ",".join(
            f"{arch}:{libc}={sha}"
            for (arch, libc), sha in antigravity_binary_sha256.items()
        ),
    )

    oauth_cls = build_antigravity_oauth_cls()
    inst = cast(object, oauth_cls())
    run_coro = cast(
        Callable[[str, object, object], Coroutine[object, object, None]],
        read_attr(inst, "run"),
    )
    asyncio.run(
        run_coro(
            "solve task",
            fake_env(),
            object(),
        )
    )

    root_cmds = commands_for_role(events, "root")
    assert root_cmds
    assert all(cmd.startswith(root_safe_path_prefix) for cmd in root_cmds)
    assert not any("rm -f" in cmd for cmd in root_cmds)
    agent_cmds = commands_for_role(events, "agent")
    assert any("/usr/local/bin/agy models" in cmd for cmd in agent_cmds)
    assert any(
        "/usr/local/bin/agy --dangerously-skip-permissions" in cmd for cmd in agent_cmds
    )
    assert not any("$HOME/.local/bin/agy" in cmd for cmd in agent_cmds)

    cleanup_idx = next(
        idx
        for idx, (role, cmd) in enumerate(events)
        if role == "agent"
        and "rm -f -- /home/agent/.gemini/antigravity-cli/antigravity-oauth-token"
        in cmd
    )
    collect_idx = next(
        idx
        for idx, (role, cmd) in enumerate(events)
        if role == "agent" and cmd == "COLLECT_TRAJECTORY"
    )
    assert cleanup_idx < collect_idx

    build_antigravity_oauth_cls.cache_clear()

    project = init_project("sdpa", into=tmp_path)
    empty_ria_task = write_minimal_task(
        project,
        "empty_meta_ria",
        include_baked_agents=False,
    )
    toml_path = empty_ria_task / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8") + "\n[metadata.ria]\n",
        encoding="utf-8",
    )
    violations = collect_strict_task_violations(
        empty_ria_task, tomllib.loads(toml_path.read_text(encoding="utf-8"))
    )
    assert any("[metadata.ria] must specify 'agents'" in v for v in violations)
