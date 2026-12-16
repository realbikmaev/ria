import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

from ria import init_project
from ria.build.emit import run_harbor_lint
from ria.core.exec_bin import (
    build_minimal_tool_env,
    sanitize_path_env,
    validate_trusted_executable_path,
)
from ria.run.config import (
    load_config,
    load_dotenv_map,
)
from ria.run.harbor_cmd import (
    require_harbor_cli,
    select_harbor_host_env,
)
from test.sec_helpers import (
    fake_which,
    write_minimal_task,
)


def test_daybreak_sec003_trusted_harbor_bin_and_scrubbed_lint_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert sanitize_path_env(":.:rel/bin:/usr/bin::/bin") == "/usr/bin:/bin"

    writable_dir = tmp_path / "writable_bin"
    writable_dir.mkdir()
    os.chmod(writable_dir, 0o777)
    bad_harbor = writable_dir / "harbor"
    _ = bad_harbor.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(bad_harbor, 0o755)
    with pytest.raises(ValueError, match="untrusted"):
        _ = validate_trusted_executable_path(str(bad_harbor), context="harbor CLI")

    good_dir = tmp_path / "trusted_bin"
    good_dir.mkdir()
    os.chmod(good_dir, 0o755)
    ww_bin = good_dir / "harbor"
    _ = ww_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(ww_bin, 0o777)
    with pytest.raises(ValueError, match="untrusted"):
        _ = validate_trusted_executable_path(str(ww_bin), context="harbor CLI")

    os.chmod(ww_bin, 0o755)
    resolved = validate_trusted_executable_path(str(ww_bin), context="harbor CLI")
    assert Path(resolved).is_absolute()
    assert Path(resolved).name == "harbor"

    trusted_dir_link = tmp_path / "usr_merge_bin"
    os.symlink(good_dir, trusted_dir_link)
    assert (
        validate_trusted_executable_path(
            str(trusted_dir_link / "harbor"), context="harbor CLI"
        )
        == resolved
    )

    rel_bin_dir = tmp_path / "rel_link_dir"
    rel_bin_dir.mkdir()
    os.chmod(rel_bin_dir, 0o755)
    rel_harbor = rel_bin_dir / "harbor"
    os.symlink("../trusted_bin/harbor", rel_harbor)
    assert (
        validate_trusted_executable_path(str(rel_harbor), context="harbor CLI")
        == resolved
    )

    with pytest.raises(ValueError, match="must name a file"):
        _ = validate_trusted_executable_path(f"{ww_bin}/", context="harbor CLI")

    bad_dir_link = tmp_path / "bad_merge_bin"
    os.symlink(writable_dir, bad_dir_link)
    with pytest.raises(ValueError, match="untrusted"):
        _ = validate_trusted_executable_path(
            str(bad_dir_link / "harbor"), context="harbor CLI"
        )

    monkeypatch.setenv("PATH", f".:{good_dir}:/usr/bin")
    assert require_harbor_cli() == resolved

    host_env = select_harbor_host_env(
        "docker",
        {"PATH": ".:/usr/bin:/bin", "HOME": "/tmp"},
    )
    assert host_env["PATH"] == "/usr/bin:/bin"

    min_env = build_minimal_tool_env(
        {
            "PATH": ".:/usr/bin",
            "HOME": "/home/me",
            "DOCKER_HOST": "unix:///var/run/docker.sock",
            "MODAL_TOKEN_SECRET": "modal-secret",
            "OPENAI_API_KEY": "sk-secret",
        }
    )
    assert min_env == {"HOME": "/home/me", "PATH": "/usr/bin"}

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "nvfp4")
    seen_cmd: list[str] = []
    seen_env: dict[str, str] = {}

    def fake_lint_run(
        cmd: list[str],
        *,
        cwd: str,
        env: Mapping[str, str] | None = None,
        stdin: object = None,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = (cwd, capture_output, text, check)
        assert stdin == subprocess.DEVNULL
        seen_cmd.extend(cmd)
        if env is not None:
            seen_env.update(env)
        return subprocess.CompletedProcess(
            cmd,
            0,
            "",
            "",
        )

    monkeypatch.setenv("MODAL_TOKEN_SECRET", "top-secret-modal")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-top-secret")
    monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:2375")
    monkeypatch.setattr("ria.build.emit.shutil.which", fake_which)
    monkeypatch.setattr("ria.build.emit.subprocess.run", fake_lint_run)
    run_harbor_lint([task_dir])
    assert Path(seen_cmd[0]).is_absolute()
    assert seen_cmd[1] == "lint"
    assert "MODAL_TOKEN_SECRET" not in seen_env
    assert "OPENAI_API_KEY" not in seen_env
    assert "DOCKER_HOST" not in seen_env


def test_daybreak_sec002_private_dotenv_and_secret_ria_toml(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    os.chmod(proj, 0o755)

    dotenv = proj / ".env"
    _ = dotenv.write_text("OPENAI_API_KEY=sk-test-12345\n", encoding="utf-8")
    os.chmod(dotenv, 0o644)
    with pytest.raises(ValueError, match="chmod 600"):
        _ = load_dotenv_map(dotenv)
    os.chmod(dotenv, 0o600)
    assert load_dotenv_map(dotenv) == {"OPENAI_API_KEY": "sk-test-12345"}

    cfg_path = proj / "ria.toml"
    _ = cfg_path.write_text(
        '[env]\nOPENAI_API_KEY = "${OPENAI_API_KEY}"\n',
        encoding="utf-8",
    )
    os.chmod(cfg_path, 0o644)
    assert load_config(proj).env == {"OPENAI_API_KEY": "${OPENAI_API_KEY}"}

    _ = cfg_path.write_text(
        '[env]\nOPENAI_API_KEY = "sk-live-secret-value"\n',
        encoding="utf-8",
    )
    os.chmod(cfg_path, 0o644)
    with pytest.raises(ValueError, match="chmod 600"):
        _ = load_config(proj)
    os.chmod(cfg_path, 0o600)
    assert load_config(proj).env == {"OPENAI_API_KEY": "sk-live-secret-value"}
