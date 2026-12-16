import tomllib
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, init_project
from ria.ria import ria


def test_init_scaffolds_flat_project_builds_and_lints_clean(tmp_path: Path) -> None:
    root = init_project("sdpa-bench", into=tmp_path)
    assert root == tmp_path / "sdpa-bench"

    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert "tasks/" in gitignore
    assert "job/" in gitignore
    assert (root / "pyproject.toml").is_file()
    assert 'requires-python = ">=3.14"' in (root / "pyproject.toml").read_text(
        encoding="utf-8"
    )

    cfg = cast(
        dict[str, dict[str, dict[str, object]]],
        tomllib.loads((root / "ria.toml").read_text(encoding="utf-8")),
    )
    agents = cfg["agent"]
    codex_kw = cast(dict[str, object], agents["codex"]["kwargs"])
    claude_kw = cast(dict[str, object], agents["claude"]["kwargs"])
    agy_kw = cast(dict[str, object], agents["agy"]["kwargs"])
    deepseek_kw = cast(dict[str, object], agents["deepseek"]["kwargs"])
    assert "version" not in codex_kw
    assert codex_kw["skip_install"] is True
    assert codex_kw["disable_web_search"] is True
    assert "version" not in claude_kw
    assert claude_kw["skip_install"] is True
    assert claude_kw["disable_web_search"] is True
    assert agents["agy"]["agent"] == "antigravity-cli"
    assert agents["agy"]["model"] == "google/gemini-4-neon"
    assert agents["agy"]["effort"] == "xhigh"
    assert agents["agy"]["allow_hosts"] == [
        "daily-cloudcode-pa.googleapis.com",
        "cloudcode-pa.googleapis.com",
        "aicode.googleapis.com",
        "oauth2.googleapis.com",
        "www.googleapis.com",
    ]
    assert agents["agy"]["env"] == {"AGY_FORCE_OAUTH": "1"}
    assert "version" not in agy_kw
    assert agy_kw["skip_install"] is True
    assert agy_kw["disable_web_search"] is False
    assert agents["deepseek"]["model"] == "openai/deepseek-v4.1-flash-1214"
    assert "allow_hosts" not in agents["deepseek"]
    assert "skip_install" not in deepseek_kw
    assert deepseek_kw["record_terminal_session"] is False

    pkg = root / "sdpa_bench"
    assert (pkg / "__init__.py").is_file()
    assert (pkg / "task.py").is_file()
    assert (pkg / "solve.sh").is_file()
    assert (pkg / "test" / "pass" / "pass.sh").is_file()
    assert (pkg / "test" / "fail" / "fail.sh").is_file()

    out = root / "tasks"
    result = build_tasks(str(pkg / "task.py"), into=out)
    assert [path.name for path in result.written] == ["nvfp4", "bf16"]
    assert (out / "nvfp4" / "task.toml").is_file()
    assert (out / "nvfp4" / "solution" / "solve.sh").is_file()
    assert (out / "nvfp4" / "tests" / "Dockerfile").is_file()
    task_toml = tomllib.loads((out / "nvfp4" / "task.toml").read_text(encoding="utf-8"))
    assert task_toml["environment"]["network_mode"] == "no-network"
    assert task_toml["metadata"]["ria"]["agents"] == [
        "claude-code@2.1.332",
        "codex@0.172.0",
        "antigravity-cli@1.5.24",
        "terminus-2",
    ]


def test_init_supports_existing_git_repo_and_merges_gitignore(tmp_path: Path) -> None:
    existing = tmp_path / "sdpa"
    (existing / ".git").mkdir(parents=True)
    _ = (existing / ".env").write_text("HF_TOKEN=test\n", encoding="utf-8")
    _ = (existing / ".gitignore").write_text(".env\n*.md\n", encoding="utf-8")

    root = init_project("sdpa", into=tmp_path)
    assert root == existing
    assert (existing / ".env").read_text(encoding="utf-8") == "HF_TOKEN=test\n"
    gitignore = (existing / ".gitignore").read_text(encoding="utf-8")
    assert "*.md" in gitignore
    assert "tasks/" in gitignore
    assert "job/" in gitignore


def test_init_refuses_already_initialized_and_bad_names(tmp_path: Path) -> None:
    _ = init_project("sdpa", into=tmp_path)
    with pytest.raises(FileExistsError, match="already initialized"):
        _ = init_project("sdpa", into=tmp_path)

    for bad in ("", "123bad", "BadCase", "class", "a/b"):
        with pytest.raises(ValueError):
            _ = init_project(bad, into=tmp_path)


def test_init_cli_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        ria(["init", "sdpa-cli", "--into", str(tmp_path)])
    assert exc.value.code == 0
    assert (tmp_path / "sdpa-cli" / "sdpa_cli" / "task.py").is_file()
    assert (tmp_path / "sdpa-cli" / "ria.toml").is_file()
    assert "initialized" in capsys.readouterr().out
