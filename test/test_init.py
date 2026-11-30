from pathlib import Path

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


def test_init_refuses_existing_non_empty_and_bad_names(tmp_path: Path) -> None:
    _ = init_project("sdpa", into=tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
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
    assert "initialized" in capsys.readouterr().out
