from pathlib import Path

from tool.lint import (
    check_forbidden_dependencies,
    check_layer_dag,
    check_no_todo_md,
    check_repo,
    check_runtime_lock_parity,
)


def test_repo_lint_passes_on_real_repo() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assert check_repo(repo_root) == []


def test_lint_catches_layer_violations_agent_imports_and_cycles(tmp_path: Path) -> None:
    pkg = tmp_path / "ria"
    for sub in ("core", "parse", "build", "runtime", "agent"):
        (pkg / sub).mkdir(parents=True)
    _ = (pkg / "core" / "a.py").write_text("import ria.parse.x\n", encoding="utf-8")
    _ = (pkg / "parse" / "x.py").write_text("import ria.core.a\n", encoding="utf-8")
    _ = (pkg / "build" / "b.py").write_text("import ria.runtime.r\n", encoding="utf-8")
    _ = (pkg / "runtime" / "r.py").write_text("x = 1\n", encoding="utf-8")
    _ = (pkg / "agent" / "agy.py").write_text("import ria.core.a\n", encoding="utf-8")

    errs = check_layer_dag(tmp_path)
    assert any("layer violation 'core' -> 'parse'" in err for err in errs)
    assert any("layer violation 'build' -> 'runtime'" in err for err in errs)
    assert any("standalone layer 'agent' cannot import" in err for err in errs)
    assert any("import cycle:" in err for err in errs)


def test_lint_catches_forbidden_deps_todo_and_lock_drift(tmp_path: Path) -> None:
    _ = (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["cyclopts", "harbor>=0.27"]\n[project.optional-dependencies]\nextra = ["modal"]\n',
        encoding="utf-8",
    )
    dep_errs = check_forbidden_dependencies(tmp_path)
    assert any("harbor" in err for err in dep_errs)
    assert any("modal" in err for err in dep_errs)

    _ = (tmp_path / "TODO.md").write_text("todo\n", encoding="utf-8")
    assert check_no_todo_md(tmp_path)

    ria_dir = tmp_path / "ria"
    ria_dir.mkdir()
    _ = (tmp_path / "uv.lock").write_text("lock-a\n", encoding="utf-8")
    _ = (ria_dir / "runtime_pyproject.toml").write_text("different\n", encoding="utf-8")
    _ = (ria_dir / "runtime_uv.lock").write_text("lock-b\n", encoding="utf-8")
    parity_errs = check_runtime_lock_parity(tmp_path)
    assert len(parity_errs) == 2
