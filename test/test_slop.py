import os
from pathlib import Path

import pytest

from ria.slop import check_repo, check_source, max_py_file_bytes


def rules(source: str) -> list[str]:
    return [item.rule for item in check_source(source, Path("sample.py"))]


def test_catches_implicit_multiline_and_fstring_concat() -> None:
    src = """msg = (
    "line one\\n"
    "line two\\n"
)
fmsg = (
    f"a={1}"
    f"b={2}"
)
"""
    assert rules(src) == ["implicit-string-concat", "implicit-string-concat"]


def test_catches_string_literal_plus_concat() -> None:
    src = """msg = "hello " + "world"\n"""
    assert rules(src) == ["string-literal-plus"]


def test_catches_uppercase_and_leading_underscore_names() -> None:
    src = """MAX_RETRIES = 3

class BadClass:
    def _helper(self, BadArg: int) -> None:
        self._hidden = BadArg
"""
    found = rules(src)
    assert "uppercase-name" in found
    assert "leading-underscore" in found


def test_allows_dunders_discard_typevar_and_private_attr() -> None:
    src = """from pydantic import BaseModel, PrivateAttr

class holder[T](BaseModel):
    _cache: dict[str, T] = PrivateAttr(default_factory=dict)

    def __repr__(self) -> str:
        _ = self._cache
        return "holder"
"""
    assert rules(src) == []


def test_catches_suppressions_and_future_imports() -> None:
    src = """from __future__ import annotations
x = 1  # type: ignore
y = 2  # noqa: E501
"""
    assert rules(src) == [
        "future-import",
        "suppression-comment",
        "suppression-comment",
    ]


def test_check_repo_catches_todo_md_forbidden_deps_and_test_leak(
    tmp_path: Path,
) -> None:
    _ = (tmp_path / "TODO.md").write_text("- item\n", encoding="utf-8")
    _ = (tmp_path / "pyproject.toml").write_text(
        """[project]
name = "ria"
dependencies = ["harbor>=0.27.0", "modal>=1.0"]
""",
        encoding="utf-8",
    )
    (tmp_path / "test").mkdir()
    parts = ("systematic", "prompting")
    leaked = "_".join(parts)
    _ = (tmp_path / "test" / "test_demo.py").write_text(
        f"""def test_x() -> None:
    name = "{leaked}"
    assert name
""",
        encoding="utf-8",
    )

    found = [item.rule for item in check_repo(tmp_path)]
    assert found.count("forbidden-file") == 1
    assert found.count("forbidden-dep") == 2
    assert found.count("non-sdpa-example") == 1


def test_check_repo_refuses_symlinks_fifos_and_oversized_python_files(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside_secret.conf"
    _ = outside.write_text(
        'API_KEY = "nvfp4-outside-secret" !@@bad\n', encoding="utf-8"
    )

    sym_repo = tmp_path / "sym_repo"
    (sym_repo / "test").mkdir(parents=True)
    os.symlink(outside, sym_repo / "test" / "leak.py")
    with pytest.raises(ValueError, match="symlink refused") as exc_info:
        _ = check_repo(sym_repo)
    assert "nvfp4-outside-secret" not in str(exc_info.value)

    dir_sym_repo = tmp_path / "dir_sym_repo"
    (dir_sym_repo / "ria").mkdir(parents=True)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    os.symlink(outside_dir, dir_sym_repo / "ria" / "linked")
    with pytest.raises(ValueError, match="symlink refused"):
        _ = check_repo(dir_sym_repo)

    pyproj_sym_repo = tmp_path / "pyproj_sym_repo"
    pyproj_sym_repo.mkdir()
    os.symlink(outside, pyproj_sym_repo / "pyproject.toml")
    with pytest.raises(ValueError, match="symlink refused"):
        _ = check_repo(pyproj_sym_repo)

    fifo_repo = tmp_path / "fifo_repo"
    (fifo_repo / "test").mkdir(parents=True)
    os.mkfifo(fifo_repo / "test" / "pipe.py")
    with pytest.raises(ValueError, match="special file refused"):
        _ = check_repo(fifo_repo)

    big_repo = tmp_path / "big_repo"
    (big_repo / "test").mkdir(parents=True)
    _ = (big_repo / "test" / "huge.py").write_bytes(
        b"x = 1\n" * (max_py_file_bytes // 5)
    )
    with pytest.raises(ValueError, match="max_bytes"):
        _ = check_repo(big_repo)
