import keyword
import re
from pathlib import Path

name_re = re.compile(r"^[a-z][a-z0-9_-]*$")


def normalize_project_name(name: str) -> tuple[str, str]:
    """Return `(project_slug, package_name)` for a new ria project."""
    cleaned = name.strip()
    if not name_re.match(cleaned):
        raise ValueError(f"invalid project name {name!r}: must match {name_re.pattern}")
    pkg = cleaned.replace("-", "_")
    if not pkg.isidentifier() or keyword.iskeyword(pkg):
        raise ValueError(f"invalid Python package name {pkg!r} derived from {name!r}")
    return cleaned, pkg


def init_project(name: str, *, into: Path | None = None) -> Path:
    """Scaffold a minimal flat ria task project."""
    slug, pkg = normalize_project_name(name)
    root = (into if into is not None else Path.cwd()) / slug
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"target directory already exists and is non-empty: {root}"
        )

    pkg_dir = root / pkg
    pass_dir = pkg_dir / "test" / "pass"
    fail_dir = pkg_dir / "test" / "fail"
    pass_dir.mkdir(parents=True, exist_ok=True)
    fail_dir.mkdir(parents=True, exist_ok=True)

    _ = (root / ".gitignore").write_text(
        """**/__pycache__
.DS_Store
.env
.venv
job/
tasks/
""",
        encoding="utf-8",
    )

    _ = (root / "pyproject.toml").write_text(
        f"""[project]
name = "{slug}"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["ria"]
""",
        encoding="utf-8",
    )

    _ = (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

    _ = (pkg_dir / "task.py").write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, phase, stage, task


class dtype(axis):
    nvfp4 = ...
    bf16 = ...


class {pkg}(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return f"Write `/home/agent/answer.txt` containing the dtype `{{self.dtype}}`."

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("python:3.12-slim"))
        return harbor(
            agent=stage(container=box, timeout_sec=600),
            verifier=stage(container=box, timeout_sec=120),
            solve=Path(__file__).resolve().parent / "solve.sh",
            submissions=["answer.txt"],
        )

    @override
    def setup(self, phase: phase, workdir: Path) -> None:
        if phase is phase.agent:
            _ = (workdir / "target.txt").write_text(str(self.dtype) + "\\n", encoding="utf-8")

    @override
    def grade(self, out: Path) -> float:
        answer = out / "answer.txt"
        if not answer.is_file():
            return 0.0
        return 1.0 if answer.read_text(encoding="utf-8").strip() == str(self.dtype) else 0.0
""",
        encoding="utf-8",
    )

    solve_sh = pkg_dir / "solve.sh"
    _ = solve_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cp /home/agent/target.txt /home/agent/answer.txt
""",
        encoding="utf-8",
    )
    solve_sh.chmod(0o755)

    pass_sh = pass_dir / "pass.sh"
    _ = pass_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cp /home/agent/target.txt /home/agent/answer.txt
""",
        encoding="utf-8",
    )
    pass_sh.chmod(0o755)

    fail_sh = fail_dir / "fail.sh"
    _ = fail_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
rm -f /home/agent/answer.txt
""",
        encoding="utf-8",
    )
    fail_sh.chmod(0o755)

    return root
