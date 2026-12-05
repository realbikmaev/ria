import keyword
import re
from pathlib import Path

from ria.fs import write_executable

name_re = re.compile(r"[a-z][a-z0-9_-]*")
default_base_image = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"

ria_gitignore_entries = (
    "job/",
    "tasks/",
)

default_gitignore = """**/__pycache__
.DS_Store
.env
.venv
job/
tasks/
"""

default_ria_toml = """[agent.codex]
agent = "codex"
model = "openai/gpt-6.2-sol"
effort = "max"
allow_hosts = ["chatgpt.com", "auth.openai.com", "api.openai.com"]
kwargs = { skip_install = true, disable_web_search = true }

[agent.claude]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"
effort = "max"
allow_hosts = ["api.anthropic.com"]
kwargs = { skip_install = true, disable_web_search = true }

[agent.agy]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
effort = "xhigh"
allow_hosts = ["generativelanguage.googleapis.com"]
env = { GEMINI_API_KEY = "${GEMINI_API_KEY}" }
kwargs = { skip_install = true, disable_web_search = false }

[agent.deepseek]
agent = "terminus-2"
model = "openai/deepseek-v4.1-flash-uncensored"
env = { OPENAI_BASE_URL = "https://api.experientiallabs.ai/v1", OPENAI_API_KEY = "${EXPERIENTIAL_LABS_TOKEN}" }
kwargs = { record_terminal_session = false }
"""

default_pass_script = """#!/usr/bin/env bash
set -euo pipefail
cp /home/agent/target.txt /home/agent/answer.txt
"""

default_fail_script = """#!/usr/bin/env bash
set -euo pipefail
rm -f /home/agent/answer.txt
"""


def normalize_project_name(name: str) -> tuple[str, str]:
    """Return `(project_slug, package_name)` for a new ria project."""
    cleaned = name.strip()
    if not name_re.fullmatch(cleaned):
        raise ValueError(f"invalid project name {name!r}: must match {name_re.pattern}")
    pkg = cleaned.replace("-", "_")
    if not pkg.isidentifier() or keyword.iskeyword(pkg):
        raise ValueError(f"invalid Python package name {pkg!r} derived from {name!r}")
    return cleaned, pkg


def merge_gitignore(path: Path) -> None:
    if not path.exists():
        _ = path.write_text(default_gitignore, encoding="utf-8")
        return
    existing_text = path.read_text(encoding="utf-8")
    existing_lines = {line.strip() for line in existing_text.splitlines()}
    missing = [entry for entry in ria_gitignore_entries if entry not in existing_lines]
    if not missing:
        return
    sep = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
    _ = path.write_text(
        existing_text + sep + "\n".join(missing) + "\n", encoding="utf-8"
    )


def render_pyproject(slug: str) -> str:
    return f"""[project]
name = "{slug}"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["ria"]
"""


def render_starter_task(pkg: str) -> str:
    return f"""from pathlib import Path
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
        base = image.from_base("{default_base_image}")
        agent_box = container(
            image=base.claude_code().codex().antigravity().terminus_2()
        )
        verifier_box = container(image=base)
        return harbor(
            agent=stage(container=agent_box, timeout_sec=600),
            verifier=stage(container=verifier_box, timeout_sec=120),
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
"""


def reject_existing_project(root: Path, pkg_dir: Path) -> None:
    if root.is_symlink():
        raise ValueError(f"target project root cannot be a symlink: {root}")
    symlink_targets = [
        path
        for path in (
            root / "pyproject.toml",
            root / "ria.toml",
            root / ".gitignore",
            pkg_dir,
            pkg_dir / "__init__.py",
            pkg_dir / "task.py",
            pkg_dir / "solve.sh",
            pkg_dir / "test",
            pkg_dir / "test" / "pass",
            pkg_dir / "test" / "fail",
        )
        if path.is_symlink()
    ]
    if symlink_targets:
        joined = ", ".join(str(path) for path in symlink_targets)
        raise ValueError(f"refusing to follow symlink in target project: {joined}")
    existing = [
        path
        for path in (root / "pyproject.toml", root / "ria.toml", pkg_dir)
        if path.exists()
    ]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"target project already initialized: {joined}")


def write_project_root_files(root: Path, slug: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    merge_gitignore(root / ".gitignore")
    _ = (root / "ria.toml").write_text(default_ria_toml, encoding="utf-8")
    _ = (root / "pyproject.toml").write_text(render_pyproject(slug), encoding="utf-8")


def write_starter_package(pkg_dir: Path, pkg: str) -> None:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    _ = (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    _ = (pkg_dir / "task.py").write_text(render_starter_task(pkg), encoding="utf-8")
    write_executable(pkg_dir / "solve.sh", default_pass_script)
    write_executable(pkg_dir / "test" / "pass" / "pass.sh", default_pass_script)
    write_executable(pkg_dir / "test" / "fail" / "fail.sh", default_fail_script)


def init_project(name: str, *, into: Path | None = None) -> Path:
    """Scaffold a minimal flat ria task project."""
    slug, pkg = normalize_project_name(name)
    base = into if into is not None else Path.cwd()
    if base.is_symlink():
        raise ValueError(f"target parent directory cannot be a symlink: {base}")
    root = base / slug
    pkg_dir = root / pkg
    reject_existing_project(root, pkg_dir)
    write_project_root_files(root, slug)
    write_starter_package(pkg_dir, pkg)
    return root
