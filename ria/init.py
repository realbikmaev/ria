import keyword
import os
import re
import stat
from pathlib import Path

from ria.core.file_io import (
    open_regular_file_checked,
    read_bounded_text,
    write_regular_text_pinned,
)
from ria.core.trust import (
    exec_mode,
    file_mode,
    is_trusted_dir_stat,
    is_trusted_file_stat,
    max_metadata_file_bytes,
    open_dir_checked,
    open_dir_no_symlinks,
)

name_re = re.compile(r"[a-z][a-z0-9_-]*")
default_base_image = "python:3.14-slim@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e"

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
allow_hosts = ["daily-cloudcode-pa.googleapis.com", "cloudcode-pa.googleapis.com", "aicode.googleapis.com", "oauth2.googleapis.com", "www.googleapis.com"]
env = { AGY_FORCE_OAUTH = "1" }
kwargs = { skip_install = true, disable_web_search = false }

[agent.deepseek]
agent = "terminus-2"
model = "openai/deepseek-v4.1-flash-1214"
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


def write_starter_package_at(
    root_fd: int,
    *,
    root_label: Path,
    pkg: str,
) -> None:
    pkg_label = root_label / pkg
    os.mkdir(
        pkg,
        exec_mode,
        dir_fd=root_fd,
    )
    pkg_fd = open_dir_checked(
        pkg,
        label=str(pkg_label),
        context="init_project",
        dir_fd=root_fd,
    )
    try:
        if not is_trusted_dir_stat(os.fstat(pkg_fd), fd=pkg_fd):
            raise ValueError(f"untrusted package directory: {pkg_label}")
        write_regular_text_pinned(
            pkg_fd,
            "__init__.py",
            "",
            mode=file_mode,
            overwrite=False,
            label=str(pkg_label / "__init__.py"),
            context="init_project",
        )
        write_regular_text_pinned(
            pkg_fd,
            "task.py",
            render_starter_task(pkg),
            mode=file_mode,
            overwrite=False,
            label=str(pkg_label / "task.py"),
            context="init_project",
        )
        write_regular_text_pinned(
            pkg_fd,
            "solve.sh",
            default_pass_script,
            mode=exec_mode,
            overwrite=False,
            label=str(pkg_label / "solve.sh"),
            context="init_project",
        )
        os.mkdir(
            "test",
            exec_mode,
            dir_fd=pkg_fd,
        )
        test_fd = open_dir_checked(
            "test",
            label=str(pkg_label / "test"),
            context="init_project",
            dir_fd=pkg_fd,
        )
        try:
            for sub_name, script in (
                ("pass", default_pass_script),
                ("fail", default_fail_script),
            ):
                os.mkdir(
                    sub_name,
                    exec_mode,
                    dir_fd=test_fd,
                )
                sub_fd = open_dir_checked(
                    sub_name,
                    label=str(pkg_label / "test" / sub_name),
                    context="init_project",
                    dir_fd=test_fd,
                )
                try:
                    write_regular_text_pinned(
                        sub_fd,
                        f"{sub_name}.sh",
                        script,
                        mode=exec_mode,
                        overwrite=False,
                        label=str(pkg_label / "test" / sub_name / f"{sub_name}.sh"),
                        context="init_project",
                    )
                finally:
                    os.close(sub_fd)
        finally:
            os.close(test_fd)
    finally:
        os.close(pkg_fd)


def render_pyproject(slug: str) -> str:
    return f"""[project]
name = "{slug}"
version = "0.1.0"
requires-python = ">=3.14"
dependencies = ["ria"]
"""


def missing_gitignore_entries(existing_lines: set[str]) -> list[str]:
    return [entry for entry in ria_gitignore_entries if entry not in existing_lines]


def merge_gitignore_at(root_fd: int, *, label: str) -> None:
    try:
        with open_regular_file_checked(
            ".gitignore",
            max_bytes=max_metadata_file_bytes,
            label=label,
            context="gitignore",
            dir_fd=root_fd,
        ) as (reader, st):
            if not is_trusted_file_stat(st, fd=reader.fileno()):
                raise ValueError(f"untrusted .gitignore refused: {label}")
            existing_text = read_bounded_text(
                reader,
                max_bytes=max_metadata_file_bytes,
                label=label,
                context="gitignore",
            )
    except FileNotFoundError:
        write_regular_text_pinned(
            root_fd,
            ".gitignore",
            default_gitignore,
            mode=file_mode,
            overwrite=False,
            label=label,
            context="gitignore",
        )
        return
    existing_lines = {line.strip() for line in existing_text.splitlines()}
    missing = missing_gitignore_entries(existing_lines)
    if not missing:
        return
    sep = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
    updated = existing_text + sep + "\n".join(missing) + "\n"
    write_regular_text_pinned(
        root_fd,
        ".gitignore",
        updated,
        mode=file_mode,
        overwrite=True,
        label=label,
        context="gitignore",
    )


def write_project_root_files_at(
    root_fd: int,
    *,
    root_label: Path,
    slug: str,
) -> None:
    merge_gitignore_at(root_fd, label=str(root_label / ".gitignore"))
    write_regular_text_pinned(
        root_fd,
        "ria.toml",
        default_ria_toml,
        mode=file_mode,
        overwrite=False,
        label=str(root_label / "ria.toml"),
        context="init_project",
    )
    write_regular_text_pinned(
        root_fd,
        "pyproject.toml",
        render_pyproject(slug),
        mode=file_mode,
        overwrite=False,
        label=str(root_label / "pyproject.toml"),
        context="init_project",
    )


def reject_existing_entries_at(
    root_fd: int,
    *,
    root_label: Path,
    pkg: str,
) -> None:
    existing: list[str] = []
    for name in ("pyproject.toml", "ria.toml", ".gitignore", pkg):
        try:
            st = os.stat(
                name,
                dir_fd=root_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(
                f"refusing to follow symlink in target project: {root_label / name}"
            )
        if name != ".gitignore":
            existing.append(str(root_label / name))
    if existing:
        joined = ", ".join(existing)
        raise FileExistsError(f"target project already initialized: {joined}")


def is_symlink_stat(st: os.stat_result | None) -> bool:
    return st is not None and stat.S_ISLNK(st.st_mode)


def is_invalid_package_name(pkg: str) -> bool:
    return not pkg.isidentifier() or keyword.iskeyword(pkg)


def normalize_project_name(name: str) -> tuple[str, str]:
    """Return `(project_slug, package_name)` for a new ria project."""
    cleaned = name.strip()
    if not name_re.fullmatch(cleaned):
        raise ValueError(f"invalid project name {name!r}: must match {name_re.pattern}")
    pkg = cleaned.replace("-", "_")
    if is_invalid_package_name(pkg):
        raise ValueError(f"invalid Python package name {pkg!r} derived from {name!r}")
    return cleaned, pkg


def init_project(name: str, *, into: Path | None = None) -> Path:
    """Scaffold a minimal flat ria task project."""
    slug, pkg = normalize_project_name(name)
    base = into if into is not None else Path.cwd()
    base_fd, canonical_base = open_dir_no_symlinks(
        base,
        context="init_project",
        allow_create=True,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        root_label = canonical_base / slug
        try:
            root_pre_st = os.stat(
                slug,
                dir_fd=base_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            root_pre_st = None
        if is_symlink_stat(root_pre_st):
            raise ValueError(f"target project root cannot be a symlink: {root_label}")
        try:
            os.mkdir(
                slug,
                exec_mode,
                dir_fd=base_fd,
            )
        except FileExistsError:
            pass
        root_fd = open_dir_checked(
            slug,
            label=str(root_label),
            context="init_project",
            dir_fd=base_fd,
        )
        try:
            if not is_trusted_dir_stat(os.fstat(root_fd), fd=root_fd):
                raise ValueError(f"untrusted target project root: {root_label}")
            reject_existing_entries_at(
                root_fd,
                root_label=root_label,
                pkg=pkg,
            )
            write_project_root_files_at(
                root_fd,
                root_label=root_label,
                slug=slug,
            )
            write_starter_package_at(
                root_fd,
                root_label=root_label,
                pkg=pkg,
            )
        finally:
            os.close(root_fd)
    finally:
        os.close(base_fd)
    return base / slug
