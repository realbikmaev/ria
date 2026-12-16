import importlib.metadata
import os
import stat
import tomllib
from collections.abc import Mapping
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import cast

from ria.build.source_stage import (
    copy_task_source,
    task_source,
)
from ria.core.file_io import (
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.tree_io import copy_regular_file
from ria.core.trust import (
    file_mode,
    max_metadata_file_bytes,
    open_dir_checked,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
    private_file_mode,
)
from ria.policy.bundle import source_copy_limits

packaged_pyproject_name = "runtime_pyproject.toml"
packaged_uv_lock_name = "runtime_uv.lock"


def render_runtime_installer(ria_ver: str) -> str:
    return f"""import shutil
import sys
import sysconfig
from pathlib import Path

root = Path(__file__).resolve().parent
purelib = Path(sysconfig.get_path("purelib"))
scripts = Path(sysconfig.get_path("scripts"))

pkg_dst = purelib / "ria"
if pkg_dst.exists():
    shutil.rmtree(pkg_dst)
shutil.copytree(root / "ria", pkg_dst)

for old_info in purelib.glob("ria-*.dist-info"):
    if old_info.is_dir() and not old_info.is_symlink():
        shutil.rmtree(old_info)
    else:
        old_info.unlink()
dist_info = purelib / "ria-{ria_ver}.dist-info"
dist_info.mkdir(parents=True)
(dist_info / "METADATA").write_text(
    "Metadata-Version: 2.1\\nName: ria\\nVersion: {ria_ver}\\n",
    encoding="utf-8",
)
(dist_info / "INSTALLER").write_text("ria\\n", encoding="utf-8")

scripts.mkdir(parents=True, exist_ok=True)
entry = scripts / "ria"
entry.write_text(
    f"#!{{sys.executable}} -I\\nfrom ria.ria import ria\\nif __name__ == '__main__':\\n    ria()\\n",
    encoding="utf-8",
)
entry.chmod(0o755)
"""


def has_ria_project_lockfiles(dir_fd: int, root_dir: Path) -> bool:
    for meta_name in ("pyproject.toml", "uv.lock"):
        try:
            st = os.stat(
                meta_name,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(st.st_mode):
            return False
    try:
        raw_toml = read_regular_text(
            "pyproject.toml",
            max_bytes=max_metadata_file_bytes,
            label=str(root_dir / "pyproject.toml"),
            context="ria runtime",
            dir_fd=dir_fd,
            allow_hardlinks=True,
        )
        parsed = tomllib.loads(raw_toml)
    except OSError, ValueError:
        return False
    project_obj = parsed.get("project")
    return (
        isinstance(project_obj, Mapping)
        and cast(Mapping[object, object], project_obj).get("name") == "ria"
    )


def resolve_ria_runtime_lockfiles(
    repo_fd: int,
    repo_root: Path,
    pkg_src_fd: int,
    pkg_src: Path,
) -> tuple[int, Path, str, str]:
    if has_ria_project_lockfiles(repo_fd, repo_root):
        return repo_fd, repo_root, "pyproject.toml", "uv.lock"
    for packaged_name in (packaged_pyproject_name, packaged_uv_lock_name):
        try:
            st = os.stat(
                packaged_name,
                dir_fd=pkg_src_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError as err:
            raise FileNotFoundError(
                f"ria pyproject.toml and uv.lock not found under {repo_root} or {pkg_src}"
            ) from err
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(
                f"special file refused in ria runtime: {pkg_src / packaged_name}"
            )
    return pkg_src_fd, pkg_src, packaged_pyproject_name, packaged_uv_lock_name


def is_runtime_package_file(name: str) -> bool:
    return name.endswith(".py") or name == "py.typed"


def is_copied_runtime_file(item_st: os.stat_result, name: str) -> bool:
    return stat.S_ISREG(item_st.st_mode) and is_runtime_package_file(name)


def is_runtime_package_dir(name: str) -> bool:
    return not name.startswith(".") and name != "__pycache__"


def is_copied_runtime_subdir(item_st: os.stat_result, name: str) -> bool:
    return stat.S_ISDIR(item_st.st_mode) and is_runtime_package_dir(name)


def copy_runtime_package_tree(
    src_fd: int,
    dst_fd: int,
    *,
    rel_prefix: str,
) -> None:
    with os.scandir(src_fd) as scanner:
        names = sorted(entry.name for entry in scanner)
    for name in names:
        item_st = os.stat(
            name,
            dir_fd=src_fd,
            follow_symlinks=False,
        )
        if is_copied_runtime_subdir(item_st, name):
            child_src = open_dir_checked(
                name,
                label=f"{rel_prefix}/{name}",
                context="ria runtime",
                dir_fd=src_fd,
            )
            child_dst = -1
            try:
                child_dst = open_or_create_dir_checked(
                    name,
                    label=f"{rel_prefix}/{name}",
                    context="ria runtime",
                    dir_fd=dst_fd,
                )
                copy_runtime_package_tree(
                    child_src,
                    child_dst,
                    rel_prefix=f"{rel_prefix}/{name}",
                )
            finally:
                if child_dst >= 0:
                    os.close(child_dst)
                os.close(child_src)
            continue
        if not is_copied_runtime_file(item_st, name):
            continue
        _ = copy_regular_file(
            name,
            name,
            remaining_bytes=source_copy_limits.max_bytes,
            label=f"{rel_prefix}/{name}",
            context="ria runtime",
            dir_fd=src_fd,
            dst_dir_fd=dst_fd,
            allow_hardlinks=True,
        )


def copy_ria_runtime(
    dst: Path,
    *,
    dst_fd: int | None = None,
    pkg_src_override: Path | None = None,
) -> None:
    """Bundle a self-contained, lockfile-pinned copy of `ria` for container installation."""
    pkg_src = (
        pkg_src_override.resolve()
        if pkg_src_override is not None
        else Path(__file__).resolve().parents[1]
    )
    repo_root = pkg_src.parent
    repo_fd = open_dir_checked(
        repo_root,
        label=str(repo_root),
        context="ria runtime",
    )
    pkg_src_fd = open_dir_checked(
        pkg_src,
        label=str(pkg_src),
        context="ria runtime",
    )
    owned_dst_fd = -1
    try:
        if dst_fd is None:
            owned_dst_fd, _ = open_dir_no_symlinks(
                dst,
                context="ria runtime",
                allow_create=True,
            )
            target_fd = owned_dst_fd
        else:
            target_fd = dst_fd
        pkg_dst_fd = open_or_create_dir_checked(
            "ria",
            label=str(dst / "ria"),
            context="ria runtime",
            dir_fd=target_fd,
        )
        try:
            copy_runtime_package_tree(
                pkg_src_fd,
                pkg_dst_fd,
                rel_prefix="ria",
            )
        finally:
            os.close(pkg_dst_fd)

        meta_fd, meta_dir, pyproject_src, lock_src = resolve_ria_runtime_lockfiles(
            repo_fd,
            repo_root,
            pkg_src_fd,
            pkg_src,
        )
        for src_name, dst_name in (
            (pyproject_src, "pyproject.toml"),
            (lock_src, "uv.lock"),
        ):
            _ = copy_regular_file(
                src_name,
                dst_name,
                remaining_bytes=source_copy_limits.max_bytes,
                label=str(meta_dir / src_name),
                context="ria runtime",
                dir_fd=meta_fd,
                dst_dir_fd=target_fd,
                allow_hardlinks=True,
            )
        ria_ver = importlib.metadata.version("ria")
        write_regular_text_pinned(
            target_fd,
            "install.py",
            render_runtime_installer(ria_ver),
            mode=file_mode,
            overwrite=False,
            label=str(dst / "install.py"),
            context="ria runtime",
        )
    finally:
        if owned_dst_fd >= 0:
            os.close(owned_dst_fd)
        os.close(pkg_src_fd)
        os.close(repo_fd)


def stage_ria_bundle(
    context_dir: Path,
    *,
    context_fd: int,
    task_id: str,
    config_json: str,
    source: task_source,
    excluded_solve_rel: PurePosixPath | None = None,
) -> None:
    ria_dir = context_dir / "ria"
    ria_fd = open_or_create_dir_checked(
        "ria",
        label=str(ria_dir),
        context="ria bundle",
        dir_fd=context_fd,
    )
    try:
        runtime_fd = open_or_create_dir_checked(
            "runtime",
            label=str(ria_dir / "runtime"),
            context="ria bundle",
            dir_fd=ria_fd,
        )
        try:
            copy_ria_runtime(ria_dir / "runtime", dst_fd=runtime_fd)
        finally:
            os.close(runtime_fd)
        src_fd = open_or_create_dir_checked(
            "src",
            label=str(ria_dir / "src"),
            context="ria bundle",
            dir_fd=ria_fd,
        )
        try:
            copy_task_source(
                source,
                ria_src_dir=ria_dir / "src",
                ria_src_fd=src_fd,
                excluded_solve_rel=excluded_solve_rel,
            )
        finally:
            os.close(src_fd)
        write_regular_text_pinned(
            ria_fd,
            f"{task_id}.json",
            config_json,
            mode=private_file_mode,
            overwrite=False,
            label=str(ria_dir / f"{task_id}.json"),
            context="ria bundle",
        )
    finally:
        os.close(ria_fd)
