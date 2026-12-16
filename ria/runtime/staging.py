import os
import stat
from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import (
    Path,
    PurePosixPath,
)

from ria.core.tree_io import (
    copy_dir_fd_checked,
    copy_regular_file,
    tree_limits,
)
from ria.core.trust import open_dir_checked
from ria.model.container import sidecar
from ria.model.harbor import submission
from ria.parse.stage_rules import (
    default_submission_max_bytes,
    default_submission_max_depth,
    default_submission_max_files,
    sidecar_artifact_root,
)
from ria.runtime.env_custody import assert_no_symlink_components

default_sidecar_artifact_root = Path("/sidecar")

max_staged_dirs = 1024


def open_submission_parent_fd(
    workdir_fd: int,
    rel: PurePosixPath,
    label: str,
) -> tuple[int | None, str | None]:
    cur_fd = workdir_fd
    try:
        for part in rel.parts[:-1]:
            try:
                st = os.stat(
                    part,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                if cur_fd != workdir_fd:
                    os.close(cur_fd)
                return None, None
            if stat.S_ISLNK(st.st_mode):
                if cur_fd != workdir_fd:
                    os.close(cur_fd)
                return None, f"symlink in submission path: {label}"
            if not stat.S_ISDIR(st.st_mode):
                if cur_fd != workdir_fd:
                    os.close(cur_fd)
                return None, f"non-directory parent in submission path: {label}"
            next_fd = open_dir_checked(
                part,
                label=label,
                context=f"submission {label}",
                dir_fd=cur_fd,
            )
            if cur_fd != workdir_fd:
                os.close(cur_fd)
            cur_fd = next_fd
    except (ValueError, OSError) as err:
        if cur_fd != workdir_fd:
            os.close(cur_fd)
        return None, str(err)
    return cur_fd, None


def stage_one_submission(
    workdir_fd: int,
    sub: submission,
    staging_root: Path,
) -> str | None:
    rel = PurePosixPath(sub.path)
    parent_fd, parent_err = open_submission_parent_fd(
        workdir_fd,
        rel,
        sub.path,
    )
    if parent_fd is None:
        return parent_err

    try:
        leaf = rel.parts[-1]
        try:
            st = os.stat(
                leaf,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return None

        dst = staging_root / Path(*rel.parts)
        context = f"submission {sub.path}"
        match stat.S_IFMT(st.st_mode):
            case stat.S_IFLNK:
                return f"symlink refused for submission: {sub.path}"
            case stat.S_IFREG:
                try:
                    _ = copy_regular_file(
                        leaf,
                        dst,
                        remaining_bytes=sub.max_bytes,
                        label=sub.path,
                        context=context,
                        dir_fd=parent_fd,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                return None
            case stat.S_IFDIR:
                limits = tree_limits(
                    max_depth=sub.max_depth,
                    max_files=sub.max_files,
                    max_bytes=sub.max_bytes,
                    max_dirs=min(sub.max_files, max_staged_dirs),
                )
                try:
                    target_fd = open_dir_checked(
                        leaf,
                        label=sub.path,
                        context=context,
                        dir_fd=parent_fd,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                try:
                    copy_dir_fd_checked(
                        target_fd,
                        dst,
                        limits=limits,
                        context=context,
                        rel_root=rel,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                finally:
                    os.close(target_fd)
                return None
            case _:
                return f"special file refused for submission: {sub.path}"
    finally:
        if parent_fd != workdir_fd:
            os.close(parent_fd)


def open_sidecar_artifact_parent_fd(
    root_fd: int,
    rel: PurePosixPath,
    *,
    service_name: str,
    artifact_path: str,
) -> tuple[int | None, str | None]:
    cur_fd = root_fd
    try:
        for part in rel.parts[:-1]:
            try:
                st = os.stat(
                    part,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                if cur_fd != root_fd:
                    os.close(cur_fd)
                return (
                    None,
                    f"missing required sidecar artifact for {service_name!r}: {artifact_path}",
                )
            if stat.S_ISLNK(st.st_mode):
                if cur_fd != root_fd:
                    os.close(cur_fd)
                return None, f"symlink in sidecar artifact path: {artifact_path}"
            if not stat.S_ISDIR(st.st_mode):
                if cur_fd != root_fd:
                    os.close(cur_fd)
                return (
                    None,
                    f"non-directory parent in sidecar artifact path: {artifact_path}",
                )
            next_fd = open_dir_checked(
                part,
                label=artifact_path,
                context=f"sidecar artifact {artifact_path}",
                dir_fd=cur_fd,
            )
            if cur_fd != root_fd:
                os.close(cur_fd)
            cur_fd = next_fd
    except (ValueError, OSError) as err:
        if cur_fd != root_fd:
            os.close(cur_fd)
        return None, str(err)
    return cur_fd, None


def stage_one_sidecar_artifact(
    root_fd: int,
    *,
    service_name: str,
    artifact_path: str,
    staging_root: Path,
) -> str | None:
    rel = PurePosixPath(artifact_path).relative_to(sidecar_artifact_root)
    parent_fd, parent_err = open_sidecar_artifact_parent_fd(
        root_fd,
        rel,
        service_name=service_name,
        artifact_path=artifact_path,
    )
    if parent_fd is None:
        return parent_err

    try:
        leaf = rel.parts[-1]
        try:
            st = os.stat(
                leaf,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return f"missing required sidecar artifact for {service_name!r}: {artifact_path}"

        dst = staging_root / "sidecar" / Path(*rel.parts)
        context = f"sidecar artifact {artifact_path}"
        match stat.S_IFMT(st.st_mode):
            case stat.S_IFLNK:
                return f"symlink refused for sidecar artifact: {artifact_path}"
            case stat.S_IFREG:
                try:
                    _ = copy_regular_file(
                        leaf,
                        dst,
                        remaining_bytes=default_submission_max_bytes,
                        label=artifact_path,
                        context=context,
                        dir_fd=parent_fd,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                return None
            case stat.S_IFDIR:
                limits = tree_limits(
                    max_depth=default_submission_max_depth,
                    max_files=default_submission_max_files,
                    max_bytes=default_submission_max_bytes,
                    max_dirs=min(default_submission_max_files, max_staged_dirs),
                )
                try:
                    target_fd = open_dir_checked(
                        leaf,
                        label=artifact_path,
                        context=context,
                        dir_fd=parent_fd,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                try:
                    copy_dir_fd_checked(
                        target_fd,
                        dst,
                        limits=limits,
                        context=context,
                        rel_root=rel,
                    )
                except (ValueError, OSError) as err:
                    return str(err)
                finally:
                    os.close(target_fd)
                return None
            case _:
                return f"special file refused for sidecar artifact: {artifact_path}"
    finally:
        if parent_fd != root_fd:
            os.close(parent_fd)


def collect_declared_sidecar_artifacts(
    sidecars: Mapping[str, sidecar],
) -> list[tuple[str, str]]:
    return [
        (name, artifact_path)
        for name, sc in sidecars.items()
        for artifact_path in sc.artifacts
    ]


def stage_submissions(
    workdir: Path,
    submissions: Sequence[submission],
    staging_root: Path,
) -> str | None:
    try:
        assert_no_symlink_components(workdir, label="submission workdir")
        workdir_fd = open_dir_checked(
            workdir,
            label=str(workdir),
            context="submission workdir",
        )
    except FileNotFoundError:
        return None
    except (RuntimeError, ValueError, OSError) as err:
        return str(err)
    try:
        for sub in submissions:
            err = stage_one_submission(
                workdir_fd,
                sub,
                staging_root,
            )
            if err is not None:
                return err
        return None
    finally:
        os.close(workdir_fd)


def stage_sidecar_artifacts(
    sidecar_root: Path,
    sidecars: Mapping[str, sidecar],
    staging_root: Path,
) -> str | None:
    declared = collect_declared_sidecar_artifacts(sidecars)
    if not declared:
        return None
    try:
        assert_no_symlink_components(sidecar_root, label="sidecar artifact root")
        root_fd = open_dir_checked(
            sidecar_root,
            label=str(sidecar_root),
            context="sidecar artifact root",
        )
    except FileNotFoundError:
        first_name, first_path = declared[0]
        return f"missing required sidecar artifact for {first_name!r}: {first_path}"
    except (RuntimeError, ValueError, OSError) as err:
        return str(err)
    try:
        for service_name, artifact_path in declared:
            err = stage_one_sidecar_artifact(
                root_fd,
                service_name=service_name,
                artifact_path=artifact_path,
                staging_root=staging_root,
            )
            if err is not None:
                return err
        return None
    finally:
        os.close(root_fd)
