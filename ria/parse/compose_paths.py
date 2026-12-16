import os
import re
from collections.abc import (
    Generator,
    Sequence,
)
from contextlib import contextmanager
from pathlib import PurePosixPath

from ria.core.file_io import read_regular_text
from ria.core.trust import open_dir_checked
from ria.parse.compose_scalar import strip_yaml_ascii

compose_path_segment_re = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")

min_multi_segment_parts = 2


def has_dotted_parent_segment(parts: list[str]) -> bool:
    return len(parts) >= min_multi_segment_parts and "." in parts[0]


def escapes_compose_path(parts: list[str]) -> bool:
    return any(part.lower().endswith(".git") for part in parts) or ".." in parts


def is_untrimmed_or_empty(raw: str) -> bool:
    return not raw or raw != strip_yaml_ascii(raw)


@contextmanager
def open_compose_relative_parent_fd(
    base_dir_fd: int,
    parts: Sequence[str],
    *,
    label: str,
) -> Generator[int]:
    opened_fds: list[int] = []
    cur_fd = base_dir_fd
    try:
        for segment in parts[:-1]:
            cur_fd = open_dir_checked(
                segment,
                label=label,
                context="compose build context",
                dir_fd=cur_fd,
            )
            opened_fds.append(cur_fd)
        yield cur_fd
    finally:
        for fd in reversed(opened_fds):
            os.close(fd)


def is_invalid_compose_parts(parts: list[str]) -> bool:
    return not parts or ".." in parts


def collect_nonzero_posix_parts(rel_path: PurePosixPath) -> list[str]:
    return [part for part in rel_path.parts if part not in {"", "."}]


def compose_relative_parts(
    context_rel: str,
    dockerfile_rel: str,
    *,
    subdir_label: str,
) -> list[str]:
    rel_path = PurePosixPath(context_rel) / PurePosixPath(dockerfile_rel)
    parts = collect_nonzero_posix_parts(rel_path)
    if is_invalid_compose_parts(parts):
        raise ValueError(
            f"{subdir_label} custom Dockerfile path cannot escape directory: {rel_path.as_posix()!r}"
        )
    return parts


def validate_compose_local_path(
    raw: str,
    *,
    filename: str,
    label: str,
) -> str:
    if raw == ".":
        return raw
    if is_untrimmed_or_empty(raw):
        raise ValueError(f"{filename} {label} must stay inside task directory: {raw!r}")
    parts = raw.split("/")
    if escapes_compose_path(parts):
        raise ValueError(f"{filename} {label} cannot escape task directory: {raw!r}")
    if any(not compose_path_segment_re.fullmatch(part) for part in parts):
        raise ValueError(f"{filename} {label} must stay inside task directory: {raw!r}")
    if has_dotted_parent_segment(parts):
        raise ValueError(f"{filename} {label} must stay inside task directory: {raw!r}")
    return raw


def read_compose_relative_text(
    base_dir_fd: int,
    *,
    subdir_label: str,
    context_rel: str,
    dockerfile_rel: str,
) -> str:
    parts = compose_relative_parts(
        context_rel,
        dockerfile_rel,
        subdir_label=subdir_label,
    )
    rel_label = f"{subdir_label}/{'/'.join(parts)}"
    with open_compose_relative_parent_fd(
        base_dir_fd,
        parts,
        label=rel_label,
    ) as parent_fd:
        return read_regular_text(
            parts[-1],
            label=rel_label,
            context="Dockerfile",
            dir_fd=parent_fd,
        )
