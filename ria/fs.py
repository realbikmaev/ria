import json
import os
import re
import stat
import tomllib
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

copy_chunk_bytes = 65_536
file_mode = 0o644
exec_mode = 0o755
private_file_mode = 0o600
private_dir_mode = 0o700
exec_bit_mask = 0o111
write_bit_mask = 0o222
max_metadata_file_bytes = 256 * 1024
safe_open_flags = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
)
task_id_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True, slots=True)
class tree_limits:
    """Resource caps enforced while copying an untrusted directory tree."""

    max_depth: int
    max_files: int
    max_bytes: int
    max_dirs: int | None = None


def validate_task_id(task_id: str) -> str:
    cleaned = task_id.strip()
    if not cleaned or cleaned != task_id or not task_id_re.fullmatch(cleaned):
        raise ValueError(
            f"invalid task_id {task_id!r}: must match {task_id_re.pattern}"
        )
    return cleaned


@contextmanager
def open_regular_file_checked(
    path: Path,
    *,
    max_bytes: int,
    label: str,
    context: str,
) -> Generator[tuple[BinaryIO, os.stat_result]]:
    fd = os.open(path, safe_open_flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"special file refused in {context}: {label}")
        if st.st_nlink > 1:
            raise ValueError(f"hardlink refused in {context}: {label}")
        if st.st_size > max_bytes:
            raise ValueError(f"{context} exceeds max_bytes limit at: {label}")
        with os.fdopen(fd, "rb") as reader:
            fd = -1
            yield reader, st
    finally:
        if fd >= 0:
            os.close(fd)


def read_regular_text(
    path: Path,
    *,
    max_bytes: int = max_metadata_file_bytes,
    context: str = "file",
) -> str:
    chunks: list[bytes] = []
    total = 0
    with open_regular_file_checked(
        path, max_bytes=max_bytes, label=str(path), context=context
    ) as (reader, _):
        while chunk := reader.read(copy_chunk_bytes):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"{context} exceeds max_bytes limit at: {path}")
            chunks.append(chunk)
    return b"".join(chunks).decode("utf-8")


def copy_regular_file(
    src: Path,
    dst: Path,
    *,
    remaining_bytes: int,
    label: str,
    context: str,
    preserve_exec: bool = False,
) -> int:
    written = 0
    mode = file_mode
    with open_regular_file_checked(
        src, max_bytes=remaining_bytes, label=label, context=context
    ) as (reader, st):
        if preserve_exec and (st.st_mode & exec_bit_mask):
            mode = exec_mode
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("wb") as writer:
            while chunk := reader.read(copy_chunk_bytes):
                written += len(chunk)
                if written > remaining_bytes:
                    raise ValueError(f"{context} exceeds max_bytes limit at: {label}")
                _ = writer.write(chunk)
    if preserve_exec:
        os.chmod(dst, mode)
    return written


def copy_tree_checked(
    src: Path,
    dst: Path,
    *,
    limits: tree_limits,
    context: str,
    label_root: Path | None = None,
    skip_file: Callable[[str], bool] | None = None,
    preserve_exec: bool = False,
) -> None:
    if limits.max_depth < 0:
        raise ValueError(f"{context} exceeds max_depth ({limits.max_depth})")
    rel_base = label_root if label_root is not None else src
    dst.mkdir(parents=True, exist_ok=True)
    files_seen = 0
    dirs_seen = 0
    bytes_seen = 0
    stack: list[tuple[Path, Path, int]] = [(src, dst, 0)]

    while stack:
        cur_src, cur_dst, depth = stack.pop()
        with os.scandir(cur_src) as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                entry_st = os.lstat(entry_path)
                rel = entry_path.relative_to(rel_base).as_posix()
                match stat.S_IFMT(entry_st.st_mode):
                    case stat.S_IFLNK:
                        raise ValueError(f"symlink refused in {context}: {rel}")
                    case stat.S_IFDIR:
                        next_depth = depth + 1
                        if next_depth > limits.max_depth:
                            raise ValueError(
                                f"{context} exceeds max_depth ({limits.max_depth})"
                            )
                        dirs_seen += 1
                        if limits.max_dirs is not None and dirs_seen > limits.max_dirs:
                            raise ValueError(
                                f"{context} exceeds max_dirs ({limits.max_dirs})"
                            )
                        next_dst = cur_dst / entry.name
                        next_dst.mkdir(parents=True, exist_ok=True)
                        stack.append((entry_path, next_dst, next_depth))
                    case stat.S_IFREG:
                        if skip_file is not None and skip_file(entry.name):
                            continue
                        files_seen += 1
                        if files_seen > limits.max_files:
                            raise ValueError(
                                f"{context} exceeds max_files ({limits.max_files})"
                            )
                        copied = copy_regular_file(
                            entry_path,
                            cur_dst / entry.name,
                            remaining_bytes=limits.max_bytes - bytes_seen,
                            label=rel,
                            context=context,
                            preserve_exec=preserve_exec,
                        )
                        bytes_seen += copied
                    case _:
                        raise ValueError(f"special file refused in {context}: {rel}")


def parse_dotenv(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        try:
            parsed = cast(object, json.loads(raw_value))
            value = parsed if isinstance(parsed, str) else raw_value
        except json.JSONDecodeError:
            value = raw_value
        values[key] = value
    return values


def format_dotenv(env: Mapping[str, str]) -> str:
    return "\n".join(f"{key}={json.dumps(value)}" for key, value in env.items()) + "\n"


def write_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(text, encoding="utf-8")
    path.chmod(exec_mode)


def load_toml_file(
    path: Path, *, max_bytes: int = max_metadata_file_bytes
) -> dict[str, object]:
    text = read_regular_text(path, max_bytes=max_bytes, context="toml file")
    return cast(dict[str, object], tomllib.loads(text))


def load_task_toml(task_dir: Path) -> dict[str, object]:
    task_toml_path = task_dir / "task.toml"
    try:
        _ = os.lstat(task_toml_path)
    except FileNotFoundError as err:
        raise FileNotFoundError(
            f"not a Harbor task directory (missing {task_toml_path})"
        ) from err
    return load_toml_file(task_toml_path)


def task_id_from_toml(data: Mapping[str, object], *, fallback: str) -> str:
    metadata = data.get("metadata")
    if isinstance(metadata, Mapping):
        raw = cast(Mapping[str, object], metadata).get("task_id")
        if isinstance(raw, str) and raw.strip():
            return validate_task_id(raw)
    return validate_task_id(fallback)


def load_json_object(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
