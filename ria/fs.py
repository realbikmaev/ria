import errno
import grp
import json
import os
import pwd
import re
import stat
import tomllib
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Protocol, Self, cast

copy_chunk_bytes = 65_536
file_mode = 0o644
exec_mode = 0o755
private_file_mode = 0o600
private_exec_mode = 0o700
private_dir_mode = 0o700
exec_bit_mask = 0o111
write_bit_mask = 0o222
group_other_mask = 0o077
max_metadata_file_bytes = 256 * 1024
min_scan_entry_slack = 256
safe_open_flags = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
)
safe_write_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
safe_dir_open_flags = (
    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
)
task_id_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
dotenv_decl_prefix_re = re.compile(r"(?:export|readonly|declare|typeset)(?=[ \t])")
dotenv_flag_re = re.compile(r"-[A-Za-z0-9_-]+(?=[ \t]|$)")
dotenv_assign_head_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*")
dotenv_ident_word_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?=[ \t;\n#]|$)")
dotenv_key_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class dir_scanner(Protocol):
    def __iter__(self) -> Self: ...

    def __next__(self) -> os.DirEntry[str]: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class tree_limits:
    """Resource caps enforced while copying an untrusted directory tree."""

    max_depth: int
    max_files: int
    max_bytes: int
    max_dirs: int


@dataclass(slots=True)
class dir_walk_frame:
    fd: int
    dst_fd: int
    scanner: dir_scanner
    rel_prefix: PurePosixPath
    depth: int


def is_env_secret_filename(name: str) -> bool:
    lower = name.lower()
    return lower.startswith(".env") or lower.endswith(".env")


def is_user_private_group(st: os.stat_result) -> bool:
    try:
        pw = pwd.getpwuid(st.st_uid)
        gr = grp.getgrgid(st.st_gid)
    except KeyError:
        return False
    return (
        gr.gr_gid == pw.pw_gid
        and gr.gr_name == pw.pw_name
        and set(gr.gr_mem) <= {pw.pw_name}
    )


def has_unsafe_write_mode(st: os.stat_result) -> bool:
    if st.st_mode & stat.S_IWOTH:
        return True
    if st.st_mode & stat.S_IWGRP:
        return not is_user_private_group(st)
    return False


def validate_task_id(task_id: str) -> str:
    cleaned = task_id.strip()
    if not cleaned or cleaned != task_id or not task_id_re.fullmatch(cleaned):
        raise ValueError(
            f"invalid task_id {task_id!r}: must match {task_id_re.pattern}"
        )
    return cleaned


def open_dir_checked(
    path: str | Path,
    *,
    label: str,
    context: str,
    dir_fd: int | None = None,
) -> int:
    try:
        return os.open(path, safe_dir_open_flags, dir_fd=dir_fd)
    except OSError as err:
        if err.errno == errno.ELOOP:
            raise ValueError(f"symlink refused in {context}: {label}") from err
        if err.errno == errno.ENOTDIR:
            try:
                st = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
            except OSError:
                st = None
            if st is not None and stat.S_ISLNK(st.st_mode):
                raise ValueError(f"symlink refused in {context}: {label}") from err
            raise ValueError(f"not a directory in {context}: {label}") from err
        raise


@contextmanager
def open_regular_file_checked(
    path: str | Path,
    *,
    max_bytes: int,
    label: str,
    context: str,
    dir_fd: int | None = None,
) -> Generator[tuple[BinaryIO, os.stat_result]]:
    try:
        fd = os.open(path, safe_open_flags, dir_fd=dir_fd)
    except OSError as err:
        if err.errno == errno.ELOOP:
            raise ValueError(f"symlink refused in {context}: {label}") from err
        raise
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


def read_bounded_text(
    reader: BinaryIO,
    *,
    max_bytes: int,
    label: str,
    context: str,
) -> str:
    chunks: list[bytes] = []
    total = 0
    while chunk := reader.read(copy_chunk_bytes):
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"{context} exceeds max_bytes limit at: {label}")
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8")


def read_regular_text(
    path: str | Path,
    *,
    max_bytes: int = max_metadata_file_bytes,
    label: str | None = None,
    context: str = "file",
    dir_fd: int | None = None,
) -> str:
    display = label if label is not None else str(path)
    with open_regular_file_checked(
        path, max_bytes=max_bytes, label=display, context=context, dir_fd=dir_fd
    ) as (reader, _):
        return read_bounded_text(
            reader, max_bytes=max_bytes, label=display, context=context
        )


def choose_copy_mode(st: os.stat_result, *, preserve_exec: bool) -> int:
    is_private = (st.st_mode & group_other_mask) == 0
    is_exec = preserve_exec and bool(st.st_mode & exec_bit_mask)
    if is_private:
        return private_exec_mode if is_exec else private_file_mode
    return exec_mode if is_exec else file_mode


def open_or_create_dir_checked(
    name: str | Path,
    *,
    label: str,
    context: str,
    dir_fd: int | None = None,
) -> int:
    try:
        os.mkdir(name, dir_fd=dir_fd)
    except FileExistsError:
        pass
    return open_dir_checked(name, label=label, context=context, dir_fd=dir_fd)


def copy_regular_file(
    src: str | Path,
    dst: str | Path,
    *,
    remaining_bytes: int,
    label: str,
    context: str,
    preserve_exec: bool = False,
    dir_fd: int | None = None,
    dst_dir_fd: int | None = None,
) -> int:
    written = 0
    with open_regular_file_checked(
        src,
        max_bytes=remaining_bytes,
        label=label,
        context=context,
        dir_fd=dir_fd,
    ) as (reader, st):
        mode = choose_copy_mode(st, preserve_exec=preserve_exec)
        if dst_dir_fd is None:
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            out_fd = os.open(dst, safe_write_flags, mode)
        else:
            out_fd = os.open(dst, safe_write_flags, mode, dir_fd=dst_dir_fd)
        try:
            os.fchmod(out_fd, mode)
            with os.fdopen(out_fd, "wb") as writer:
                out_fd = -1
                while chunk := reader.read(copy_chunk_bytes):
                    written += len(chunk)
                    if written > remaining_bytes:
                        raise ValueError(
                            f"{context} exceeds max_bytes limit at: {label}"
                        )
                    _ = writer.write(chunk)
        finally:
            if out_fd >= 0:
                os.close(out_fd)
    return written


def open_walk_frame(
    fd: int,
    dst_fd: int,
    rel_prefix: PurePosixPath,
    depth: int,
) -> dir_walk_frame:
    scanner: dir_scanner = os.scandir(fd)
    return dir_walk_frame(
        fd=fd,
        dst_fd=dst_fd,
        scanner=scanner,
        rel_prefix=rel_prefix,
        depth=depth,
    )


def copy_dir_fd_checked(
    root_fd: int,
    dst: Path,
    *,
    limits: tree_limits,
    context: str,
    rel_root: PurePosixPath | None = None,
    skip_file: Callable[[str], bool] | None = None,
    skip_dir: Callable[[PurePosixPath], bool] | None = None,
    preserve_exec: bool = False,
) -> None:
    if limits.max_depth < 0:
        raise ValueError(f"{context} exceeds max_depth ({limits.max_depth})")
    if limits.max_dirs < 0:
        raise ValueError(f"{context} exceeds max_dirs ({limits.max_dirs})")
    if dst.is_symlink():
        raise ValueError(f"symlink refused in {context}: {dst}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst_root_fd = open_or_create_dir_checked(dst, label=str(dst), context=context)
    files_seen = 0
    dirs_seen = 0
    bytes_seen = 0
    entries_seen = 0
    max_entries = (limits.max_files + limits.max_dirs) * 2 + min_scan_entry_slack
    stack: list[dir_walk_frame] = []

    try:
        stack.append(
            open_walk_frame(
                root_fd,
                dst_root_fd,
                rel_root if rel_root is not None else PurePosixPath(),
                0,
            )
        )
        while stack:
            frame = stack[-1]
            entry = next(frame.scanner, None)
            if entry is None:
                finished = stack.pop()
                finished.scanner.close()
                if finished.fd != root_fd:
                    os.close(finished.fd)
                if finished.dst_fd != dst_root_fd:
                    os.close(finished.dst_fd)
                continue

            entries_seen += 1
            if entries_seen > max_entries:
                raise ValueError(
                    f"{context} exceeds directory entry scan cap ({max_entries})"
                )

            name = entry.name
            entry_rel = frame.rel_prefix / name
            rel = entry_rel.as_posix()
            entry_st = os.stat(name, dir_fd=frame.fd, follow_symlinks=False)

            match stat.S_IFMT(entry_st.st_mode):
                case stat.S_IFLNK:
                    raise ValueError(f"symlink refused in {context}: {rel}")
                case stat.S_IFDIR:
                    if skip_dir is not None and skip_dir(entry_rel):
                        continue
                    next_depth = frame.depth + 1
                    if next_depth > limits.max_depth:
                        raise ValueError(
                            f"{context} exceeds max_depth ({limits.max_depth})"
                        )
                    dirs_seen += 1
                    if dirs_seen > limits.max_dirs:
                        raise ValueError(
                            f"{context} exceeds max_dirs ({limits.max_dirs})"
                        )
                    child_fd = open_dir_checked(
                        name, label=rel, context=context, dir_fd=frame.fd
                    )
                    child_dst_fd = -1
                    try:
                        child_dst_fd = open_or_create_dir_checked(
                            name, label=rel, context=context, dir_fd=frame.dst_fd
                        )
                        child_frame = open_walk_frame(
                            child_fd, child_dst_fd, entry_rel, next_depth
                        )
                    except BaseException:
                        if child_dst_fd >= 0:
                            os.close(child_dst_fd)
                        os.close(child_fd)
                        raise
                    stack.append(child_frame)
                case stat.S_IFREG:
                    if skip_file is not None and skip_file(name):
                        continue
                    files_seen += 1
                    if files_seen > limits.max_files:
                        raise ValueError(
                            f"{context} exceeds max_files ({limits.max_files})"
                        )
                    copied = copy_regular_file(
                        name,
                        name,
                        remaining_bytes=limits.max_bytes - bytes_seen,
                        label=rel,
                        context=context,
                        preserve_exec=preserve_exec,
                        dir_fd=frame.fd,
                        dst_dir_fd=frame.dst_fd,
                    )
                    bytes_seen += copied
                case _:
                    raise ValueError(f"special file refused in {context}: {rel}")
    finally:
        for leftover in stack:
            leftover.scanner.close()
            if leftover.fd != root_fd:
                os.close(leftover.fd)
            if leftover.dst_fd != dst_root_fd:
                os.close(leftover.dst_fd)
        os.close(dst_root_fd)


def copy_tree_checked(
    src: Path,
    dst: Path,
    *,
    limits: tree_limits,
    context: str,
    label_root: Path | None = None,
    skip_file: Callable[[str], bool] | None = None,
    skip_dir: Callable[[PurePosixPath], bool] | None = None,
    preserve_exec: bool = False,
) -> None:
    rel_root = (
        PurePosixPath(src.relative_to(label_root).as_posix())
        if label_root is not None
        else PurePosixPath()
    )
    root_fd = open_dir_checked(src, label=str(src), context=context)
    try:
        copy_dir_fd_checked(
            root_fd,
            dst,
            limits=limits,
            context=context,
            rel_root=rel_root,
            skip_file=skip_file,
            skip_dir=skip_dir,
            preserve_exec=preserve_exec,
        )
    finally:
        os.close(root_fd)


def read_dotenv_shell_word(text: str, idx: int) -> tuple[str, int]:
    n = len(text)
    out: list[str] = []
    while idx < n:
        ch = text[idx]
        if ch in {" ", "\t", "\n", ";"}:
            break
        if ch == "#" and not out:
            break
        if ch == "'":
            idx += 1
            end = text.find("'", idx)
            if end == -1:
                out.append(text[idx:])
                return "".join(out), n
            out.append(text[idx:end])
            idx = end + 1
            continue
        if ch == '"':
            idx += 1
            while idx < n:
                inner = text[idx]
                if inner == '"':
                    idx += 1
                    break
                if inner == "\\" and idx + 1 < n:
                    nxt = text[idx + 1]
                    match nxt:
                        case "\n":
                            pass
                        case "n":
                            out.append("\n")
                        case "r":
                            out.append("\r")
                        case "t":
                            out.append("\t")
                        case '"' | "\\" | "$" | "`":
                            out.append(nxt)
                        case _:
                            out.append("\\")
                            out.append(nxt)
                    idx += 2
                    continue
                out.append(inner)
                idx += 1
            continue
        if ch == "\\":
            if idx + 1 < n:
                nxt = text[idx + 1]
                if nxt != "\n":
                    out.append(nxt)
                idx += 2
            else:
                idx += 1
            continue
        out.append(ch)
        idx += 1
    return "".join(out), idx


def strip_unquoted_dotenv_comment(raw: str) -> str:
    for idx, ch in enumerate(raw):
        if ch == "#" and (idx == 0 or raw[idx - 1].isspace()):
            return raw[:idx].rstrip()
    return raw.rstrip()


def first_word_has_quote_or_escape(text: str, idx: int) -> bool:
    n = len(text)
    pos = idx
    while pos < n and text[pos] not in {" ", "\t", "\n", ";"}:
        if text[pos] in {'"', "'", "\\"}:
            return True
        pos += 1
    return False


def parse_dotenv_entries(text: str) -> list[tuple[str, str]]:
    clean = text.removeprefix("\ufeff").replace("\r\n", "\n")
    n = len(clean)
    idx = 0
    entries: list[tuple[str, str]] = []
    while idx < n:
        while idx < n and clean[idx] in {" ", "\t", "\n", ";"}:
            idx += 1
        if idx >= n:
            break
        if clean[idx] == "#":
            nl = clean.find("\n", idx)
            idx = n if nl == -1 else nl + 1
            continue

        has_decl_prefix = False
        decl_match = dotenv_decl_prefix_re.match(clean, idx)
        if decl_match is not None:
            has_decl_prefix = True
            idx = decl_match.end()
            while True:
                while idx < n and clean[idx] in {" ", "\t"}:
                    idx += 1
                flag_match = dotenv_flag_re.match(clean, idx)
                if flag_match is None:
                    break
                idx = flag_match.end()

        while idx < n:
            while idx < n and clean[idx] in {" ", "\t"}:
                idx += 1
            if idx >= n or clean[idx] in {"\n", ";"}:
                break
            if clean[idx] == "#":
                nl = clean.find("\n", idx)
                idx = n if nl == -1 else nl
                break
            head_match = dotenv_assign_head_re.match(clean, idx)
            if head_match is None:
                if has_decl_prefix:
                    ident_match = dotenv_ident_word_re.match(clean, idx)
                    if ident_match is not None:
                        idx = ident_match.end()
                        continue
                nl = clean.find("\n", idx)
                idx = n if nl == -1 else nl
                break
            key = head_match.group(1)
            idx = head_match.end()
            if idx >= n or clean[idx] == "\n":
                entries.append((key, ""))
                break
            if has_decl_prefix or first_word_has_quote_or_escape(clean, idx):
                value, idx = read_dotenv_shell_word(clean, idx)
                entries.append((key, value))
                continue
            nl = clean.find("\n", idx)
            line_end = n if nl == -1 else nl
            value = strip_unquoted_dotenv_comment(clean[idx:line_end])
            entries.append((key, value))
            idx = line_end
            break
    return entries


def parse_dotenv(text: str) -> dict[str, str]:
    return dict(parse_dotenv_entries(text))


def write_executable(path: Path, text: str, *, mode: int = exec_mode) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(text, encoding="utf-8")
    path.chmod(mode)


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
