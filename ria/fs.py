import errno
import grp
import json
import os
import pwd
import re
import secrets
import stat
import sys
import tomllib
import unicodedata
from collections.abc import Generator, Mapping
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
max_json_nesting_depth = 64
max_dotenv_scan_depth = 32
max_dotenv_scan_dirs = 4096
max_dotenv_scan_entries = 65_536
min_scan_entry_slack = 256
safe_open_flags = (
    os.O_RDONLY
    | getattr(
        os,
        "O_NOFOLLOW",
        0,
    )
    | getattr(
        os,
        "O_NONBLOCK",
        0,
    )
)
safe_write_flags = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(
        os,
        "O_NOFOLLOW",
        0,
    )
)
safe_dir_open_flags = (
    os.O_RDONLY
    | getattr(
        os,
        "O_DIRECTORY",
        0,
    )
    | getattr(
        os,
        "O_NOFOLLOW",
        0,
    )
)
task_id_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
json_struct_token_re = re.compile(r'["{}\[\]]')
json_string_escape_re = re.compile(r'["\\]')
max_misbehavior_chars = 512
byte_escape_limit = 0x100
bmp_escape_limit = 0x10000
max_unicode_codepoint = 0x10FFFF
ansi_hex_byte_digits = 2
ansi_octal_max_digits = 3
unsafe_diagnostic_categories = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
dotenv_quote_or_escape_chars = frozenset({'"', "'", "\\"})
dotenv_dollar_quote_chars = frozenset({"'", '"'})
dotenv_stmt_stop_chars = frozenset({"\n", ";", "&", "|", "(", ")", "{", "}"})
dotenv_space_chars = frozenset({" ", "\t"})


class tree_copy_filter(Protocol):
    def should_skip_dir(self, rel: PurePosixPath) -> bool: ...

    def should_skip_file(
        self,
        name: str,
        rel: PurePosixPath,
    ) -> bool: ...


def is_symlink_stat(st: os.stat_result | None) -> bool:
    return st is not None and stat.S_ISLNK(st.st_mode)


def is_errno(err: OSError, code: int) -> bool:
    return err.errno == code


def is_untrusted_root_target(
    segments: list[str],
    require_trusted_target: bool,
    cur_fd: int,
    *,
    expected_uid: int | None,
) -> bool:
    return (
        not segments
        and require_trusted_target
        and not is_trusted_dir_stat(
            os.fstat(cur_fd),
            expected_uid=expected_uid,
            fd=cur_fd,
        )
    )


def is_untrusted_parent_for_create(
    require_trusted_ancestors: bool,
    require_trusted_target: bool,
    cur_fd: int,
    *,
    expected_uid: int | None,
) -> bool:
    return (
        require_trusted_ancestors or require_trusted_target
    ) and not is_trusted_dir_stat(
        os.fstat(cur_fd),
        expected_uid=expected_uid,
        fd=cur_fd,
    )


def is_untrusted_target_hop(
    is_last: bool,
    require_trusted_target: bool,
    st: os.stat_result,
    *,
    expected_uid: int | None,
    fd: int,
) -> bool:
    return (
        is_last
        and require_trusted_target
        and not is_trusted_dir_stat(
            st,
            expected_uid=expected_uid,
            fd=fd,
        )
    )


def is_untrusted_ancestor_hop(
    is_last: bool,
    require_trusted_ancestors: bool,
    st: os.stat_result,
    *,
    expected_uid: int | None,
    fd: int,
) -> bool:
    return (
        not is_last
        and require_trusted_ancestors
        and not is_trusted_ancestor_stat(
            st,
            expected_uid=expected_uid,
            fd=fd,
        )
    )


def is_root_symlink_stat(st: os.stat_result | None) -> bool:
    return st is not None and stat.S_ISLNK(st.st_mode) and st.st_uid == 0


def is_darwin_root_symlink_hop(
    idx: int,
    canonical_parts: list[str],
    seg: str,
) -> bool:
    return (
        idx == 0
        and sys.platform == "darwin"
        and not canonical_parts
        and seg in darwin_root_symlinks
    )


def collect_path_segments(raw_abs: Path) -> list[str]:
    return [part for part in raw_abs.parts[1:] if part not in {"", "."}]


def write_regular_bytes_pinned(
    parent_fd: int,
    leaf: str,
    data: bytes,
    *,
    mode: int = file_mode,
    overwrite: bool = False,
    label: str,
    context: str,
) -> None:
    if not overwrite:
        try:
            fd = os.open(
                leaf,
                safe_write_flags,
                mode,
                dir_fd=parent_fd,
            )
        except OSError as err:
            if is_errno(err, errno.ELOOP):
                raise ValueError(f"symlink refused in {context}: {label}") from err
            if is_errno(err, errno.EEXIST):
                try:
                    st = os.stat(
                        leaf,
                        dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                except OSError:
                    st = None
                if is_symlink_stat(st):
                    raise ValueError(f"symlink refused in {context}: {label}") from err
            raise
        try:
            os.fchmod(fd, mode)
            with os.fdopen(fd, "wb") as writer:
                fd = -1
                _ = writer.write(data)
        finally:
            if fd >= 0:
                os.close(fd)
        return

    try:
        existing_st = os.stat(
            leaf,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        existing_st = None
    if existing_st is not None:
        if stat.S_ISLNK(existing_st.st_mode):
            raise ValueError(f"symlink refused in {context}: {label}")
        if not stat.S_ISREG(existing_st.st_mode):
            raise ValueError(f"special file refused in {context}: {label}")

    tmp_name = f".ria-tmp-{secrets.token_hex(8)}"
    fd = os.open(
        tmp_name,
        safe_write_flags,
        mode,
        dir_fd=parent_fd,
    )
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as writer:
            fd = -1
            _ = writer.write(data)
        os.replace(
            tmp_name,
            leaf,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp_name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass
        raise


def is_invalid_task_id_text(cleaned: str, raw: str) -> bool:
    return not cleaned or cleaned != raw or not task_id_re.fullmatch(cleaned)


def exceeds_max_chars(escaped: str, max_chars: int | None) -> bool:
    return max_chars is not None and len(escaped) > max_chars


def is_safe_diagnostic_char(ch: str) -> bool:
    return unicodedata.category(ch) not in unsafe_diagnostic_categories


def escape_diagnostic_char(ch: str) -> str:
    match ch:
        case "\n":
            return "\\n"
        case "\r":
            return "\\r"
        case "\t":
            return "\\t"
        case _:
            if is_safe_diagnostic_char(ch):
                return ch
            code = ord(ch)
            if code < byte_escape_limit:
                return f"\\x{code:02x}"
            if code < bmp_escape_limit:
                return f"\\u{code:04x}"
            return f"\\U{code:08x}"


def sanitize_utf8_text(text: str) -> str:
    return text.encode("utf-8", errors="surrogateescape").decode(
        "utf-8", errors="replace"
    )


def is_disallowed_hardlink(st: os.stat_result, *, allow_hardlinks: bool) -> bool:
    return not allow_hardlinks and st.st_nlink > 1


def is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_foreign_owner(st: os.stat_result, *, require_owner: bool) -> bool:
    return require_owner and st.st_uid != os.geteuid()


def load_toml_file(
    path: Path, *, max_bytes: int = max_metadata_file_bytes
) -> dict[str, object]:
    text = read_regular_text(
        path,
        max_bytes=max_bytes,
        context="toml file",
    )
    return cast(dict[str, object], tomllib.loads(text))


def choose_copy_mode(st: os.stat_result, *, preserve_exec: bool) -> int:
    is_private = (st.st_mode & group_other_mask) == 0
    is_exec = preserve_exec and bool(st.st_mode & exec_bit_mask)
    if is_private:
        return private_exec_mode if is_exec else private_file_mode
    return exec_mode if is_exec else file_mode


def is_unquoted_comment_start(
    ch: str,
    raw: str,
    idx: int,
) -> bool:
    return ch == "#" and (idx == 0 or raw[idx - 1].isspace())


def strip_unquoted_dotenv_comment(raw: str) -> str:
    for idx, ch in enumerate(raw):
        if is_unquoted_comment_start(
            ch,
            raw,
            idx,
        ):
            return raw[:idx].rstrip()
    return raw.rstrip()


def is_dotenv_dollar_quote_at(
    text: str,
    pos: int,
    length: int,
) -> bool:
    return (
        text[pos] == "$"
        and pos + 1 < length
        and text[pos + 1] in dotenv_dollar_quote_chars
    )


def is_dotenv_quote_or_escape_at(text: str, pos: int) -> bool:
    return text[pos] in dotenv_quote_or_escape_chars


def first_word_has_quote_or_escape(text: str, idx: int) -> bool:
    n = len(text)
    pos = idx
    while pos < n and text[pos] not in dotenv_word_stop_chars:
        if is_dotenv_quote_or_escape_at(text, pos):
            return True
        if is_dotenv_dollar_quote_at(
            text,
            pos,
            n,
        ):
            return True
        pos += 1
    return False


def needs_dotenv_shell_word(
    clean: str,
    idx: int,
    *,
    has_decl_prefix: bool,
) -> bool:
    return has_decl_prefix or first_word_has_quote_or_escape(clean, idx)


def matches_pattern_at(
    pattern: re.Pattern[str],
    text: str,
    idx: int,
) -> bool:
    return pattern.match(text, idx) is not None


def has_trailing_space_split(
    head_match: re.Match[str],
    *,
    include_shell_splits: bool,
) -> bool:
    return include_shell_splits and head_match.group(0)[-1] in dotenv_space_chars


def is_dotenv_line_end(
    text: str,
    idx: int,
    length: int,
) -> bool:
    return idx >= length or text[idx] == "\n"


def is_escaped_backslash(
    ch: str,
    idx: int,
    length: int,
) -> bool:
    return ch == "\\" and idx + 1 < length


def is_localized_quote_start(
    ch: str,
    text: str,
    idx: int,
    length: int,
) -> bool:
    return ch == "$" and idx + 1 < length and text[idx + 1] == '"'


def read_ansi_c_quoted(text: str, idx: int) -> tuple[str, int]:
    n = len(text)
    out: list[str] = []
    while idx < n:
        ch = text[idx]
        if ch == "'":
            return "".join(out), idx + 1
        if is_escaped_backslash(
            ch,
            idx,
            n,
        ):
            nxt = text[idx + 1]
            idx += 2
            match nxt:
                case "n":
                    out.append("\n")
                case "r":
                    out.append("\r")
                case "t":
                    out.append("\t")
                case "a":
                    out.append("\a")
                case "b":
                    out.append("\b")
                case "e" | "E":
                    out.append("\x1b")
                case "f":
                    out.append("\f")
                case "v":
                    out.append("\v")
                case "'" | '"' | "\\" | "?":
                    out.append(nxt)
                case "x":
                    hex_end = idx
                    while (
                        hex_end < n
                        and hex_end - idx < ansi_hex_byte_digits
                        and text[hex_end] in "0123456789abcdefABCDEF"
                    ):
                        hex_end += 1
                    if hex_end > idx:
                        out.append(chr(int(text[idx:hex_end], 16)))
                        idx = hex_end
                    else:
                        out.append("\\x")
                case "u" | "U":
                    max_hex = 4 if nxt == "u" else 8
                    hex_end = idx
                    while (
                        hex_end < n
                        and hex_end - idx < max_hex
                        and text[hex_end] in "0123456789abcdefABCDEF"
                    ):
                        hex_end += 1
                    if hex_end > idx:
                        code = int(text[idx:hex_end], 16)
                        if 0 <= code <= max_unicode_codepoint:
                            out.append(chr(code))
                        idx = hex_end
                    else:
                        out.append("\\" + nxt)
                case _ if nxt in "01234567":
                    oct_digits = [nxt]
                    while (
                        len(oct_digits) < ansi_octal_max_digits
                        and idx < n
                        and text[idx] in "01234567"
                    ):
                        oct_digits.append(text[idx])
                        idx += 1
                    out.append(chr(int("".join(oct_digits), 8) & 0xFF))
                case _:
                    out.append("\\")
                    out.append(nxt)
            continue
        out.append(ch)
        idx += 1
    return "".join(out), n


def is_ansi_c_quote_start(
    ch: str,
    text: str,
    idx: int,
    length: int,
) -> bool:
    return ch == "$" and idx + 1 < length and text[idx + 1] == "'"


def is_inline_comment_start(ch: str, out: list[str]) -> bool:
    return ch == "#" and not out


def read_dotenv_shell_word(text: str, idx: int) -> tuple[str, int]:
    n = len(text)
    out: list[str] = []
    while idx < n:
        ch = text[idx]
        if ch in dotenv_word_stop_chars:
            break
        if is_inline_comment_start(ch, out):
            break
        if is_ansi_c_quote_start(
            ch,
            text,
            idx,
            n,
        ):
            seg, idx = read_ansi_c_quoted(text, idx + 2)
            out.append(seg)
            continue
        if is_localized_quote_start(
            ch,
            text,
            idx,
            n,
        ):
            idx += 1
            ch = '"'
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
                if is_escaped_backslash(
                    inner,
                    idx,
                    n,
                ):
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
                idx += 2
                if nxt == "\n":
                    if not out:
                        while idx < n and text[idx] in {" ", "\t"}:
                            idx += 1
                else:
                    out.append(nxt)
            else:
                idx += 1
            continue
        out.append(ch)
        idx += 1
    return "".join(out), idx


def is_dotenv_stmt_end(
    text: str,
    idx: int,
    length: int,
) -> bool:
    return idx >= length or text[idx] in dotenv_stmt_stop_chars


def is_hash_at(text: str, idx: int) -> bool:
    return text[idx] == "#"


def is_other_group_with_extra_members(
    other_gr: grp.struct_group,
    st: os.stat_result,
    pw: pwd.struct_passwd,
) -> bool:
    return other_gr.gr_gid == st.st_gid and not (set(other_gr.gr_mem) <= {pw.pw_name})


def is_other_user_sharing_gid(other_pw: pwd.struct_passwd, st: os.stat_result) -> bool:
    return other_pw.pw_uid != st.st_uid and other_pw.pw_gid == st.st_gid


dotenv_decl_prefix_re = re.compile(r"(?:export|readonly|declare|typeset)(?=[ \t])")
dotenv_flag_re = re.compile(r"-[A-Za-z0-9_-]+(?=[ \t]|$)")
dotenv_assign_head_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*")
dotenv_ident_word_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?=[ \t;\n#]|$)")
darwin_root_symlinks = frozenset({"var", "tmp"})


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


@dataclass(frozen=True, slots=True)
class dir_walk_frame:
    fd: int
    dst_fd: int
    scanner: dir_scanner
    rel_prefix: PurePosixPath
    depth: int


def matches_user_private_group(pw: pwd.struct_passwd, gr: grp.struct_group) -> bool:
    return (
        gr.gr_gid == pw.pw_gid
        and gr.gr_name == pw.pw_name
        and set(gr.gr_mem) <= {pw.pw_name}
    )


def is_user_private_group(st: os.stat_result) -> bool:
    try:
        pw = pwd.getpwuid(st.st_uid)
        gr = grp.getgrgid(st.st_gid)
        if not matches_user_private_group(pw, gr):
            return False
        for other_pw in pwd.getpwall():
            if is_other_user_sharing_gid(other_pw, st):
                return False
        for other_gr in grp.getgrall():
            if is_other_group_with_extra_members(
                other_gr,
                st,
                pw,
            ):
                return False
    except KeyError, OSError:
        return False
    return True


posix_acl_access_xattr = "system.posix_acl_access"
acl_absent_errnos: frozenset[int] = frozenset(
    err
    for err in (
        getattr(
            errno,
            "ENODATA",
            None,
        ),
        getattr(
            errno,
            "ENOTSUP",
            None,
        ),
        getattr(
            errno,
            "EOPNOTSUPP",
            None,
        ),
    )
    if isinstance(err, int)
)


def has_posix_access_acl(fd: int | None) -> bool:
    if sys.platform != "linux":
        return False
    if fd is None:
        return True
    getxattr_fn = getattr(
        os,
        "getxattr",
        None,
    )
    if not callable(getxattr_fn):
        return True
    try:
        raw = cast(bytes, getxattr_fn(fd, posix_acl_access_xattr))
    except OSError as err:
        return err.errno not in acl_absent_errnos
    return bool(raw)


def has_mode_bits(mode: int, mask: int) -> bool:
    return bool(mode & mask)


def is_skipped_tree_file(
    tree_filter: tree_copy_filter | None,
    name: str,
    entry_rel: PurePosixPath,
) -> bool:
    return tree_filter is not None and tree_filter.should_skip_file(name, entry_rel)


def is_skipped_tree_dir(
    tree_filter: tree_copy_filter | None,
    entry_rel: PurePosixPath,
) -> bool:
    return tree_filter is not None and tree_filter.should_skip_dir(entry_rel)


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


def open_dir_checked(
    path: str | Path,
    *,
    label: str,
    context: str,
    dir_fd: int | None = None,
) -> int:
    try:
        return os.open(
            path,
            safe_dir_open_flags,
            dir_fd=dir_fd,
        )
    except OSError as err:
        if is_errno(err, errno.ELOOP):
            raise ValueError(f"symlink refused in {context}: {label}") from err
        if is_errno(err, errno.ENOTDIR):
            try:
                st = os.stat(
                    path,
                    dir_fd=dir_fd,
                    follow_symlinks=False,
                )
            except OSError:
                st = None
            if is_symlink_stat(st):
                raise ValueError(f"symlink refused in {context}: {label}") from err
            raise ValueError(f"not a directory in {context}: {label}") from err
        raise


def read_regular_text(
    path: str | Path,
    *,
    max_bytes: int = max_metadata_file_bytes,
    label: str | None = None,
    context: str = "file",
    dir_fd: int | None = None,
    allow_hardlinks: bool = False,
) -> str:
    display = label if label is not None else str(path)
    with open_regular_file_checked(
        path,
        max_bytes=max_bytes,
        label=display,
        context=context,
        dir_fd=dir_fd,
        allow_hardlinks=allow_hardlinks,
    ) as (reader, _):
        return read_bounded_text(
            reader,
            max_bytes=max_bytes,
            label=display,
            context=context,
        )


def open_dir_no_symlinks(
    path: Path,
    *,
    context: str,
    allow_create: bool = False,
    create_mode: int = exec_mode,
    require_trusted_ancestors: bool = False,
    require_trusted_target: bool = False,
    expected_uid: int | None = None,
) -> tuple[int, Path]:
    if ".." in path.parts:
        raise ValueError(f"{context} path cannot contain '..': {path}")
    raw_abs = path if path.is_absolute() else (Path.cwd() / path)
    segments = collect_path_segments(raw_abs)
    if ".." in segments:
        raise ValueError(f"{context} path cannot contain '..': {path}")

    cur_fd = open_dir_checked(
        "/",
        label="/",
        context=context,
    )
    canonical_parts: list[str] = []
    try:
        for idx, seg in enumerate(segments):
            if is_darwin_root_symlink_hop(
                idx,
                canonical_parts,
                seg,
            ):
                try:
                    top_st = os.stat(
                        seg,
                        dir_fd=cur_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    top_st = None
                if is_root_symlink_stat(top_st):
                    priv_fd = open_dir_checked(
                        "private",
                        label="/private",
                        context=context,
                        dir_fd=cur_fd,
                    )
                    try:
                        if is_untrusted_ancestor_hop(
                            False,
                            require_trusted_ancestors,
                            os.fstat(priv_fd),
                            expected_uid=expected_uid,
                            fd=priv_fd,
                        ):
                            raise ValueError(
                                f"untrusted ancestor directory in {context}: /private"
                            )
                        seg_fd = open_dir_checked(
                            seg,
                            label=f"/private/{seg}",
                            context=context,
                            dir_fd=priv_fd,
                        )
                    except BaseException:
                        os.close(priv_fd)
                        raise
                    os.close(priv_fd)
                    seg_st = os.fstat(seg_fd)
                    is_last = idx == len(segments) - 1
                    if is_untrusted_target_hop(
                        is_last,
                        require_trusted_target,
                        seg_st,
                        expected_uid=expected_uid,
                        fd=seg_fd,
                    ):
                        os.close(seg_fd)
                        raise ValueError(
                            f"untrusted target directory in {context}: /private/{seg}"
                        )
                    if is_untrusted_ancestor_hop(
                        is_last,
                        require_trusted_ancestors,
                        seg_st,
                        expected_uid=expected_uid,
                        fd=seg_fd,
                    ):
                        os.close(seg_fd)
                        raise ValueError(
                            f"untrusted ancestor directory in {context}: /private/{seg}"
                        )
                    os.close(cur_fd)
                    cur_fd = seg_fd
                    canonical_parts = ["private", seg]
                    continue

            hop_path = Path(
                "/",
                *canonical_parts,
                seg,
            )
            try:
                _ = os.stat(
                    seg,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError as err:
                if not allow_create:
                    raise FileNotFoundError(
                        f"directory not found in {context}: {hop_path}"
                    ) from err
                if is_untrusted_parent_for_create(
                    require_trusted_ancestors,
                    require_trusted_target,
                    cur_fd,
                    expected_uid=expected_uid,
                ):
                    parent_path = Path("/", *canonical_parts)
                    raise ValueError(
                        f"untrusted parent directory in {context}: {parent_path}"
                    ) from err
                try:
                    os.mkdir(
                        seg,
                        create_mode,
                        dir_fd=cur_fd,
                    )
                except FileExistsError:
                    pass

            next_fd = open_dir_checked(
                seg,
                label=str(hop_path),
                context=context,
                dir_fd=cur_fd,
            )
            next_st = os.fstat(next_fd)
            is_last = idx == len(segments) - 1
            if is_untrusted_target_hop(
                is_last,
                require_trusted_target,
                next_st,
                expected_uid=expected_uid,
                fd=next_fd,
            ):
                os.close(next_fd)
                raise ValueError(f"untrusted target directory in {context}: {hop_path}")
            if is_untrusted_ancestor_hop(
                is_last,
                require_trusted_ancestors,
                next_st,
                expected_uid=expected_uid,
                fd=next_fd,
            ):
                os.close(next_fd)
                raise ValueError(
                    f"untrusted ancestor directory in {context}: {hop_path}"
                )
            os.close(cur_fd)
            cur_fd = next_fd
            canonical_parts.append(seg)

        if is_untrusted_root_target(
            segments,
            require_trusted_target,
            cur_fd,
            expected_uid=expected_uid,
        ):
            raise ValueError(f"untrusted target directory in {context}: /")
        return cur_fd, Path("/", *canonical_parts)
    except BaseException:
        os.close(cur_fd)
        raise


def write_regular_text_pinned(
    parent_fd: int,
    leaf: str,
    text: str,
    *,
    mode: int = file_mode,
    overwrite: bool = False,
    label: str,
    context: str,
) -> None:
    write_regular_bytes_pinned(
        parent_fd,
        leaf,
        text.encode("utf-8"),
        mode=mode,
        overwrite=overwrite,
        label=label,
        context=context,
    )


def validate_task_id(task_id: str) -> str:
    cleaned = task_id.strip()
    if is_invalid_task_id_text(cleaned, task_id):
        raise ValueError(
            f"invalid task_id {task_id!r}: must match {task_id_re.pattern}"
        )
    return cleaned


def sanitize_terminal_text(text: str, *, max_chars: int | None = None) -> str:
    repaired = sanitize_utf8_text(text)
    escaped = "".join(escape_diagnostic_char(ch) for ch in repaired)
    if exceeds_max_chars(escaped, max_chars):
        assert max_chars is not None
        return f"{escaped[: max(0, max_chars - 3)]}..."
    return escaped


@contextmanager
def open_regular_file_checked(
    path: str | Path,
    *,
    max_bytes: int,
    label: str,
    context: str,
    dir_fd: int | None = None,
    allow_hardlinks: bool = False,
) -> Generator[tuple[BinaryIO, os.stat_result]]:
    try:
        fd = os.open(
            path,
            safe_open_flags,
            dir_fd=dir_fd,
        )
    except OSError as err:
        if is_errno(err, errno.ELOOP):
            raise ValueError(f"symlink refused in {context}: {label}") from err
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"special file refused in {context}: {label}")
        if is_disallowed_hardlink(st, allow_hardlinks=allow_hardlinks):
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


def is_trusted_dir_stat(
    st: os.stat_result,
    *,
    expected_uid: int | None = None,
    fd: int | None = None,
) -> bool:
    uid = os.geteuid() if expected_uid is None else expected_uid
    return (
        stat.S_ISDIR(st.st_mode)
        and st.st_uid == uid
        and not has_unsafe_write_mode(st, fd=fd)
    )


def is_env_secret_filename(name: str) -> bool:
    lower = name.lower()
    return lower.startswith(".env") or lower.endswith(".env")


def task_id_from_toml(data: Mapping[str, object], *, fallback: str) -> str:
    metadata = data.get("metadata")
    if isinstance(metadata, Mapping):
        raw = cast(Mapping[str, object], metadata).get("task_id")
        if is_nonempty_str(raw):
            return validate_task_id(cast(str, raw))
    return validate_task_id(fallback)


def remove_tree_at_fd(
    parent_fd: int,
    leaf: str,
    *,
    label: str,
    context: str,
    require_owner: bool = True,
) -> None:
    try:
        st = os.stat(
            leaf,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"symlink refused in {context}: {label}")
    if is_foreign_owner(st, require_owner=require_owner):
        raise ValueError(f"foreign-owned entry refused in {context}: {label}")
    if not stat.S_ISDIR(st.st_mode):
        os.unlink(leaf, dir_fd=parent_fd)
        return

    root_fd = open_dir_checked(
        leaf,
        label=label,
        context=context,
        dir_fd=parent_fd,
    )
    root_st = os.fstat(root_fd)
    if is_foreign_owner(root_st, require_owner=require_owner):
        os.close(root_fd)
        raise ValueError(f"foreign-owned directory refused in {context}: {label}")

    stack: list[tuple[int, str, str, list[str] | None]] = [(root_fd, leaf, label, None)]
    try:
        while stack:
            cur_fd, cur_name, cur_label, pending = stack[-1]
            if pending is None:
                with os.scandir(cur_fd) as scanner:
                    pending = [entry.name for entry in scanner]
                stack[-1] = (cur_fd, cur_name, cur_label, pending)
            if not pending:
                _ = stack.pop()
                os.close(cur_fd)
                target_parent = stack[-1][0] if stack else parent_fd
                os.rmdir(cur_name, dir_fd=target_parent)
                continue
            child_name = pending.pop()
            child_label = f"{cur_label}/{child_name}"
            try:
                child_st = os.stat(
                    child_name,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(child_st.st_mode):
                raise ValueError(f"symlink refused in {context}: {child_label}")
            if is_foreign_owner(child_st, require_owner=require_owner):
                raise ValueError(
                    f"foreign-owned entry refused in {context}: {child_label}"
                )
            if stat.S_ISDIR(child_st.st_mode):
                child_fd = open_dir_checked(
                    child_name,
                    label=child_label,
                    context=context,
                    dir_fd=cur_fd,
                )
                child_fd_st = os.fstat(child_fd)
                if is_foreign_owner(child_fd_st, require_owner=require_owner):
                    os.close(child_fd)
                    raise ValueError(
                        f"foreign-owned directory refused in {context}: {child_label}"
                    )
                stack.append((child_fd, child_name, child_label, None))
            else:
                os.unlink(child_name, dir_fd=cur_fd)
    finally:
        for leftover_fd, _, _, _ in stack:
            os.close(leftover_fd)


def load_task_toml(task_dir: Path) -> dict[str, object]:
    task_toml_path = task_dir / "task.toml"
    try:
        _ = os.lstat(task_toml_path)
    except FileNotFoundError as err:
        raise FileNotFoundError(
            f"not a Harbor task directory (missing {task_toml_path})"
        ) from err
    return load_toml_file(task_toml_path)


def is_trusted_file_stat(
    st: os.stat_result,
    *,
    expected_uid: int | None = None,
    fd: int | None = None,
) -> bool:
    uid = os.geteuid() if expected_uid is None else expected_uid
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_nlink == 1
        and st.st_uid == uid
        and not has_unsafe_write_mode(st, fd=fd)
    )


def ensure_no_dotenv_entries_in_tree(
    root: Path,
    *,
    context: str,
    max_depth: int = max_dotenv_scan_depth,
    max_dirs: int = max_dotenv_scan_dirs,
    max_entries: int = max_dotenv_scan_entries,
) -> None:
    root_fd = open_dir_checked(
        root,
        label=str(root),
        context=context,
    )
    stack: list[tuple[int, PurePosixPath, int]] = [(root_fd, PurePosixPath("."), 0)]
    dirs_seen = 0
    entries_seen = 0
    try:
        while stack:
            cur_fd, rel_base, depth = stack.pop()
            subdirs: list[tuple[int, PurePosixPath, int]] = []
            try:
                names: list[str] = []
                with os.scandir(cur_fd) as scanner:
                    for entry in scanner:
                        entries_seen += 1
                        if entries_seen > max_entries:
                            raise ValueError(
                                f"{context} exceeds entry cap ({max_entries})"
                            )
                        names.append(entry.name)
                names.sort()
                for name in names:
                    rel_path = (
                        PurePosixPath(name)
                        if rel_base == PurePosixPath(".")
                        else rel_base / name
                    )
                    rel_text = sanitize_terminal_text(rel_path.as_posix())
                    if is_env_secret_filename(name):
                        raise ValueError(
                            f"unexpected dotenv file or directory in {context}: {rel_text}; remove .env* files and directories from task bundle"
                        )
                    entry_st = os.stat(
                        name,
                        dir_fd=cur_fd,
                        follow_symlinks=False,
                    )
                    if stat.S_ISLNK(entry_st.st_mode):
                        raise ValueError(f"symlink refused in {context}: {rel_text}")
                    if not stat.S_ISDIR(entry_st.st_mode):
                        continue
                    next_depth = depth + 1
                    if next_depth > max_depth:
                        raise ValueError(f"{context} exceeds max_depth ({max_depth})")
                    dirs_seen += 1
                    if dirs_seen > max_dirs:
                        raise ValueError(f"{context} exceeds max_dirs ({max_dirs})")
                    child_fd = open_dir_checked(
                        name,
                        label=rel_text,
                        context=context,
                        dir_fd=cur_fd,
                    )
                    subdirs.append((child_fd, rel_path, next_depth))
                stack.extend(reversed(subdirs))
                subdirs.clear()
            finally:
                for sub_fd, _, _ in subdirs:
                    os.close(sub_fd)
                os.close(cur_fd)
    finally:
        for leftover_fd, _, _ in stack:
            os.close(leftover_fd)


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
    allow_hardlinks: bool = False,
) -> int:
    written = 0
    with open_regular_file_checked(
        src,
        max_bytes=remaining_bytes,
        label=label,
        context=context,
        dir_fd=dir_fd,
        allow_hardlinks=allow_hardlinks,
    ) as (reader, st):
        mode = choose_copy_mode(st, preserve_exec=preserve_exec)
        if dst_dir_fd is None:
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            out_fd = os.open(
                dst,
                safe_write_flags,
                mode,
            )
        else:
            out_fd = os.open(
                dst,
                safe_write_flags,
                mode,
                dir_fd=dst_dir_fd,
            )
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


def copy_dir_fd_checked(
    root_fd: int,
    dst: Path,
    *,
    limits: tree_limits,
    context: str,
    rel_root: PurePosixPath | None = None,
    tree_filter: tree_copy_filter | None = None,
    preserve_exec: bool = False,
) -> None:
    if limits.max_depth < 0:
        raise ValueError(f"{context} exceeds max_depth ({limits.max_depth})")
    if limits.max_dirs < 0:
        raise ValueError(f"{context} exceeds max_dirs ({limits.max_dirs})")
    dst_root_fd, _ = open_dir_no_symlinks(
        dst,
        context=context,
        allow_create=True,
        create_mode=exec_mode,
    )
    try:
        copy_dir_fd_to_fd_checked(
            root_fd,
            dst_root_fd,
            limits=limits,
            context=context,
            rel_root=rel_root,
            tree_filter=tree_filter,
            preserve_exec=preserve_exec,
        )
    finally:
        os.close(dst_root_fd)


dotenv_word_stop_chars = frozenset({" ", "\t", "\n", ";", "&", "|", "(", ")", "{", "}"})


def write_executable(
    path: Path,
    text: str,
    *,
    mode: int = exec_mode,
    dir_fd: int | None = None,
    overwrite: bool = False,
) -> None:
    if dir_fd is not None:
        write_regular_text_pinned(
            dir_fd,
            path.name,
            text,
            mode=mode,
            overwrite=overwrite,
            label=str(path),
            context="executable",
        )
        return
    parent_fd, _ = open_dir_no_symlinks(
        path.parent,
        context="executable",
        allow_create=True,
    )
    try:
        write_regular_text_pinned(
            parent_fd,
            path.name,
            text,
            mode=mode,
            overwrite=overwrite,
            label=str(path),
            context="executable",
        )
    finally:
        os.close(parent_fd)


def sanitize_diagnostic_text(text: str) -> str:
    return sanitize_terminal_text(text, max_chars=max_misbehavior_chars)


def parse_dotenv_entries(
    text: str, *, include_shell_splits: bool = False
) -> list[tuple[str, str]]:
    clean = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    n = len(clean)
    idx = 0
    entries: list[tuple[str, str]] = []
    while idx < n:
        while idx < n and clean[idx] in dotenv_word_stop_chars:
            idx += 1
        if idx >= n:
            break
        if is_hash_at(clean, idx):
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
            if is_dotenv_stmt_end(
                clean,
                idx,
                n,
            ):
                break
            if is_hash_at(clean, idx):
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
                _, next_idx = read_dotenv_shell_word(clean, idx)
                idx = next_idx if next_idx > idx else idx + 1
                break
            key = head_match.group(1)
            idx = head_match.end()
            if is_dotenv_line_end(
                clean,
                idx,
                n,
            ):
                entries.append((key, ""))
                break
            if has_trailing_space_split(
                head_match,
                include_shell_splits=include_shell_splits,
            ):
                if matches_pattern_at(
                    dotenv_assign_head_re,
                    clean,
                    idx,
                ):
                    entries.append((key, ""))
                    continue
                if matches_pattern_at(
                    dotenv_decl_prefix_re,
                    clean,
                    idx,
                ):
                    entries.append((key, ""))
                    break
            if needs_dotenv_shell_word(
                clean,
                idx,
                has_decl_prefix=has_decl_prefix,
            ):
                value, idx = read_dotenv_shell_word(clean, idx)
                entries.append((key, value))
                continue
            nl = clean.find("\n", idx)
            line_end = n if nl == -1 else nl
            value = strip_unquoted_dotenv_comment(clean[idx:line_end])
            entries.append((key, value))
            if include_shell_splits:
                shell_val, next_idx = read_dotenv_shell_word(clean, idx)
                if shell_val != value:
                    entries.append((key, shell_val))
                idx = next_idx
                continue
            idx = line_end
            break
    return entries


def parse_dotenv(text: str) -> dict[str, str]:
    return dict(parse_dotenv_entries(text))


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
    return open_dir_checked(
        name,
        label=label,
        context=context,
        dir_fd=dir_fd,
    )


def load_json_object(
    path: str | Path,
    *,
    max_bytes: int = max_metadata_file_bytes,
    label: str | None = None,
    context: str = "json file",
    dir_fd: int | None = None,
) -> dict[str, object]:
    text = read_regular_text(
        path,
        max_bytes=max_bytes,
        label=label,
        context=context,
        dir_fd=dir_fd,
    )
    check_json_nesting_depth(text, label=str(label or path))
    try:
        parsed = cast(object, json.loads(text))
    except RecursionError as err:
        raise ValueError(f"JSON nesting too deep in {label or path}") from err
    match parsed:
        case dict():
            return cast(dict[str, object], parsed)
        case _:
            raise ValueError(f"expected JSON object in {label or path}")


def is_trusted_ancestor_stat(
    st: os.stat_result,
    *,
    expected_uid: int | None = None,
    fd: int | None = None,
) -> bool:
    uid = os.geteuid() if expected_uid is None else expected_uid
    if not stat.S_ISDIR(st.st_mode):
        return False
    if is_root_owned_sticky_dir(st):
        return True
    return st.st_uid in {0, uid} and not has_unsafe_write_mode(st, fd=fd)


def is_root_owned_sticky_dir(st: os.stat_result) -> bool:
    return (
        stat.S_ISDIR(st.st_mode) and st.st_uid == 0 and bool(st.st_mode & stat.S_ISVTX)
    )


def has_unsafe_write_mode(st: os.stat_result, *, fd: int | None = None) -> bool:
    if has_mode_bits(st.st_mode, stat.S_IWOTH):
        return True
    if has_mode_bits(st.st_mode, stat.S_IWGRP):
        if has_posix_access_acl(fd):
            return True
        return not is_user_private_group(st)
    return False


def has_unsafe_terminal_chars(text: str) -> bool:
    return any(unicodedata.category(ch) in unsafe_diagnostic_categories for ch in text)


def copy_tree_checked(
    src: Path,
    dst: Path,
    *,
    limits: tree_limits,
    context: str,
    label_root: Path | None = None,
    tree_filter: tree_copy_filter | None = None,
    preserve_exec: bool = False,
) -> None:
    rel_root = (
        PurePosixPath(src.relative_to(label_root).as_posix())
        if label_root is not None
        else PurePosixPath()
    )
    root_fd = open_dir_checked(
        src,
        label=str(src),
        context=context,
    )
    try:
        copy_dir_fd_checked(
            root_fd,
            dst,
            limits=limits,
            context=context,
            rel_root=rel_root,
            tree_filter=tree_filter,
            preserve_exec=preserve_exec,
        )
    finally:
        os.close(root_fd)


def copy_dir_fd_to_fd_checked(
    root_fd: int,
    dst_root_fd: int,
    *,
    limits: tree_limits,
    context: str,
    rel_root: PurePosixPath | None = None,
    tree_filter: tree_copy_filter | None = None,
    preserve_exec: bool = False,
) -> None:
    if limits.max_depth < 0:
        raise ValueError(f"{context} exceeds max_depth ({limits.max_depth})")
    if limits.max_dirs < 0:
        raise ValueError(f"{context} exceeds max_dirs ({limits.max_dirs})")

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
            safe_rel = sanitize_terminal_text(rel)
            entry_st = os.stat(
                name,
                dir_fd=frame.fd,
                follow_symlinks=False,
            )

            match stat.S_IFMT(entry_st.st_mode):
                case stat.S_IFLNK:
                    raise ValueError(f"symlink refused in {context}: {safe_rel}")
                case stat.S_IFDIR:
                    if is_skipped_tree_dir(tree_filter, entry_rel):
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
                        name,
                        label=safe_rel,
                        context=context,
                        dir_fd=frame.fd,
                    )
                    child_dst_fd = -1
                    try:
                        child_dst_fd = open_or_create_dir_checked(
                            name,
                            label=safe_rel,
                            context=context,
                            dir_fd=frame.dst_fd,
                        )
                        child_frame = open_walk_frame(
                            child_fd,
                            child_dst_fd,
                            entry_rel,
                            next_depth,
                        )
                    except BaseException:
                        if child_dst_fd >= 0:
                            os.close(child_dst_fd)
                        os.close(child_fd)
                        raise
                    stack.append(child_frame)
                case stat.S_IFREG:
                    if is_skipped_tree_file(
                        tree_filter,
                        name,
                        entry_rel,
                    ):
                        continue
                    files_seen += 1
                    if files_seen > limits.max_files:
                        raise ValueError(
                            f"{context} exceeds max_files ({limits.max_files})"
                        )
                    src_dir_fd = frame.fd
                    dst_dir_fd = frame.dst_fd
                    copied = copy_regular_file(
                        name,
                        name,
                        remaining_bytes=limits.max_bytes - bytes_seen,
                        label=safe_rel,
                        context=context,
                        preserve_exec=preserve_exec,
                        dir_fd=src_dir_fd,
                        dst_dir_fd=dst_dir_fd,
                    )
                    bytes_seen += copied
                case _:
                    raise ValueError(f"special file refused in {context}: {safe_rel}")
    finally:
        for leftover in stack:
            leftover.scanner.close()
            if leftover.fd != root_fd:
                os.close(leftover.fd)
            if leftover.dst_fd != dst_root_fd:
                os.close(leftover.dst_fd)


def check_json_nesting_depth(
    text: str,
    *,
    max_depth: int = max_json_nesting_depth,
    label: str = "json",
) -> None:
    depth = 0
    idx = 0
    in_string = False
    while True:
        if in_string:
            matched = json_string_escape_re.search(text, idx)
            if matched is None:
                return
            tok = matched.group(0)
            if tok == "\\":
                idx = matched.end() + 1
            else:
                in_string = False
                idx = matched.end()
            continue
        matched = json_struct_token_re.search(text, idx)
        if matched is None:
            return
        tok = matched.group(0)
        idx = matched.end()
        if tok == '"':
            in_string = True
        elif tok in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting too deep (>{max_depth}) in {label}")
        else:
            depth = max(0, depth - 1)
