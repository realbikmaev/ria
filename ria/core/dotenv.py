import os
import re
import stat
from pathlib import (
    Path,
    PurePosixPath,
)

from ria.core.terminal import sanitize_terminal_text
from ria.core.trust import open_dir_checked

max_dotenv_scan_depth = 32

max_dotenv_scan_entries = 65_536

max_dotenv_scan_dirs = 4096

dotenv_assign_head_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*")

dotenv_flag_re = re.compile(r"-[A-Za-z0-9_-]+(?=[ \t]|$)")

dotenv_decl_prefix_re = re.compile(r"(?:export|readonly|declare|typeset)(?=[ \t])")

dotenv_word_stop_chars = frozenset({" ", "\t", "\n", ";", "&", "|", "(", ")", "{", "}"})

dotenv_ident_word_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?=[ \t;\n#]|$)")

dotenv_space_chars = frozenset({" ", "\t"})

dotenv_stmt_stop_chars = frozenset({"\n", ";", "&", "|", "(", ")", "{", "}"})

ansi_hex_byte_digits = 2

max_unicode_codepoint = 0x10FFFF

ansi_octal_max_digits = 3

dotenv_dollar_quote_chars = frozenset({"'", '"'})

dotenv_quote_or_escape_chars = frozenset({'"', "'", "\\"})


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

        recorded_full_line = False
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
            if include_shell_splits:
                shell_val, next_idx = read_dotenv_shell_word(clean, idx)
                if not recorded_full_line:
                    nl = clean.find("\n", idx)
                    line_end = n if nl == -1 else nl
                    full_val = strip_unquoted_dotenv_comment(clean[idx:line_end])
                    entries.append((key, full_val))
                    recorded_full_line = True
                    if shell_val != full_val:
                        entries.append((key, shell_val))
                else:
                    entries.append((key, shell_val))
                idx = next_idx
                continue
            nl = clean.find("\n", idx)
            line_end = n if nl == -1 else nl
            value = strip_unquoted_dotenv_comment(clean[idx:line_end])
            entries.append((key, value))
            idx = line_end
            break
    return entries


def is_env_secret_filename(name: str) -> bool:
    lower = name.lower()
    return lower.startswith(".env") or lower.endswith(".env")


def parse_dotenv(text: str) -> dict[str, str]:
    return dict(parse_dotenv_entries(text))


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
