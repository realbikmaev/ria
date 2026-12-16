import base64
import json
import os
import re
import stat
import urllib.parse
from collections import deque
from collections.abc import Sequence
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import (
    cast,
    final,
)

from ria.core.dotenv import (
    is_env_secret_filename,
    parse_dotenv_entries,
)
from ria.core.file_io import (
    open_regular_file_checked,
    read_regular_text,
)
from ria.core.trust import (
    copy_chunk_bytes,
    max_metadata_file_bytes,
    open_dir_checked,
)
from ria.qa.tree_copy import (
    max_task_tree_bytes,
    qa_mirror_rel_dir,
)

max_total_dotenv_bytes = 1024 * 1024

max_total_config_json_bytes = 4 * 1024 * 1024

max_config_json_depth = 32

max_secret_automaton_nodes = 200_000

max_secret_needle_bytes = max_secret_automaton_nodes * 4

min_secret_scan_len = 4

min_b64_shifted_len = 5

compound_secret_len_threshold = 512

placeholder_env_re = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")

shell_fallback_prefix_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*:?[-=]")

quoted_secret_substr_re = re.compile(r'"([^"\n\r]{4,})"|\'([^\'\n\r]{4,})\'')

bearer_secret_re = re.compile(r"(?i)\b(bearer\s+)(\S+)")

percent_hex_re = re.compile(r"%[0-9A-F]{2}")

redacted_placeholder = "<redacted>"

b64_block_chars = 4

min_quoted_scalar_len = 2

quote_chars = frozenset({'"', "'"})


@final
class ac_node:
    __slots__ = ("edges", "fail", "hit_key")

    def __init__(
        self,
        *,
        edges: dict[int, int],
        fail: int,
        hit_key: str | None,
    ) -> None:
        self.edges: dict[int, int] = edges
        self.fail: int = fail
        self.hit_key: str | None = hit_key


def starts_with_double_quote(text: str) -> bool:
    return text[0] == '"'


def is_quoted_scalar(cleaned: str) -> bool:
    return (
        len(cleaned) >= min_quoted_scalar_len
        and cleaned[0] == cleaned[-1]
        and cleaned[0] in quote_chars
    )


def scan_file_fd_for_secrets(
    parent_fd: int,
    name: str,
    *,
    label: str,
    automaton: list[ac_node],
) -> str | None:
    state = 0
    with open_regular_file_checked(
        name,
        max_bytes=max_task_tree_bytes,
        label=label,
        context="QA secret scan",
        dir_fd=parent_fd,
    ) as (handle, _):
        while chunk := handle.read(copy_chunk_bytes):
            for byte in chunk:
                while state and byte not in automaton[state].edges:
                    state = automaton[state].fail
                state = automaton[state].edges.get(byte, 0)
                hit = automaton[state].hit_key
                if hit is not None:
                    return hit
    return None


def scan_dir_fd_for_secrets(
    dir_fd: int,
    *,
    rel_prefix: PurePosixPath,
    automaton: list[ac_node],
) -> tuple[str, str] | None:
    with os.scandir(dir_fd) as scanner:
        names = sorted(entry.name for entry in scanner)
    for name in names:
        rel = rel_prefix / name
        rel_str = rel.as_posix()
        st = os.stat(
            name,
            dir_fd=dir_fd,
            follow_symlinks=False,
        )
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"symlink refused in QA snapshot: {rel_str}")
        if stat.S_ISDIR(st.st_mode):
            child_fd = open_dir_checked(
                name,
                label=rel_str,
                context="QA secret scan",
                dir_fd=dir_fd,
            )
            try:
                hit = scan_dir_fd_for_secrets(
                    child_fd,
                    rel_prefix=rel,
                    automaton=automaton,
                )
            finally:
                os.close(child_fd)
            if hit is not None:
                return hit
            continue
        if stat.S_ISREG(st.st_mode):
            leaked_key = scan_file_fd_for_secrets(
                dir_fd,
                name,
                label=rel_str,
                automaton=automaton,
            )
            if leaked_key is not None:
                return leaked_key, rel_str
            continue
        raise ValueError(f"special file refused in QA snapshot: {rel_str}")
    return None


def has_no_node_hit(nodes: list[ac_node], idx: int) -> bool:
    return nodes[idx].hit_key is None


def reached_automaton_node_cap(nodes: list[ac_node]) -> bool:
    return len(nodes) >= max_secret_automaton_nodes


def build_secret_automaton(needles: Sequence[tuple[str, bytes]]) -> list[ac_node]:
    nodes = [
        ac_node(
            edges={},
            fail=0,
            hit_key=None,
        )
    ]
    for key, pattern in needles:
        state = 0
        for byte in pattern:
            nxt = nodes[state].edges.get(byte)
            if nxt is None:
                if reached_automaton_node_cap(nodes):
                    raise ValueError(
                        f"QA secret scanner exceeds automaton node cap ({max_secret_automaton_nodes})"
                    )
                nxt = len(nodes)
                nodes[state].edges[byte] = nxt
                nodes.append(
                    ac_node(
                        edges={},
                        fail=0,
                        hit_key=None,
                    )
                )
            state = nxt
        if has_no_node_hit(nodes, state):
            nodes[state].hit_key = key

    queue: deque[int] = deque()
    for target in nodes[0].edges.values():
        queue.append(target)
    while queue:
        curr = queue.popleft()
        for byte, nxt in nodes[curr].edges.items():
            queue.append(nxt)
            fallback = nodes[curr].fail
            while fallback and byte not in nodes[fallback].edges:
                fallback = nodes[fallback].fail
            nodes[nxt].fail = nodes[fallback].edges.get(byte, 0)
            if has_no_node_hit(nodes, nxt):
                nodes[nxt].hit_key = nodes[nodes[nxt].fail].hit_key
    return nodes


def exceeds_needle_budget(
    needles: list[tuple[str, bytes]],
    total_needle_bytes: int,
) -> bool:
    return (
        len(needles) >= max_secret_automaton_nodes
        or total_needle_bytes > max_secret_needle_bytes
    )


def is_new_encoded_needle(encoded: bytes, seen_values: set[bytes]) -> bool:
    return meets_secret_scan_len(encoded) and encoded not in seen_values


def has_shifted_b64_length(raw_bytes: bytes) -> bool:
    return len(raw_bytes) >= min_b64_shifted_len


def encode_secret_candidate(candidate: str) -> list[bytes]:
    raw_bytes = candidate.encode("utf-8")
    b64_std = base64.b64encode(raw_bytes)
    b64_url = base64.urlsafe_b64encode(raw_bytes)
    hex_low = raw_bytes.hex().encode("ascii")
    url_enc = urllib.parse.quote(candidate, safe="")
    variants = [
        raw_bytes,
        json.dumps(candidate, ensure_ascii=True)[1:-1].encode("utf-8"),
        json.dumps(candidate, ensure_ascii=False)[1:-1].encode("utf-8"),
        b64_std,
        b64_std.rstrip(b"="),
        b64_url,
        b64_url.rstrip(b"="),
        candidate.encode("utf-16-le"),
        candidate.encode("utf-16-be"),
        hex_low,
        hex_low.upper(),
        url_enc.encode("ascii"),
    ]
    if has_shifted_b64_length(raw_bytes):
        for shift in (1, 2):
            end = ((shift + len(raw_bytes)) // 3) * b64_block_chars
            if end > b64_block_chars:
                padded = (b"\x00" * shift) + raw_bytes
                variants.append(base64.b64encode(padded)[b64_block_chars:end])
                variants.append(base64.urlsafe_b64encode(padded)[b64_block_chars:end])
    if "%" in url_enc:
        lowered_url = percent_hex_re.sub(lambda m: m.group(0).lower(), url_enc).encode(
            "ascii"
        )
        variants.append(lowered_url)
    return variants


def exceeds_compound_secret_len(val: str) -> bool:
    return len(val) > compound_secret_len_threshold


def has_fallback_body(prefix_match: re.Match[str] | None, close: int) -> bool:
    return prefix_match is not None and prefix_match.end() < close


def has_shell_expansion_delims(text: str) -> bool:
    return "${" in text and "}" in text


def extract_shell_fallback_values(val: str) -> list[str]:
    found: list[str] = []
    if not has_shell_expansion_delims(val):
        return found
    for line in val.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not has_shell_expansion_delims(line):
            continue
        pos = 0
        close = -1
        while True:
            start = line.find("${", pos)
            if start == -1:
                break
            if close < start + 2:
                close = line.find("}", start + 2)
                if close == -1:
                    break
            prefix_match = shell_fallback_prefix_re.match(
                line,
                start + 2,
                close,
            )
            if has_fallback_body(prefix_match, close):
                assert prefix_match is not None
                found.append(line[prefix_match.end() : close].strip())
                pos = close + 1
            else:
                pos = start + 2
    return found


def collect_json_secret_leaves(node: object) -> list[str]:
    leaves: list[str] = []
    stack: list[tuple[object, int]] = [(node, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_config_json_depth:
            continue
        match cur:
            case dict():
                for val in cast(dict[object, object], cur).values():
                    stack.append((val, depth + 1))
            case list():
                for elem in cast(list[object], cur):
                    stack.append((elem, depth + 1))
            case str():
                leaves.append(cur)
            case _:
                pass
    return leaves


def has_line_break(val: str) -> bool:
    return "\n" in val or "\r" in val


def is_new_sub_candidate(
    item: str,
    val: str,
    seen_str: set[str],
) -> bool:
    return item != val and meets_secret_scan_len(item) and item not in seen_str


def expand_secret_needles(val: str) -> list[bytes]:
    sub_candidates: list[str] = []
    seen_str: set[str] = set()

    def add_sub(item: str) -> None:
        if is_new_sub_candidate(
            item,
            val,
            seen_str,
        ):
            seen_str.add(item)
            sub_candidates.append(item)

    if has_line_break(val):
        for line in val.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            add_sub(line)
            add_sub(line.strip())
    stripped_val = val.strip()
    if stripped_val.startswith(("{", "[")):
        try:
            parsed_json = cast(object, json.loads(stripped_val))
        except json.JSONDecodeError, RecursionError:
            parsed_json = None
        if parsed_json is not None:
            for leaf in collect_json_secret_leaves(parsed_json):
                add_sub(leaf)
    for quoted_match in quoted_secret_substr_re.finditer(val):
        inner = quoted_match.group(1) or quoted_match.group(2)
        if inner:
            add_sub(inner)
    for fallback_val in extract_shell_fallback_values(val):
        add_sub(fallback_val)
        add_sub(unquote_scalar_literal(fallback_val))

    patterns: list[bytes] = []
    if exceeds_compound_secret_len(val):
        patterns.append(val.encode("utf-8"))
    elif meets_secret_scan_len(val):
        patterns.extend(encode_secret_candidate(val))
    for candidate in sub_candidates:
        if exceeds_compound_secret_len(candidate):
            patterns.append(candidate.encode("utf-8"))
        else:
            patterns.extend(encode_secret_candidate(candidate))
    return patterns


def is_skipped_raw_secret(val: str, seen_raw: set[str]) -> bool:
    return len(val) < min_secret_scan_len or val in seen_raw


def is_skipped_dotenv_entry(name: str, *, in_secret_dir: bool) -> bool:
    return not in_secret_dir and not is_env_secret_filename(name)


def collect_non_qa_mirror_dirs(
    dirnames: list[str],
    rel_base: Path,
) -> list[str]:
    return [
        name
        for name in sorted(dirnames)
        if PurePosixPath(*(rel_base / name).parts) != qa_mirror_rel_dir
    ]


def collect_dotenv_secret_entries(src: Path) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    total_bytes = 0
    for root, dirnames, filenames in os.walk(src, followlinks=False):
        base = Path(root)
        rel_base = base.relative_to(src)
        in_secret_dir = any(is_env_secret_filename(part) for part in rel_base.parts)
        dirnames[:] = collect_non_qa_mirror_dirs(dirnames, rel_base)
        for name in sorted(filenames):
            if is_skipped_dotenv_entry(name, in_secret_dir=in_secret_dir):
                continue
            env_path = base / name
            remaining = max_total_dotenv_bytes - total_bytes
            if remaining <= 0:
                raise ValueError(
                    f"QA dotenv secret scan exceeds total byte cap ({max_total_dotenv_bytes})"
                )
            file_limit = min(max_metadata_file_bytes, remaining)
            text = read_regular_text(
                env_path,
                max_bytes=file_limit,
                context="dotenv",
            )
            total_bytes += len(text.encode("utf-8"))
            if total_bytes > max_total_dotenv_bytes:
                raise ValueError(
                    f"QA dotenv secret scan exceeds total byte cap ({max_total_dotenv_bytes})"
                )
            parsed_entries = parse_dotenv_entries(text, include_shell_splits=True)
            for key, value in parsed_entries:
                if meets_secret_scan_len(value):
                    found.append((key, value))
            if in_secret_dir:
                rel_label = (rel_base / name).as_posix()
                for raw_line in (
                    text.removeprefix("\ufeff")
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                    .split("\n")
                ):
                    cleaned = raw_line.strip()
                    if is_scannable_secret_line(cleaned):
                        found.append((rel_label, cleaned))
    return found


def meets_secret_scan_len(text: str | bytes) -> bool:
    return len(text) >= min_secret_scan_len


def unquote_scalar_literal(raw: str) -> str:
    cleaned = raw.strip()
    if is_quoted_scalar(cleaned):
        if starts_with_double_quote(cleaned):
            try:
                decoded = cast(object, json.loads(cleaned))
                if isinstance(decoded, str):
                    return decoded
            except json.JSONDecodeError:
                pass
        return cleaned[1:-1]
    return cleaned


def verify_no_setup_secrets_leaked(
    src: Path,
    snapshot_dir: Path,
    *,
    extra_secrets: Sequence[tuple[str, str]] = (),
) -> None:
    """Fail closed if any setup `.env` or redacted literal secret appears anywhere in the QA snapshot."""
    raw_entries = [*collect_dotenv_secret_entries(src), *extra_secrets]
    seen_raw: set[str] = set()
    seen_values: set[bytes] = set()
    needles: list[tuple[str, bytes]] = []
    total_needle_bytes = 0
    for key, val in raw_entries:
        if is_skipped_raw_secret(val, seen_raw):
            continue
        seen_raw.add(val)
        for encoded in expand_secret_needles(val):
            if is_new_encoded_needle(encoded, seen_values):
                seen_values.add(encoded)
                total_needle_bytes += len(encoded)
                if exceeds_needle_budget(needles, total_needle_bytes):
                    raise ValueError(
                        f"QA secret scan exceeds cap ({max_secret_automaton_nodes} needles / {max_secret_needle_bytes} bytes)"
                    )
                needles.append((key, encoded))
    if not needles:
        return

    automaton = build_secret_automaton(needles)
    snap_fd = open_dir_checked(
        snapshot_dir,
        label=str(snapshot_dir),
        context="QA secret scan",
    )
    try:
        hit = scan_dir_fd_for_secrets(
            snap_fd,
            rel_prefix=PurePosixPath(),
            automaton=automaton,
        )
    finally:
        os.close(snap_fd)
    if hit is not None:
        leaked_key, rel = hit
        raise ValueError(
            f"QA snapshot leaks setup secret {leaked_key!r} in {rel}; load setup secrets from os.environ instead of hardcoding literals in task files"
        )


def is_scannable_secret_line(cleaned: str) -> bool:
    return (
        bool(cleaned) and not cleaned.startswith("#") and meets_secret_scan_len(cleaned)
    )
