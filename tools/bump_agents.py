import argparse
import ast
import errno
import gzip
import hashlib
import http.client
import io
import json
import os
import re
import stat
import sys
import tarfile
import tempfile
import time
import tokenize
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, ClassVar, cast, final, override
from uuid import uuid4

from ria.fs import is_trusted_file_stat, open_dir_no_symlinks, safe_write_flags

version_re = re.compile(r"([0-9]+(?:\.[0-9]+){2})(?:-([A-Za-z0-9.]+))?")
sha256_re = re.compile(r"[0-9a-f]{64}")
checksum_line_re = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(\S+)\s*$")
request_timeout_sec = 30.0
max_text_total_sec = 60.0
max_binary_total_sec = 300.0
stream_chunk_bytes = 65_536
max_json_bytes = 2 * 1024 * 1024
max_binary_bytes = 512 * 1024 * 1024
max_tar_metadata_bytes = 1024 * 1024
user_agent = "ria-bump-agents"
ascii_space = 32
ascii_del = 127

claude_url_prefixes: tuple[str, ...] = (
    "https://downloads.claude.ai/claude-code-releases/",
)
codex_api_prefixes: tuple[str, ...] = (
    "https://api.github.com/repos/openai/codex/releases/",
)
codex_download_prefixes: tuple[str, ...] = (
    "https://github.com/openai/codex/releases/download/",
)
agy_api_prefixes: tuple[str, ...] = (
    "https://api.github.com/repos/google-antigravity/antigravity-cli/releases/",
)
agy_download_prefixes: tuple[str, ...] = (
    "https://github.com/google-antigravity/antigravity-cli/releases/download/",
)
allowed_initial_url_prefixes: tuple[str, ...] = (
    *claude_url_prefixes,
    *codex_api_prefixes,
    *agy_api_prefixes,
    *codex_download_prefixes,
    *agy_download_prefixes,
)
github_repo_slugs: dict[str, str] = {
    "codex": "openai/codex",
    "antigravity-cli": "google-antigravity/antigravity-cli",
}
allowed_redirect_hosts = frozenset(
    {
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
github_api_host = "api.github.com"
max_redirect_hops = 3
max_agent_file_bytes = 2 * 1024 * 1024

claude_latest_url = "https://downloads.claude.ai/claude-code-releases/latest"
claude_manifest_template = (
    "https://downloads.claude.ai/claude-code-releases/{version}/manifest.json"
)
claude_binary_template = (
    "https://downloads.claude.ai/claude-code-releases/{version}/{plat}/claude"
)
codex_release_url = "https://api.github.com/repos/openai/codex/releases/latest"
agy_release_url = (
    "https://api.github.com/repos/google-antigravity/antigravity-cli/releases/latest"
)

claude_targets: tuple[tuple[str, str, str], ...] = (
    ("x86_64", "glibc", "linux-x64"),
    ("aarch64", "glibc", "linux-arm64"),
    ("x86_64", "musl", "linux-x64-musl"),
    ("aarch64", "musl", "linux-arm64-musl"),
)
codex_targets: tuple[tuple[str, str], ...] = (
    ("x86_64", "codex-x86_64-unknown-linux-musl.tar.gz"),
    ("aarch64", "codex-aarch64-unknown-linux-musl.tar.gz"),
)
agy_targets: tuple[tuple[str, str, str, str], ...] = (
    ("x86_64", "glibc", "x64", "agy_cli_linux_x64.tar.gz"),
    ("aarch64", "glibc", "arm64", "agy_cli_linux_arm64.tar.gz"),
    ("x86_64", "musl", "x64_musl", "agy_cli_linux_x64_musl.tar.gz"),
    ("aarch64", "musl", "arm64_musl", "agy_cli_linux_arm64_musl.tar.gz"),
)
lock_assignment_names: tuple[str, ...] = (
    "claude_code_version",
    "claude_code_sha256",
    "codex_version",
    "codex_sha256",
    "codex_binary_sha256",
    "antigravity_version",
    "antigravity_sha256",
    "antigravity_binary_sha256",
)


@dataclass(frozen=True, slots=True)
class agent_release:
    version: str
    digests: dict[str, str]
    binary_digests: dict[str, str] = field(default_factory=dict)
    download_urls: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class pinned_agent_file:
    parent_fd: int
    file_fd: int
    leaf: str
    st_dev: int
    st_ino: int
    st_size: int
    st_mtime_ns: int
    st_ctime_ns: int
    mode: int
    text: str


def close_pinned_agent_file(pinned: pinned_agent_file) -> None:
    try:
        os.close(pinned.file_fd)
    finally:
        os.close(pinned.parent_fd)


@dataclass(frozen=True, slots=True)
class bump_options:
    agent_file: Path
    check_only: bool
    allow_tofu: bool
    allow_downgrade: bool
    allow_repin: bool


def matches_pinned_stat(
    cur_st: os.stat_result,
    fd_st: os.stat_result,
    active: pinned_agent_file,
) -> bool:
    return (
        stat.S_ISREG(cur_st.st_mode)
        and cur_st.st_dev == active.st_dev
        and cur_st.st_ino == active.st_ino
        and cur_st.st_nlink == 1
        and cur_st.st_uid == os.geteuid()
        and cur_st.st_size == active.st_size
        and cur_st.st_mtime_ns == active.st_mtime_ns
        and cur_st.st_ctime_ns == active.st_ctime_ns
        and fd_st.st_dev == active.st_dev
        and fd_st.st_ino == active.st_ino
        and fd_st.st_nlink == 1
        and fd_st.st_size == active.st_size
        and fd_st.st_mtime_ns == active.st_mtime_ns
        and fd_st.st_ctime_ns == active.st_ctime_ns
    )


def is_eloop_error(err: OSError) -> bool:
    return err.errno == errno.ELOOP


def is_invalid_leaf_name(leaf: str) -> bool:
    return not leaf or leaf in {".", ".."} or "/" in leaf


def open_pinned_agent_file(
    path: Path, *, max_bytes: int = max_agent_file_bytes
) -> pinned_agent_file:
    if ".." in path.parts:
        raise ValueError(f"agent lockfile path cannot contain '..': {path}")
    leaf = path.name
    if is_invalid_leaf_name(leaf):
        raise ValueError(f"invalid agent lockfile filename: {path}")
    candidate = path if path.is_absolute() else Path.cwd() / path
    parent_fd, _ = open_dir_no_symlinks(
        candidate.parent,
        context="agent lockfile directory",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    file_fd = -1
    try:
        flags = (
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
        try:
            file_fd = os.open(
                leaf,
                flags,
                dir_fd=parent_fd,
            )
        except OSError as err:
            if is_eloop_error(err):
                raise ValueError(f"symlink refused for agent lockfile: {path}") from err
            raise
        st = os.fstat(file_fd)
        if not is_trusted_file_stat(st, fd=file_fd):
            raise ValueError(
                f"agent lockfile must be a trusted regular non-hardlinked file owned by current user: {path}"
            )
        if st.st_size > max_bytes:
            raise ValueError(
                f"agent lockfile exceeds byte cap ({st.st_size} > {max_bytes}): {path}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(file_fd, stream_chunk_bytes)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"agent lockfile exceeded byte cap ({max_bytes}): {path}"
                )
            chunks.append(chunk)
        return pinned_agent_file(
            parent_fd=parent_fd,
            file_fd=file_fd,
            leaf=leaf,
            st_dev=st.st_dev,
            st_ino=st.st_ino,
            st_size=st.st_size,
            st_mtime_ns=st.st_mtime_ns,
            st_ctime_ns=st.st_ctime_ns,
            mode=stat.S_IMODE(st.st_mode),
            text=b"".join(chunks).decode("utf-8"),
        )
    except BaseException:
        if file_fd >= 0:
            os.close(file_fd)
        os.close(parent_fd)
        raise


def atomic_write_text(
    path: Path,
    text: str,
    *,
    pinned: pinned_agent_file | None = None,
) -> None:
    owned_pinned = pinned is None
    active = open_pinned_agent_file(path) if pinned is None else pinned
    tmp_name = f".bump-agents-{uuid4().hex}"
    tmp_fd = -1
    tmp_created = False
    try:
        safe_mode = active.mode & 0o666
        tmp_fd = os.open(
            tmp_name,
            safe_write_flags,
            0o600,
            dir_fd=active.parent_fd,
        )
        tmp_created = True
        with os.fdopen(
            tmp_fd,
            "w",
            encoding="utf-8",
        ) as handle:
            tmp_fd = -1
            _ = handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), safe_mode)
        cur_st = os.stat(
            active.leaf,
            dir_fd=active.parent_fd,
            follow_symlinks=False,
        )
        fd_st = os.fstat(active.file_fd)
        if not matches_pinned_stat(
            cur_st,
            fd_st,
            active,
        ):
            raise ValueError(
                f"agent lockfile changed concurrently before atomic replace: {path}"
            )
        os.replace(
            tmp_name,
            active.leaf,
            src_dir_fd=active.parent_fd,
            dst_dir_fd=active.parent_fd,
        )
        tmp_created = False
        os.fsync(active.parent_fd)
    finally:
        if tmp_fd >= 0:
            os.close(tmp_fd)
        if tmp_created:
            try:
                os.unlink(tmp_name, dir_fd=active.parent_fd)
            except FileNotFoundError:
                pass
        if owned_pinned:
            close_pinned_agent_file(active)


def matches_expected_versions(
    reparsed: Mapping[str, str],
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> bool:
    return (
        reparsed["claude_code_version"] == claude.version
        and reparsed["codex_version"] == codex.version
        and reparsed["antigravity_version"] == agy.version
    )


def validate_sha256(raw: str, *, label: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned.startswith("sha256:"):
        cleaned = cleaned.removeprefix("sha256:")
    if not sha256_re.fullmatch(cleaned):
        raise ValueError(f"invalid {label} sha256 digest: {raw!r}")
    return cleaned


def validate_version(raw: str, *, label: str) -> str:
    cleaned = raw.strip()
    if not version_re.fullmatch(cleaned):
        raise ValueError(f"invalid {label} version: {raw!r}")
    return cleaned


def has_all_lock_names(keys: Iterable[str]) -> bool:
    return set(keys) == set(lock_assignment_names)


def assignment_target_name(stmt: ast.stmt) -> str | None:
    match stmt:
        case ast.Assign(targets=[ast.Name(id=name)]):
            return name
        case ast.AnnAssign(target=ast.Name(id=name)):
            return name
        case _:
            return None


def extract_current_lock(source: str) -> dict[str, agent_release]:
    tree = ast.parse(source)
    values: dict[str, object] = {}
    for stmt in tree.body:
        name = assignment_target_name(stmt)
        if name not in lock_assignment_names:
            continue
        value_node = (
            stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
        )
        if value_node is None:
            continue
        values[name] = cast(object, ast.literal_eval(value_node))
    if not has_all_lock_names(values):
        raise ValueError("ria/agent.py missing pinned lock constants")

    claude_ver = validate_version(
        cast(str, values["claude_code_version"]), label="claude-code"
    )
    codex_ver = validate_version(cast(str, values["codex_version"]), label="codex")
    agy_ver = validate_version(
        cast(str, values["antigravity_version"]), label="antigravity-cli"
    )

    raw_claude_map = cast(Mapping[object, object], values["claude_code_sha256"])
    claude_digests: dict[str, str] = {}
    for pair in raw_claude_map.values():
        plat, sha = cast(tuple[str, str], pair)
        claude_digests[plat] = validate_sha256(sha, label=f"claude-code {plat}")

    raw_codex_map = cast(Mapping[str, str], values["codex_sha256"])
    codex_digests = {
        arch: validate_sha256(sha, label=f"codex {arch}")
        for arch, sha in raw_codex_map.items()
    }
    raw_codex_bin_map = cast(Mapping[str, str], values["codex_binary_sha256"])
    codex_bin_digests = {
        arch: validate_sha256(sha, label=f"codex binary {arch}")
        for arch, sha in raw_codex_bin_map.items()
    }

    raw_agy_map = cast(Mapping[object, object], values["antigravity_sha256"])
    agy_digests: dict[str, str] = {}
    for pair in raw_agy_map.values():
        target, sha = cast(tuple[str, str], pair)
        agy_digests[target] = validate_sha256(sha, label=f"antigravity-cli {target}")
    raw_agy_bin_map = cast(Mapping[object, object], values["antigravity_binary_sha256"])
    agy_bin_digests: dict[str, str] = {}
    for arch, libc, target, _ in agy_targets:
        match raw_agy_bin_map.get((arch, libc)):
            case str() as raw_bin:
                agy_bin_digests[target] = validate_sha256(
                    raw_bin, label=f"antigravity-cli binary {target}"
                )
            case _:
                raise ValueError(
                    f"ria/agent.py missing antigravity_binary_sha256 for {(arch, libc)!r}"
                )

    return {
        "claude-code": agent_release(version=claude_ver, digests=claude_digests),
        "codex": agent_release(
            version=codex_ver,
            digests=codex_digests,
            binary_digests=codex_bin_digests,
        ),
        "antigravity-cli": agent_release(
            version=agy_ver,
            digests=agy_digests,
            binary_digests=agy_bin_digests,
        ),
    }


def extract_current_versions(source: str) -> dict[str, str]:
    lock = extract_current_lock(source)
    return {
        "claude_code_version": lock["claude-code"].version,
        "codex_version": lock["codex"].version,
        "antigravity_version": lock["antigravity-cli"].version,
    }


def render_lock_section(
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> str:
    claude_ver = validate_version(claude.version, label="claude-code")
    codex_ver = validate_version(codex.version, label="codex")
    agy_ver = validate_version(agy.version, label="antigravity-cli")

    claude_entries = "\n".join(
        f'''    ("{arch}", "{libc}"): (
        "{plat}",
        "{validate_sha256(claude.digests[plat], label=f"claude-code {plat}")}",
    ),'''
        for arch, libc, plat in claude_targets
    )
    codex_entries = "\n".join(
        f'    "{arch}": "{validate_sha256(codex.digests[arch], label=f"codex {arch}")}",'
        for arch, _ in codex_targets
    )
    codex_bin_entries = "\n".join(
        f'    "{arch}": "{validate_sha256(codex.binary_digests[arch], label=f"codex binary {arch}")}",'
        for arch, _ in codex_targets
    )
    agy_entries = "\n".join(
        f'''    ("{arch}", "{libc}"): (
        "{target}",
        "{validate_sha256(agy.digests[target], label=f"antigravity-cli {target}")}",
    ),'''
        for arch, libc, target, _ in agy_targets
    )
    agy_bin_entries = "\n".join(
        f'''    (
        "{arch}",
        "{libc}",
    ): "{validate_sha256(agy.binary_digests[target], label=f"antigravity-cli binary {target}")}",'''
        for arch, libc, target, _ in agy_targets
    )
    return f'''claude_code_version = "{claude_ver}"
claude_code_sha256: dict[tuple[str, str], tuple[str, str]] = {{
{claude_entries}
}}

codex_version = "{codex_ver}"
codex_sha256: dict[str, str] = {{
{codex_entries}
}}
codex_binary_sha256: dict[str, str] = {{
{codex_bin_entries}
}}

antigravity_version = "{agy_ver}"
antigravity_sha256: dict[tuple[str, str], tuple[str, str]] = {{
{agy_entries}
}}
antigravity_binary_sha256: dict[tuple[str, str], str] = {{
{agy_bin_entries}
}}'''


def is_comment_token(tok: tokenize.TokenInfo) -> bool:
    return tok.type == tokenize.COMMENT


def shares_line_with_next(
    body: list[ast.stmt],
    last_idx: int,
    last_stmt: ast.stmt,
) -> bool:
    return (
        last_idx + 1 < len(body) and body[last_idx + 1].lineno == last_stmt.end_lineno
    )


def shares_line_with_previous(
    body: list[ast.stmt],
    base_idx: int,
    first_stmt: ast.stmt,
) -> bool:
    return base_idx > 0 and body[base_idx - 1].end_lineno == first_stmt.lineno


def update_agent_lock_source(
    source: str,
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> str:
    tree = ast.parse(source)
    positions: dict[str, int] = {}
    for idx, stmt in enumerate(tree.body):
        name = assignment_target_name(stmt)
        if name in lock_assignment_names:
            if name in positions:
                raise ValueError(f"ria/agent.py defines {name!r} more than once")
            positions[name] = idx
    if not has_all_lock_names(positions):
        missing = sorted(set(lock_assignment_names) - set(positions))
        raise ValueError(f"ria/agent.py missing lock assignment(s): {missing}")

    base_idx = positions[lock_assignment_names[0]]
    for offset, expected_name in enumerate(lock_assignment_names):
        actual_pos = positions[expected_name]
        expected_pos = base_idx + offset
        if actual_pos != expected_pos:
            raise ValueError(
                "ria/agent.py lock assignments must remain contiguous and in canonical order"
            )

    first_stmt = tree.body[base_idx]
    last_idx = base_idx + len(lock_assignment_names) - 1
    last_stmt = tree.body[last_idx]
    if last_stmt.end_lineno is None:
        raise ValueError("ria/agent.py AST missing end line number")
    if shares_line_with_previous(
        tree.body,
        base_idx,
        first_stmt,
    ):
        raise ValueError(
            "ria/agent.py lock start line cannot share line with another statement"
        )
    if shares_line_with_next(
        tree.body,
        last_idx,
        last_stmt,
    ):
        raise ValueError(
            "ria/agent.py lock end line cannot share line with another statement"
        )

    lines = io.StringIO(source, newline="").readlines()
    region = "".join(lines[first_stmt.lineno - 1 : last_stmt.end_lineno])
    for tok in tokenize.generate_tokens(io.StringIO(region).readline):
        if is_comment_token(tok):
            raise ValueError(
                "ria/agent.py lock block contains comments that would be dropped"
            )
    rendered = (
        render_lock_section(
            claude=claude,
            codex=codex,
            agy=agy,
        )
        + "\n"
    )
    updated = (
        "".join(lines[: first_stmt.lineno - 1])
        + rendered
        + "".join(lines[last_stmt.end_lineno :])
    )
    reparsed = extract_current_versions(updated)
    if not matches_expected_versions(
        reparsed,
        claude=claude,
        codex=codex,
        agy=agy,
    ):
        raise ValueError("updated ria/agent.py failed post-rewrite AST verification")
    return updated


class strict_redirect_handler(urllib.request.HTTPRedirectHandler):
    max_redirections: ClassVar[int] = max_redirect_hops
    max_repeats: ClassVar[int] = 1

    def __init__(
        self,
        *,
        deadline: float | None = None,
        total_timeout_sec: float = max_text_total_sec,
        allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
        allow_redirect_hosts: bool = True,
        bearer_prefix: str | None = None,
    ) -> None:
        super().__init__()
        self.deadline: float | None = deadline
        self.total_timeout_sec: float = total_timeout_sec
        self.allowed_prefixes: tuple[str, ...] = allowed_prefixes
        self.allow_redirect_hosts: bool = allow_redirect_hosts
        self.bearer_prefix: str | None = bearer_prefix
        self.redirect_count: int = 0

    @override
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        allowed_prefixes = self.allowed_prefixes
        allow_redirect_hosts = self.allow_redirect_hosts
        safe_url = validate_https_url(
            resolved,
            allowed_prefixes=allowed_prefixes,
            allow_redirect_hosts=allow_redirect_hosts,
        )
        next_req = super().redirect_request(
            req,
            fp,
            code,
            msg,
            headers,
            safe_url,
        )
        if next_req is None:
            return None
        if should_strip_bearer_auth(safe_url, self.bearer_prefix):
            for header_map in (next_req.headers, next_req.unredirected_hdrs):
                for key in list(header_map):
                    lower_key = key.lower()
                    if lower_key == "authorization":
                        _ = header_map.pop(key, None)
        return next_req

    @override
    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        try:
            fp.close()
        except OSError:
            pass
        newurl = headers.get("location") or headers.get("uri")
        if not newurl:
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                msg,
                headers,
                None,
            )
        self.redirect_count += 1
        count = self.redirect_count
        limit = self.max_redirections
        if count > limit:
            raise ValueError(f"too many redirects ({count} > {limit})")
        hop_timeout = request_timeout_sec
        deadline = self.deadline
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"redirect from {req.full_url} exceeded total deadline ({self.total_timeout_sec}s)"
                )
            hop_timeout = min(request_timeout_sec, remaining)
        next_req = self.redirect_request(
            req,
            fp,
            code,
            msg,
            headers,
            newurl,
        )
        if next_req is None:
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                msg,
                headers,
                None,
            )
        return cast(object, self.parent.open(next_req, timeout=hop_timeout))

    @override
    def http_error_301(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        return self.http_error_302(
            req,
            fp,
            code,
            msg,
            headers,
        )

    @override
    def http_error_303(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        return self.http_error_302(
            req,
            fp,
            code,
            msg,
            headers,
        )

    @override
    def http_error_307(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        return self.http_error_302(
            req,
            fp,
            code,
            msg,
            headers,
        )

    @override
    def http_error_308(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        return self.http_error_302(
            req,
            fp,
            code,
            msg,
            headers,
        )


def is_expected_tarball_member(member: tarfile.TarInfo, member_name: str) -> bool:
    return member.isfile() and member.name == member_name


def has_remaining_bytes(remaining_attr: object) -> bool:
    return isinstance(remaining_attr, int) and remaining_attr > 0


def is_truncated_body(total: int, declared: int | None) -> bool:
    return declared is not None and total != declared


def verify_complete_body(
    resp: http.client.HTTPResponse,
    *,
    total: int,
    declared: int | None,
    url: str,
    require_non_empty: bool = False,
) -> None:
    if is_truncated_body(total, declared):
        raise ValueError(
            f"truncated response from {url}: read {total} of {declared} declared bytes"
        )
    remaining_attr = cast(
        object,
        getattr(
            resp,
            "length",
            None,
        ),
    )
    if has_remaining_bytes(remaining_attr):
        raise ValueError(
            f"incomplete response from {url}: {remaining_attr} bytes remaining"
        )
    if require_non_empty and total == 0:
        raise ValueError(f"empty response body from {url}")


def read_chunk_within_deadline(
    resp: http.client.HTTPResponse,
    *,
    deadline: float,
    url: str,
    total_timeout_sec: float,
) -> bytes:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(
            f"response from {url} exceeded total deadline ({total_timeout_sec}s)"
        )
    fp = cast(
        object,
        getattr(
            resp,
            "fp",
            None,
        ),
    )
    raw = (
        cast(
            object,
            getattr(
                fp,
                "raw",
                None,
            ),
        )
        if fp is not None
        else None
    )
    sock = (
        cast(
            object,
            getattr(
                raw,
                "_sock",
                None,
            ),
        )
        if raw is not None
        else None
    )
    settimeout = getattr(
        sock,
        "settimeout",
        None,
    )
    if callable(settimeout):
        _ = settimeout(min(request_timeout_sec, remaining))
    read1 = getattr(
        resp,
        "read1",
        None,
    )
    if callable(read1):
        return cast(bytes, read1(stream_chunk_bytes))
    return resp.read(stream_chunk_bytes)


def exceeds_declared_cap(declared: int | None, max_bytes: int) -> bool:
    return declared is not None and declared > max_bytes


def is_conflicting_length(declared: int | None, val: int) -> bool:
    return declared is not None and declared != val


def is_ascii_digits(token: str) -> bool:
    return token.isascii() and token.isdigit()


def check_content_length(
    resp: http.client.HTTPResponse,
    *,
    max_bytes: int,
    url: str,
) -> int | None:
    headers = resp.headers
    get_all = getattr(
        headers,
        "get_all",
        None,
    )
    if callable(get_all):
        raw_values = cast(list[str] | None, get_all("Content-Length")) or []
    else:
        single = headers.get("Content-Length")
        raw_values = [single] if single is not None else []
    declared: int | None = None
    for raw in raw_values:
        parts = raw.split(",")
        if not parts:
            raise ValueError(f"malformed Content-Length header from {url}: {raw!r}")
        for part in parts:
            token = part.strip()
            if not is_ascii_digits(token):
                raise ValueError(f"malformed Content-Length header from {url}: {raw!r}")
            val = int(token)
            if is_conflicting_length(declared, val):
                raise ValueError(f"conflicting Content-Length headers from {url}")
            declared = val
    if exceeds_declared_cap(declared, max_bytes):
        raise ValueError(
            f"response from {url} declared Content-Length {declared} exceeding cap {max_bytes}"
        )
    return declared


def check_response_status(resp: http.client.HTTPResponse, *, url: str) -> None:
    status = cast(
        object,
        getattr(
            resp,
            "status",
            None,
        ),
    )
    if status != 200:
        raise ValueError(f"unexpected HTTP status {status!r} from {url}")


def build_strict_opener(
    *,
    deadline: float | None = None,
    total_timeout_sec: float = max_text_total_sec,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = True,
    bearer_prefix: str | None = None,
) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        strict_redirect_handler(
            deadline=deadline,
            total_timeout_sec=total_timeout_sec,
            allowed_prefixes=allowed_prefixes,
            allow_redirect_hosts=allow_redirect_hosts,
            bearer_prefix=bearer_prefix,
        )
    )


def should_attach_bearer_auth(safe_url: str, bearer_prefix: str | None) -> bool:
    return bearer_prefix is not None and safe_url.startswith(bearer_prefix)


def has_unsafe_path_segment(segments: list[str]) -> bool:
    return any(seg in {"", ".", ".."} for seg in segments)


def has_control_or_backslash(text: str) -> bool:
    return "\\" in text or any(
        ord(ch) < ascii_space or ord(ch) == ascii_del for ch in text
    )


def has_encoded_path_escape(lower_raw: str) -> bool:
    return any(tok in lower_raw for tok in ("%2e", "%2f", "%5c", "%00"))


def has_valid_url_path_prefix(raw_path: str) -> bool:
    return raw_path.startswith("/") and "//" not in raw_path


def validate_clean_url_path(raw_path: str, *, url: str) -> None:
    if not has_valid_url_path_prefix(raw_path):
        raise ValueError(f"invalid URL path in {url!r}")
    lower_raw = raw_path.lower()
    if has_encoded_path_escape(lower_raw):
        raise ValueError(f"encoded traversal or separator forbidden in URL: {url!r}")
    decoded = urllib.parse.unquote(raw_path)
    if has_control_or_backslash(decoded):
        raise ValueError(f"invalid decoded path in URL: {url!r}")
    for path_str in (raw_path, decoded):
        segments = path_str.lstrip("/").split("/")
        if has_unsafe_path_segment(segments):
            raise ValueError(f"unsafe path segment in URL: {url!r}")


def is_allowed_https_port(port: int | None) -> bool:
    return port in {None, 443}


def has_embedded_credentials(parsed: urllib.parse.SplitResult) -> bool:
    return parsed.username is not None or parsed.password is not None


def is_https_url_with_netloc(parsed: urllib.parse.SplitResult) -> bool:
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


def has_dirty_url_chars(url: str) -> bool:
    return (
        not url
        or "\\" in url
        or any(
            ch.isspace() or ord(ch) < ascii_space or ord(ch) == ascii_del for ch in url
        )
    )


def validate_https_url(
    url: str,
    *,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = False,
) -> str:
    if has_dirty_url_chars(url):
        raise ValueError(f"expected clean https URL, got {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if not is_https_url_with_netloc(parsed):
        raise ValueError(f"expected https URL, got {url!r}")
    if has_embedded_credentials(parsed):
        raise ValueError("URL cannot include embedded credentials")
    if not is_allowed_https_port(parsed.port):
        raise ValueError(f"unexpected non-443 port in URL: {url!r}")
    if parsed.fragment:
        raise ValueError(f"URL fragment forbidden: {url!r}")
    validate_clean_url_path(parsed.path, url=url)
    host = (parsed.hostname or "").lower()
    if any(url.startswith(prefix) for prefix in allowed_prefixes):
        if parsed.query:
            raise ValueError(f"unexpected query string in URL: {url!r}")
        return url
    if allow_redirect_hosts and host in allowed_redirect_hosts:
        return url
    raise ValueError(f"URL {url!r} is not in allowed fetch origins")


def build_request(
    url: str,
    *,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    bearer_prefix: str | None = None,
) -> urllib.request.Request:
    safe_url = validate_https_url(
        url,
        allowed_prefixes=allowed_prefixes,
        allow_redirect_hosts=False,
    )
    headers = {"User-Agent": user_agent}
    if should_attach_bearer_auth(safe_url, bearer_prefix):
        headers["Accept"] = "application/vnd.github+json"
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(safe_url, headers=headers)


def fetch_verified_tarball_member_sha256(
    url: str,
    *,
    expected_tarball_sha256: str,
    member_name: str,
    label: str,
    max_bytes: int = max_binary_bytes,
    total_timeout_sec: float = max_binary_total_sec,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = True,
) -> str:
    req = build_request(
        url,
        allowed_prefixes=allowed_prefixes,
        bearer_prefix=None,
    )
    deadline = time.monotonic() + total_timeout_sec
    opener = build_strict_opener(
        deadline=deadline,
        total_timeout_sec=total_timeout_sec,
        allowed_prefixes=allowed_prefixes,
        allow_redirect_hosts=allow_redirect_hosts,
        bearer_prefix=None,
    )
    tar_hasher = hashlib.sha256()
    total = 0
    open_timeout = min(request_timeout_sec, max(0.001, deadline - time.monotonic()))
    with tempfile.TemporaryFile() as tmp_tar:
        with cast(
            http.client.HTTPResponse,
            opener.open(req, timeout=open_timeout),
        ) as resp:
            check_response_status(resp, url=url)
            declared = check_content_length(
                resp,
                max_bytes=max_bytes,
                url=url,
            )
            while True:
                chunk = read_chunk_within_deadline(
                    resp,
                    deadline=deadline,
                    url=url,
                    total_timeout_sec=total_timeout_sec,
                )
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"download from {url} exceeded {max_bytes} bytes")
                tar_hasher.update(chunk)
                _ = tmp_tar.write(chunk)
            verify_complete_body(
                resp,
                total=total,
                declared=declared,
                url=url,
                require_non_empty=True,
            )
        actual_tar_sha = tar_hasher.hexdigest()
        if actual_tar_sha != expected_tarball_sha256:
            raise ValueError(
                f"{label} tarball sha256 mismatch: expected {expected_tarball_sha256}, got {actual_tar_sha}"
            )
        _ = tmp_tar.seek(0)
        decompressed_limit = max_bytes + max_tar_metadata_bytes
        with gzip.GzipFile(fileobj=tmp_tar, mode="rb") as gz_stream:
            limited = bounded_gzip_reader(
                gz_stream,
                limit=decompressed_limit,
                label=label,
            )
            with tarfile.open(
                fileobj=cast(IO[bytes], cast(object, limited)),
                mode="r|",
            ) as archive:
                member = archive.next()
                if member is None:
                    raise ValueError(
                        f"{label} tarball must contain exactly 1 member, got 0"
                    )
                if not is_expected_tarball_member(member, member_name):
                    raise ValueError(
                        f"{label} tarball member mismatch: expected regular file {member_name!r}, got {member.name!r}"
                    )
                if member.size > max_bytes:
                    raise ValueError(
                        f"{label} extracted binary exceeds cap ({member.size} > {max_bytes})"
                    )
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(
                        f"{label} failed to read tarball member {member_name!r}"
                    )
                bin_hasher = hashlib.sha256()
                extracted_bytes = 0
                while chunk := extracted.read(stream_chunk_bytes):
                    extracted_bytes += len(chunk)
                    if extracted_bytes > max_bytes:
                        raise ValueError(
                            f"{label} extracted binary exceeded {max_bytes} bytes"
                        )
                    bin_hasher.update(chunk)
                if extracted_bytes != member.size:
                    raise ValueError(
                        f"{label} extracted binary size mismatch: expected {member.size}, got {extracted_bytes}"
                    )
                extra_member = archive.next()
                if extra_member is not None:
                    raise ValueError(
                        f"{label} tarball must contain exactly 1 member, found extra member {extra_member.name!r}"
                    )
                return bin_hasher.hexdigest()


@final
class bounded_gzip_reader:
    __slots__ = ("label", "limit", "read_bytes", "stream")

    def __init__(
        self,
        stream: gzip.GzipFile,
        *,
        limit: int,
        label: str,
    ) -> None:
        self.stream: gzip.GzipFile = stream
        self.limit: int = limit
        self.label: str = label
        self.read_bytes: int = 0

    def read(self, size: int = -1) -> bytes:
        remaining = self.limit - self.read_bytes
        to_read = clamp_decompressed_read_size(size, remaining)
        chunk = self.stream.read(to_read)
        total = self.read_bytes + len(chunk)
        self.read_bytes = total
        limit = self.limit
        if total > limit:
            raise ValueError(
                f"{self.label} decompressed tarball exceeded cap ({limit} bytes)"
            )
        return chunk


def is_same_release_digests(rel: agent_release, current_rel: agent_release) -> bool:
    return rel.version == current_rel.version and rel.digests == current_rel.digests


def populate_tarball_binary_digests(
    rel: agent_release,
    *,
    current_rel: agent_release,
    member_for_key: Mapping[str, str],
    label: str,
) -> agent_release:
    if rel.binary_digests:
        return rel
    if is_same_release_digests(rel, current_rel):
        return agent_release(
            version=rel.version,
            digests=dict(rel.digests),
            binary_digests=dict(current_rel.binary_digests),
            download_urls=dict(rel.download_urls),
        )
    resolved_slug = github_repo_slugs.get(label)
    download_prefixes = (
        (f"https://github.com/{resolved_slug}/releases/download/",)
        if resolved_slug is not None
        else allowed_initial_url_prefixes
    )
    bin_digests: dict[str, str] = {}
    for key, member_name in member_for_key.items():
        asset_url = rel.download_urls.get(key)
        if asset_url is None:
            raise ValueError(
                f"{label} release {rel.version} missing download URL for {key!r}"
            )
        bin_digests[key] = fetch_verified_tarball_member_sha256(
            asset_url,
            expected_tarball_sha256=rel.digests[key],
            member_name=member_name,
            label=f"{label} {key}",
            allowed_prefixes=download_prefixes,
            allow_redirect_hosts=True,
        )
    return agent_release(
        version=rel.version,
        digests=dict(rel.digests),
        binary_digests=bin_digests,
        download_urls=dict(rel.download_urls),
    )


def has_agent_release_diff(old_rel: agent_release, rel: agent_release) -> bool:
    return (
        rel.version != old_rel.version
        or rel.digests != old_rel.digests
        or (bool(rel.binary_digests) and rel.binary_digests != old_rel.binary_digests)
    )


def has_release_changes(
    current: Mapping[str, agent_release],
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> bool:
    for key, rel in (
        ("claude-code", claude),
        ("codex", codex),
        ("antigravity-cli", agy),
    ):
        old_rel = current[key]
        if has_agent_release_diff(old_rel, rel):
            return True
    return False


def is_forbidden_repin(
    old_rel: agent_release,
    new_rel: agent_release,
    *,
    allow_repin: bool,
) -> bool:
    return (
        not allow_repin
        and new_rel.version == old_rel.version
        and new_rel.digests != old_rel.digests
    )


def prerelease_sort_key(pre: str) -> tuple[tuple[int, int, str], ...]:
    parts: list[tuple[int, int, str]] = []
    for seg in pre.split("."):
        if is_ascii_digits(seg):
            parts.append((0, int(seg), ""))
        else:
            parts.append((1, 0, seg))
    return tuple(parts)


def version_sort_key(
    version: str,
) -> tuple[tuple[int, ...], int, tuple[tuple[int, int, str], ...]]:
    matched = version_re.fullmatch(version.strip())
    if matched is None:
        raise ValueError(f"invalid version for comparison: {version!r}")
    nums = tuple(int(part) for part in matched.group(1).split("."))
    pre = matched.group(2)
    return (
        nums,
        1 if pre is None else 0,
        () if pre is None else prerelease_sort_key(pre),
    )


def is_forbidden_downgrade(
    old_rel: agent_release,
    new_rel: agent_release,
    *,
    allow_downgrade: bool,
) -> bool:
    return not allow_downgrade and version_sort_key(new_rel.version) < version_sort_key(
        old_rel.version
    )


def check_lock_policy(
    current: Mapping[str, agent_release],
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
    allow_downgrade: bool,
    allow_repin: bool,
) -> None:
    checks = (
        ("claude-code", current["claude-code"], claude),
        ("codex", current["codex"], codex),
        ("antigravity-cli", current["antigravity-cli"], agy),
    )
    for label, old_rel, new_rel in checks:
        if is_forbidden_downgrade(
            old_rel,
            new_rel,
            allow_downgrade=allow_downgrade,
        ):
            raise ValueError(
                f"refusing downgrade for {label}: pinned {old_rel.version} -> upstream {new_rel.version}; pass --allow-downgrade to force"
            )
        if is_forbidden_repin(
            old_rel,
            new_rel,
            allow_repin=allow_repin,
        ):
            raise ValueError(
                f"refusing digest re-pin for unchanged {label} {new_rel.version}; pass --allow-repin to force"
            )


def fetch_sha256(
    url: str,
    *,
    max_bytes: int = max_binary_bytes,
    total_timeout_sec: float = max_binary_total_sec,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = False,
) -> str:
    req = build_request(
        url,
        allowed_prefixes=allowed_prefixes,
        bearer_prefix=None,
    )
    deadline = time.monotonic() + total_timeout_sec
    opener = build_strict_opener(
        deadline=deadline,
        total_timeout_sec=total_timeout_sec,
        allowed_prefixes=allowed_prefixes,
        allow_redirect_hosts=allow_redirect_hosts,
        bearer_prefix=None,
    )
    hasher = hashlib.sha256()
    total = 0
    open_timeout = min(request_timeout_sec, max(0.001, deadline - time.monotonic()))
    with cast(
        http.client.HTTPResponse,
        opener.open(req, timeout=open_timeout),
    ) as resp:
        check_response_status(resp, url=url)
        declared = check_content_length(
            resp,
            max_bytes=max_bytes,
            url=url,
        )
        while True:
            chunk = read_chunk_within_deadline(
                resp,
                deadline=deadline,
                url=url,
                total_timeout_sec=total_timeout_sec,
            )
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"download from {url} exceeded {max_bytes} bytes")
            hasher.update(chunk)
        verify_complete_body(
            resp,
            total=total,
            declared=declared,
            url=url,
            require_non_empty=True,
        )
    return hasher.hexdigest()


def can_backfill_digest(
    key: str,
    filename: str,
    digests: Mapping[str, str],
    checksum_map: Mapping[str, str],
) -> bool:
    return key not in digests and filename in checksum_map


def fetch_text(
    url: str,
    *,
    total_timeout_sec: float = max_text_total_sec,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = False,
    bearer_prefix: str | None = None,
) -> str:
    req = build_request(
        url,
        allowed_prefixes=allowed_prefixes,
        bearer_prefix=bearer_prefix,
    )
    deadline = time.monotonic() + total_timeout_sec
    opener = build_strict_opener(
        deadline=deadline,
        total_timeout_sec=total_timeout_sec,
        allowed_prefixes=allowed_prefixes,
        allow_redirect_hosts=allow_redirect_hosts,
        bearer_prefix=bearer_prefix,
    )
    chunks: list[bytes] = []
    total = 0
    open_timeout = min(request_timeout_sec, max(0.001, deadline - time.monotonic()))
    with cast(
        http.client.HTTPResponse,
        opener.open(req, timeout=open_timeout),
    ) as resp:
        check_response_status(resp, url=url)
        declared = check_content_length(
            resp,
            max_bytes=max_json_bytes,
            url=url,
        )
        while True:
            chunk = read_chunk_within_deadline(
                resp,
                deadline=deadline,
                url=url,
                total_timeout_sec=total_timeout_sec,
            )
            if not chunk:
                break
            total += len(chunk)
            if total > max_json_bytes:
                raise ValueError(f"response from {url} exceeded {max_json_bytes} bytes")
            chunks.append(chunk)
        verify_complete_body(
            resp,
            total=total,
            declared=declared,
            url=url,
        )
    return b"".join(chunks).decode("utf-8")


def parse_checksums_text(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in text.splitlines():
        matched = checksum_line_re.match(line)
        if matched is None:
            continue
        digest = matched.group(1).lower()
        filename = Path(matched.group(2)).name
        found[filename] = digest
    return found


def has_all_expected_digests(
    digests: Mapping[str, str], expected_assets: Mapping[str, str]
) -> bool:
    return len(digests) >= len(expected_assets)


def fill_missing_digests_from_checksums(
    digests: dict[str, str],
    *,
    expected_assets: Mapping[str, str],
    checksums_url: str,
    download_prefix: str,
    label: str,
) -> None:
    if has_all_expected_digests(digests, expected_assets):
        return
    checksum_map = parse_checksums_text(
        fetch_text(
            checksums_url,
            allowed_prefixes=(download_prefix,),
            allow_redirect_hosts=True,
            bearer_prefix=None,
        )
    )
    for key, filename in expected_assets.items():
        if can_backfill_digest(
            key,
            filename,
            digests,
            checksum_map,
        ):
            digests[key] = validate_sha256(
                checksum_map[filename], label=f"{label} {filename}"
            )


def is_unsafe_asset_name(name: str) -> bool:
    return (
        not name
        or "/" in name
        or "\\" in name
        or name in {".", ".."}
        or any(
            ch.isspace() or ord(ch) < ascii_space or ord(ch) == ascii_del for ch in name
        )
    )


def validate_release_asset_url(
    url: str,
    *,
    repo_slug: str,
    tag: str,
    name: str,
    label: str,
) -> str:
    if is_unsafe_asset_name(name):
        raise ValueError(f"{label} release contains unsafe asset name {name!r}")
    download_prefix = f"https://github.com/{repo_slug}/releases/download/"
    safe_url = validate_https_url(
        url,
        allowed_prefixes=(download_prefix,),
        allow_redirect_hosts=False,
    )
    expected_url = f"{download_prefix}{tag}/{name}"
    if safe_url != expected_url:
        raise ValueError(
            f"{label} asset {name!r} download URL mismatch: expected {expected_url!r}, got {safe_url!r}"
        )
    return safe_url


def is_checksum_asset_name(lower_name: str) -> bool:
    return "checksum" in lower_name or lower_name.endswith(".sha256")


def parse_github_release(
    payload: Mapping[str, object],
    *,
    expected_assets: Mapping[str, str],
    tag_prefix: str,
    label: str,
    repo_slug: str | None = None,
) -> tuple[str, dict[str, str], dict[str, str], str | None]:
    resolved_slug = repo_slug or github_repo_slugs.get(label)
    if resolved_slug is None:
        raise ValueError(f"unknown GitHub repo slug for {label!r}")
    raw_tag = payload.get("tag_name")
    match raw_tag:
        case str() if raw_tag.strip():
            tag = raw_tag.strip()
        case _:
            raise ValueError(f"{label} GitHub release missing tag_name")
    if tag_prefix:
        if not tag.startswith(tag_prefix):
            raise ValueError(
                f"{label} release tag {tag!r} missing expected prefix {tag_prefix!r}"
            )
        version = validate_version(tag.removeprefix(tag_prefix), label=label)
    else:
        version = validate_version(tag.removeprefix("v"), label=label)

    raw_assets = payload.get("assets")
    match raw_assets:
        case list():
            assets_list = cast(list[object], raw_assets)
        case _:
            raise ValueError(f"{label} GitHub release missing assets list")

    by_filename = {filename: key for key, filename in expected_assets.items()}
    digests: dict[str, str] = {}
    download_urls: dict[str, str] = {}
    checksums_url: str | None = None
    for item in assets_list:
        if not isinstance(item, Mapping):
            continue
        asset = cast(Mapping[str, object], item)
        match (asset.get("name"), asset.get("browser_download_url")):
            case (str() as name, str() as url):
                pass
            case _:
                continue
        lower_name = name.lower()
        if is_checksum_asset_name(lower_name):
            checksums_url = validate_release_asset_url(
                url,
                repo_slug=resolved_slug,
                tag=tag,
                name=name,
                label=label,
            )
        key = by_filename.get(name)
        if key is None:
            continue
        download_urls[key] = validate_release_asset_url(
            url,
            repo_slug=resolved_slug,
            tag=tag,
            name=name,
            label=label,
        )
        raw_digest = asset.get("digest")
        match raw_digest:
            case str() if raw_digest.strip():
                digests[key] = validate_sha256(raw_digest, label=f"{label} {name}")
            case _:
                pass
    return version, digests, download_urls, checksums_url


def fetch_json_object(
    url: str,
    *,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = False,
    bearer_prefix: str | None = None,
) -> dict[str, object]:
    raw = cast(
        object,
        json.loads(
            fetch_text(
                url,
                allowed_prefixes=allowed_prefixes,
                allow_redirect_hosts=allow_redirect_hosts,
                bearer_prefix=bearer_prefix,
            )
        ),
    )
    match raw:
        case dict():
            return cast(dict[str, object], raw)
        case _:
            raise ValueError(f"expected JSON object from {url}")


def fetch_github_agent_release(
    url: str,
    *,
    expected_assets: Mapping[str, str],
    tag_prefix: str,
    label: str,
    allow_tofu: bool = False,
    repo_slug: str | None = None,
) -> agent_release:
    resolved_slug = repo_slug or github_repo_slugs.get(label)
    if resolved_slug is None:
        raise ValueError(f"unknown GitHub repo slug for {label!r}")
    api_prefix = f"https://api.github.com/repos/{resolved_slug}/releases/"
    download_prefix = f"https://github.com/{resolved_slug}/releases/download/"
    payload = fetch_json_object(
        url,
        allowed_prefixes=(api_prefix,),
        allow_redirect_hosts=False,
        bearer_prefix=api_prefix,
    )
    version, digests, download_urls, checksums_url = parse_github_release(
        payload,
        expected_assets=expected_assets,
        tag_prefix=tag_prefix,
        label=label,
        repo_slug=resolved_slug,
    )
    if checksums_url is not None:
        fill_missing_digests_from_checksums(
            digests,
            expected_assets=expected_assets,
            checksums_url=checksums_url,
            download_prefix=download_prefix,
            label=label,
        )
    for key, filename in expected_assets.items():
        if key in digests:
            continue
        asset_url = download_urls.get(key)
        if asset_url is None:
            raise ValueError(f"{label} release {version} missing asset {filename!r}")
        if not allow_tofu:
            raise ValueError(
                f"{label} release {version} asset {filename!r} has no upstream digest or checksum file; pass --allow-tofu to hash downloaded binary directly"
            )
        print(
            f"WARNING: --allow-tofu enabled; hashing {label} {version} {filename} directly",
            file=sys.stderr,
        )
        digests[key] = validate_sha256(
            fetch_sha256(
                asset_url,
                allowed_prefixes=(download_prefix,),
                allow_redirect_hosts=True,
            ),
            label=f"{label} {filename}",
        )
    return agent_release(
        version=version,
        digests=digests,
        download_urls=download_urls,
    )


def parse_claude_manifest(payload: Mapping[str, object]) -> dict[str, str]:
    raw_platforms = payload.get("platforms")
    match raw_platforms:
        case Mapping():
            platforms = cast(Mapping[str, object], raw_platforms)
        case _:
            raise ValueError("claude-code manifest missing 'platforms' mapping")
    digests: dict[str, str] = {}
    for _, _, plat in claude_targets:
        raw_entry = platforms.get(plat)
        match raw_entry:
            case Mapping():
                entry = cast(Mapping[str, object], raw_entry)
            case _:
                raise ValueError(f"claude-code manifest missing platform {plat!r}")
        raw_sum = entry.get("checksum")
        match raw_sum:
            case str():
                digests[plat] = validate_sha256(raw_sum, label=f"claude-code {plat}")
            case _:
                raise ValueError(f"claude-code manifest missing checksum for {plat!r}")
    return digests


def fetch_claude_release(*, allow_tofu: bool = False) -> agent_release:
    version = validate_version(
        fetch_text(
            claude_latest_url,
            allowed_prefixes=claude_url_prefixes,
            allow_redirect_hosts=False,
        ),
        label="claude-code",
    )
    manifest_url = claude_manifest_template.format(version=version)
    try:
        digests = parse_claude_manifest(
            fetch_json_object(
                manifest_url,
                allowed_prefixes=claude_url_prefixes,
                allow_redirect_hosts=False,
            )
        )
    except (urllib.error.URLError, ValueError, json.JSONDecodeError) as err:
        if not allow_tofu:
            raise ValueError(
                f"claude-code manifest fetch/validation failed ({err}); pass --allow-tofu to hash downloaded binaries directly"
            ) from err
        print(
            f"WARNING: --allow-tofu enabled; hashing claude-code {version} binaries directly after manifest error: {err}",
            file=sys.stderr,
        )
        digests = {
            plat: fetch_sha256(
                claude_binary_template.format(version=version, plat=plat),
                allowed_prefixes=claude_url_prefixes,
                allow_redirect_hosts=False,
            )
            for _, _, plat in claude_targets
        }
    return agent_release(version=version, digests=digests)


def fetch_latest_releases(
    *, allow_tofu: bool = False
) -> tuple[agent_release, agent_release, agent_release]:
    claude = fetch_claude_release(allow_tofu=allow_tofu)
    codex = fetch_github_agent_release(
        codex_release_url,
        expected_assets=dict(codex_targets),
        tag_prefix="rust-v",
        label="codex",
        allow_tofu=allow_tofu,
    )
    agy = fetch_github_agent_release(
        agy_release_url,
        expected_assets={target: filename for _, _, target, filename in agy_targets},
        tag_prefix="",
        label="antigravity-cli",
        allow_tofu=allow_tofu,
    )
    return claude, codex, agy


def apply_pinned_agent_bump(pinned: pinned_agent_file, opts: bump_options) -> int:
    current_source = pinned.text
    current_lock = extract_current_lock(current_source)
    claude, codex, agy = fetch_latest_releases(allow_tofu=opts.allow_tofu)
    allow_downgrade = opts.allow_downgrade
    allow_repin = opts.allow_repin
    check_lock_policy(
        current_lock,
        claude=claude,
        codex=codex,
        agy=agy,
        allow_downgrade=allow_downgrade,
        allow_repin=allow_repin,
    )
    summary = f"claude-code={claude.version} codex={codex.version} antigravity-cli={agy.version}"
    if opts.check_only:
        if not has_release_changes(
            current_lock,
            claude=claude,
            codex=codex,
            agy=agy,
        ):
            print(f"up to date ({summary})")
            return 0
        print(f"updates available ({summary})")
        return 1
    codex_full = populate_tarball_binary_digests(
        codex,
        current_rel=current_lock["codex"],
        member_for_key={
            arch: f"codex-{arch}-unknown-linux-musl" for arch, _ in codex_targets
        },
        label="codex",
    )
    agy_full = populate_tarball_binary_digests(
        agy,
        current_rel=current_lock["antigravity-cli"],
        member_for_key={target: "antigravity" for _, _, target, _ in agy_targets},
        label="antigravity-cli",
    )
    updated_source = update_agent_lock_source(
        current_source,
        claude=claude,
        codex=codex_full,
        agy=agy_full,
    )
    if updated_source == current_source:
        print(f"up to date ({summary})")
        return 0
    atomic_write_text(
        opts.agent_file,
        updated_source,
        pinned=pinned,
    )
    print(f"updated {opts.agent_file} ({summary})")
    return 0


def run_bump(opts: bump_options) -> int:
    try:
        pinned = open_pinned_agent_file(opts.agent_file)
        try:
            return apply_pinned_agent_bump(pinned, opts)
        finally:
            close_pinned_agent_file(pinned)
    except (
        OSError,
        ValueError,
        TypeError,
        TimeoutError,
        urllib.error.URLError,
        http.client.HTTPException,
        json.JSONDecodeError,
        KeyError,
        SyntaxError,
        UnicodeError,
        RuntimeError,
        tokenize.TokenError,
    ) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


def default_agent_file_path() -> Path:
    return Path(__file__).resolve().parents[1] / "ria" / "agent.py"


def parse_bump_args(argv: list[str] | None) -> bump_options:
    parser = argparse.ArgumentParser(
        description="Update pinned agent CLI versions and SHA-256 digests in ria/agent.py."
    )
    _ = parser.add_argument(
        "--check",
        action="store_true",
        help="Check for newer agent releases without modifying ria/agent.py (exit 0 up-to-date, 1 updates available, 2 error).",
    )
    _ = parser.add_argument(
        "--allow-tofu",
        action="store_true",
        help="Allow hashing binaries directly if upstream digests or manifests are missing.",
    )
    _ = parser.add_argument(
        "--allow-downgrade",
        action="store_true",
        help="Allow pinning a version lower than the currently locked version.",
    )
    _ = parser.add_argument(
        "--allow-repin",
        action="store_true",
        help="Allow replacing SHA-256 digests when the pinned version string did not change.",
    )
    _ = parser.add_argument(
        "--agent-file",
        type=Path,
        default=default_agent_file_path(),
        help="Path to ria/agent.py.",
    )
    ns = parser.parse_args(argv)
    return bump_options(
        agent_file=cast(Path, ns.agent_file),
        check_only=cast(bool, ns.check),
        allow_tofu=cast(bool, ns.allow_tofu),
        allow_downgrade=cast(bool, ns.allow_downgrade),
        allow_repin=cast(bool, ns.allow_repin),
    )


def should_strip_bearer_auth(safe_url: str, bearer_prefix: str | None) -> bool:
    return bearer_prefix is None or not safe_url.startswith(bearer_prefix)


def main(argv: list[str] | None = None) -> int:
    opts = parse_bump_args(argv)
    return run_bump(opts)


def clamp_decompressed_read_size(size: int, remaining: int) -> int:
    probe_limit = remaining + 1
    if size < 0:
        return probe_limit
    return min(size, probe_limit)


if __name__ == "__main__":
    raise SystemExit(main())
