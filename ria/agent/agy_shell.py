import posixpath
import shlex
from pathlib import PurePosixPath

agy_unset_env_block = """
CLOUD_CODE_URL GOOGLE_GEMINI_BASE_URL GOOGLE_VERTEX_BASE_URL
GOOGLE_GENAI_USE_VERTEXAI GOOGLE_CLOUD_PROJECT GOOGLE_CLOUD_LOCATION
GOOGLE_API_KEY GEMINI_API_KEY GOOGLE_APPLICATION_CREDENTIALS
AGY_LLM_GATEWAY_URL AGY_LLM_GATEWAY_API_KEY AGY_LLM_GATEWAY_KEY
AGY_LLM_GATEWAY_HEADERS AGY_LLM_GATEWAY_MODELS AGY_LLM_GATEWAY_EXTRA_MODELS
AGY_CA_CERT AGY_ADC_AUTH AGY_ACCOUNT HTTPS_PROXY HTTP_PROXY ALL_PROXY
https_proxy http_proxy all_proxy SSL_CERT_FILE SSL_CERT_DIR
NODE_TLS_REJECT_UNAUTHORIZED
"""
agy_unset_env_names: tuple[str, ...] = tuple(agy_unset_env_block.split())
root_safe_path_prefix = "PATH=/usr/sbin:/usr/bin:/sbin:/bin; export PATH"
oauth_token_filename = "antigravity-oauth-token"
no_python_sentinel = "__RIA_NO_PYTHON__"
identity_field_count = 3
min_agent_uid = 1000
nobody_uid = 65534
ascii_space = 32
ascii_del = 127
sha256_hex_len = 64
valid_agy_arches = frozenset({"x86_64", "aarch64"})
valid_agy_libcs = frozenset({"glibc", "musl"})
valid_token_actions = frozenset({"prepare", "custody", "cleanup"})
python_probe_sh = 'py=""; if [ -x /opt/ria/bin/python ] && [ "$(stat -L -c \'%u\' /opt/ria/bin/python 2>/dev/null || echo 1)" -eq 0 ]; then py=/opt/ria/bin/python; elif [ -x /usr/bin/python3 ] && [ "$(stat -L -c \'%u\' /usr/bin/python3 2>/dev/null || echo 1)" -eq 0 ]; then py=/usr/bin/python3; elif [ -x /usr/local/bin/python3 ] && [ "$(stat -L -c \'%u\' /usr/local/bin/python3 2>/dev/null || echo 1)" -eq 0 ] && [ "$(stat -c \'%u\' /usr/local/bin 2>/dev/null || echo 1)" -eq 0 ]; then m="$(stat -c \'%a\' /usr/local/bin 2>/dev/null || echo 777)"; case "$m" in *[2367]?|*[2367]) ;; *) py=/usr/local/bin/python3 ;; esac; fi'
pinned_dir_walk_py = """import os, stat, sys
home, uid, gid, tok, action = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
segs = [s for s in home.split("/") if s] + [".gemini", "antigravity-cli"]
fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
try:
    for idx, seg in enumerate(segs):
        try: nxt = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        except FileNotFoundError:
            if action == "cleanup": sys.exit(0)
            sys.exit(1)
        os.close(fd); fd = nxt; st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid not in (0, uid): sys.exit(1)
        if action != "cleanup":
            if (st.st_mode & 0o002) and not (st.st_mode & stat.S_ISVTX): sys.exit(1)
            if (st.st_mode & 0o020) and st.st_gid not in (0, gid) and not (st.st_mode & stat.S_ISVTX): sys.exit(1)
            if idx == len(segs) - 1 and (st.st_mode & 0o077): sys.exit(1)
    if action in ("prepare", "cleanup"):
        try: os.unlink(tok, dir_fd=fd)
        except FileNotFoundError: pass
        if action == "prepare":
            try: os.stat(tok, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError: pass
            else: sys.exit(1)
    else:
        tfd = os.open(tok, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        try:
            tst = os.fstat(tfd)
            if not stat.S_ISREG(tst.st_mode) or tst.st_nlink != 1: sys.exit(1)
            os.fchown(tfd, uid, gid); os.fchmod(tfd, 0o600)
        finally: os.close(tfd)
finally: os.close(fd)"""


def is_unsafe_remote_home(remote_home: str) -> bool:
    return (
        not remote_home.startswith("/")
        or remote_home == "/"
        or any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in remote_home)
        or posixpath.normpath(remote_home) != remote_home
        or ".." in PurePosixPath(remote_home).parts
    )


def is_unsafe_agent_ids(uid: int, gid: int) -> bool:
    return uid == 0 or gid == 0 or uid < min_agent_uid or uid == nobody_uid


def is_ascii_id_pair(uid_s: str, gid_s: str) -> bool:
    return uid_s.isascii() and uid_s.isdigit() and gid_s.isascii() and gid_s.isdigit()


def has_line_break(raw: str) -> bool:
    return "\n" in raw or "\r" in raw


def is_invalid_identity_response(
    return_code: int,
    raw: str,
    parts: list[str],
) -> bool:
    return return_code != 0 or has_line_break(raw) or len(parts) != identity_field_count


def remote_oauth_dir_ancestors(remote_home: str) -> tuple[str, ...]:
    segments = [
        *[seg for seg in remote_home.split("/") if seg],
        ".gemini",
        "antigravity-cli",
    ]
    ancestors: list[str] = []
    current = ""
    for seg in segments:
        current = f"{current}/{seg}"
        ancestors.append(current)
    return tuple(ancestors)


def is_valid_agy_sha_entry(
    sep: str,
    colon: str,
    arch: str,
    libc: str,
    sha: str,
) -> bool:
    return (
        bool(sep)
        and bool(colon)
        and arch in valid_agy_arches
        and libc in valid_agy_libcs
        and len(sha) == sha256_hex_len
        and all(ch in "0123456789abcdef" for ch in sha)
    )


def validate_remote_agent_identity(
    return_code: int, stdout: str
) -> tuple[int, int, str]:
    raw = stdout.rstrip("\r\n")
    parts = raw.split("\t")
    if is_invalid_identity_response(
        return_code,
        raw,
        parts,
    ):
        raise ValueError("failed to resolve container agent identity for agy OAuth")
    uid_s, gid_s, remote_home = parts
    if not is_ascii_id_pair(uid_s, gid_s):
        raise ValueError("failed to resolve container agent identity for agy OAuth")
    uid, gid = int(uid_s), int(gid_s)
    if is_unsafe_agent_ids(uid, gid):
        raise ValueError(
            f"refusing unsafe container agent identity uid={uid} gid={gid} for agy OAuth"
        )
    if is_unsafe_remote_home(remote_home):
        raise ValueError("refusing unsafe container HOME path for agy OAuth")
    return uid, gid, remote_home


def render_verify_parent_dirs_shell(
    remote_home: str,
    *,
    uid: int,
    gid: int = 0,
) -> str:
    ancestors = remote_oauth_dir_ancestors(remote_home)
    last_idx = len(ancestors) - 1
    parts: list[str] = ["set -eu"]
    for idx, path in enumerate(ancestors):
        q = shlex.quote(path)
        parts.append(
            f'test -d {q}; test ! -L {q}; st="$(stat -c \'%u %g %a\' {q})"; set -- $st; test "$1" -eq 0 -o "$1" -eq {uid}; if [ $((0$3 & 02)) -ne 0 ] && [ $((0$3 & 01000)) -eq 0 ]; then exit 1; fi; if [ $((0$3 & 020)) -ne 0 ] && [ "$2" -ne 0 ] && [ "$2" -ne {gid} ] && [ $((0$3 & 01000)) -eq 0 ]; then exit 1; fi'
        )
        if idx == last_idx:
            parts.append("test $((0$3 & 077)) -eq 0")
    return "; ".join(parts)


def render_pre_upload_agy_attest_command(
    expected_sha256: dict[tuple[str, str], str], *, remote_home: str
) -> str:
    cases = " ".join(
        f'{arch}:{libc}) sha="{sha}" ;;'
        for (arch, libc), sha in expected_sha256.items()
    )
    qh = shlex.quote(remote_home.rstrip("/"))
    return "; ".join(
        [
            root_safe_path_prefix,
            "set -eu",
            'for rd in /usr /usr/local /usr/local/bin; do test -d "$rd"; test ! -L "$rd"; rs="$(stat -c \'%u %g %a %h\' "$rd")"; set -- $rs; test "$1" -eq 0; test $((0$3 & 022)) -eq 0; done',
            "test -f /usr/local/bin/agy; test ! -L /usr/local/bin/agy",
            'st="$(stat -c \'%u %g %a %h\' /usr/local/bin/agy)"; set -- $st; test "$1" -eq 0; test "$2" -eq 0; test "$3" = "755"; test "$4" -eq 1',
            'for sd in /usr/sbin /usr/bin /sbin /bin /usr/local/sbin; do test ! -e "$sd/agy"; test ! -L "$sd/agy"; done',
            f"test -d {qh}; test ! -L {qh}; test -d {qh}/.local; test ! -L {qh}/.local; test -d {qh}/.local/bin; test ! -L {qh}/.local/bin; test -L {qh}/.local/bin/agy",
            f'test "$(readlink {qh}/.local/bin/agy)" = "/usr/local/bin/agy"',
            'arch="$(uname -m)"; if [ -e /lib/ld-musl-x86_64.so.1 ] || [ -e /lib/ld-musl-aarch64.so.1 ] || (ldd --version 2>&1 || true) | grep -qi musl; then libc=musl; else libc=glibc; fi',
            f'case "${{arch}}:${{libc}}" in {cases} *) echo "unsupported target: ${{arch}}:${{libc}}" >&2; exit 1 ;; esac',
            "printf '%s  %s\\n' \"$sha\" /usr/local/bin/agy | sha256sum -c -",
        ]
    )


def render_pinned_token_action_command(
    remote_home: str,
    *,
    uid: int,
    gid: int,
    action: str,
) -> str:
    if action not in valid_token_actions:
        raise ValueError(f"unsupported oauth token action: {action!r}")
    return "; ".join(
        [
            root_safe_path_prefix,
            python_probe_sh,
            f"if [ -z \"$py\" ]; then printf '%s\\n' {shlex.quote(no_python_sentinel)}; exit 0; fi",
            f'"$py" -I -c {shlex.quote(pinned_dir_walk_py)} {shlex.quote(remote_home)} {uid} {gid} {shlex.quote(oauth_token_filename)} {shlex.quote(action)}',
        ]
    )


def render_clean_agy_env_prefix() -> str:
    return " ".join(("env", *(f"-u {name}" for name in agy_unset_env_names)))


def parse_expected_agy_binary_sha256(raw: str) -> dict[tuple[str, str], str]:
    parsed: dict[tuple[str, str], str] = {}
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        target_key, sep, sha = cleaned.partition("=")
        arch, colon, libc = target_key.partition(":")
        if not is_valid_agy_sha_entry(
            sep,
            colon,
            arch,
            libc,
            sha,
        ):
            raise ValueError(f"invalid RIA_AGY_BINARY_SHA256 entry: {cleaned!r}")
        parsed[(arch, libc)] = sha
    return parsed
