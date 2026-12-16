import importlib
import os
import posixpath
import shlex
from collections.abc import Awaitable, Callable
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import cast

agy_unset_env_names: tuple[str, ...] = (
    "CLOUD_CODE_URL",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_VERTEX_BASE_URL",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "AGY_LLM_GATEWAY_URL",
    "AGY_LLM_GATEWAY_API_KEY",
    "AGY_LLM_GATEWAY_KEY",
    "AGY_LLM_GATEWAY_HEADERS",
    "AGY_LLM_GATEWAY_MODELS",
    "AGY_LLM_GATEWAY_EXTRA_MODELS",
    "AGY_CA_CERT",
    "AGY_ADC_AUTH",
    "AGY_ACCOUNT",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "ALL_PROXY",
    "https_proxy",
    "http_proxy",
    "all_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_TLS_REJECT_UNAUTHORIZED",
)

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
valid_google_providers = frozenset({None, "google", "gemini"})
oauth_export_names = frozenset({"AntigravityOAuthCli", "antigravity_oauth_cli"})


def render_pre_upload_agy_attest_command(
    expected_sha256: dict[tuple[str, str], str], *, remote_home: str
) -> str:
    cases = " ".join(
        f'{arch}:{libc}) sha="{sha}" ;;'
        for (arch, libc), sha in expected_sha256.items()
    )
    quoted_home = shlex.quote(remote_home.rstrip("/"))
    return "; ".join(
        [
            root_safe_path_prefix,
            "set -eu",
            "test -f /usr/local/bin/agy",
            "test ! -L /usr/local/bin/agy",
            "st=\"$(stat -c '%u %g %a %h' /usr/local/bin/agy)\"",
            "set -- $st",
            'test "$1" -eq 0',
            'test "$2" -eq 0',
            'test "$3" = "755"',
            'test "$4" -eq 1',
            f"test -L {quoted_home}/.local/bin/agy",
            f'test "$(readlink {quoted_home}/.local/bin/agy)" = "/usr/local/bin/agy"',
            'arch="$(uname -m)"; if [ -e /lib/ld-musl-x86_64.so.1 ] || [ -e /lib/ld-musl-aarch64.so.1 ] || (ldd --version 2>&1 || true) | grep -qi musl; then libc=musl; else libc=glibc; fi',
            f'case "${{arch}}:${{libc}}" in {cases} *) echo "unsupported target: ${{arch}}:${{libc}}" >&2; exit 1 ;; esac',
            "printf '%s  %s\\n' \"$sha\" /usr/local/bin/agy | sha256sum -c -",
        ]
    )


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


def read_attr(obj: object, name: str) -> object:
    return cast(object, getattr(obj, name))


def is_no_python_result(result: object) -> bool:
    rc = cast(int, read_attr(result, "return_code"))
    out = (cast(str | None, read_attr(result, "stdout")) or "").strip()
    return rc == 127 or out == no_python_sentinel


def render_pinned_token_action_command(
    remote_home: str,
    *,
    uid: int,
    gid: int,
    action: str,
) -> str:
    if action == "prepare":
        body = """import os, stat, sys
home, uid, gid, tok = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
segs = [s for s in home.split("/") if s] + [".gemini", "antigravity-cli"]
fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
try:
    for idx, seg in enumerate(segs):
        nxt = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        os.close(fd)
        fd = nxt
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid not in (0, uid):
            sys.exit(1)
        if (st.st_mode & 0o002) and not (st.st_mode & stat.S_ISVTX):
            sys.exit(1)
        if (st.st_mode & 0o020) and st.st_gid not in (0, gid) and not (st.st_mode & stat.S_ISVTX):
            sys.exit(1)
        if idx == len(segs) - 1 and (st.st_mode & 0o077):
            sys.exit(1)
    try:
        os.unlink(tok, dir_fd=fd)
    except FileNotFoundError:
        pass
    try:
        os.stat(tok, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        sys.exit(1)
finally:
    os.close(fd)"""
    elif action == "custody":
        body = """import os, stat, sys
home, uid, gid, tok = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
segs = [s for s in home.split("/") if s] + [".gemini", "antigravity-cli"]
fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
try:
    for idx, seg in enumerate(segs):
        nxt = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        os.close(fd)
        fd = nxt
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid not in (0, uid):
            sys.exit(1)
        if (st.st_mode & 0o002) and not (st.st_mode & stat.S_ISVTX):
            sys.exit(1)
        if (st.st_mode & 0o020) and st.st_gid not in (0, gid) and not (st.st_mode & stat.S_ISVTX):
            sys.exit(1)
        if idx == len(segs) - 1 and (st.st_mode & 0o077):
            sys.exit(1)
    tfd = os.open(tok, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        tst = os.fstat(tfd)
        if not stat.S_ISREG(tst.st_mode) or tst.st_nlink != 1:
            sys.exit(1)
        os.fchown(tfd, uid, gid)
        os.fchmod(tfd, 0o600)
    finally:
        os.close(tfd)
finally:
    os.close(fd)"""
    elif action == "cleanup":
        body = """import os, stat, sys
home, uid, tok = sys.argv[1], int(sys.argv[2]), sys.argv[4]
segs = [s for s in home.split("/") if s] + [".gemini", "antigravity-cli"]
fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
try:
    for seg in segs:
        try:
            nxt = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        except FileNotFoundError:
            sys.exit(0)
        os.close(fd)
        fd = nxt
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid not in (0, uid):
            sys.exit(1)
    try:
        os.unlink(tok, dir_fd=fd)
    except FileNotFoundError:
        pass
finally:
    os.close(fd)"""
    else:
        raise ValueError(f"unsupported oauth token action: {action!r}")

    return "; ".join(
        [
            root_safe_path_prefix,
            'py=""',
            'if [ -x /opt/ria/bin/python ] && [ "$(stat -L -c \'%u\' /opt/ria/bin/python 2>/dev/null || echo 1)" -eq 0 ]; then py=/opt/ria/bin/python; elif [ -x /usr/bin/python3 ] && [ "$(stat -L -c \'%u\' /usr/bin/python3 2>/dev/null || echo 1)" -eq 0 ]; then py=/usr/bin/python3; elif [ -x /usr/local/bin/python3 ] && [ "$(stat -L -c \'%u\' /usr/local/bin/python3 2>/dev/null || echo 1)" -eq 0 ] && [ "$(stat -c \'%u\' /usr/local/bin 2>/dev/null || echo 1)" -eq 0 ]; then m="$(stat -c \'%a\' /usr/local/bin 2>/dev/null || echo 777)"; case "$m" in *[2367]?|*[2367]) ;; *) py=/usr/local/bin/python3 ;; esac; fi',
            f"if [ -z \"$py\" ]; then printf '%s\\n' {shlex.quote(no_python_sentinel)}; exit 0; fi",
            f'"$py" -I -c {shlex.quote(body)} {shlex.quote(remote_home)} {uid} {gid} {shlex.quote(oauth_token_filename)}',
        ]
    )


def is_zero_return_code(result: object) -> bool:
    return cast(int, read_attr(result, "return_code")) == 0


def split_remote_home_segments(remote_home: str) -> list[str]:
    return [seg for seg in remote_home.split("/") if seg]


def remote_oauth_dir_ancestors(remote_home: str) -> tuple[str, ...]:
    segments = [
        *split_remote_home_segments(remote_home),
        ".gemini",
        "antigravity-cli",
    ]
    ancestors: list[str] = []
    current = ""
    for seg in segments:
        current = f"{current}/{seg}"
        ancestors.append(current)
    return tuple(ancestors)


def render_verify_parent_dirs_shell(remote_home: str, *, uid: int) -> str:
    checks: list[str] = []
    for path in remote_oauth_dir_ancestors(remote_home):
        quoted = shlex.quote(path)
        checks.append(
            f'test -d {quoted} && test ! -L {quoted} && u="$(stat -c \'%u\' {quoted})" && [ "$u" -eq 0 -o "$u" -eq {uid} ]'
        )
    return " && ".join(checks)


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


def has_valid_identity_fields(parts: list[str]) -> bool:
    return len(parts) == identity_field_count


def has_line_break(raw: str) -> bool:
    return "\n" in raw or "\r" in raw


def validate_remote_agent_identity(
    return_code: int, stdout: str
) -> tuple[int, int, str]:
    if return_code != 0:
        raise ValueError("failed to resolve container agent identity for agy OAuth")
    raw = stdout.rstrip("\r\n")
    if has_line_break(raw):
        raise ValueError("failed to resolve container agent identity for agy OAuth")
    parts = raw.split("\t")
    if not has_valid_identity_fields(parts):
        raise ValueError("failed to resolve container agent identity for agy OAuth")
    uid_s, gid_s, remote_home = parts
    if not is_ascii_id_pair(uid_s, gid_s):
        raise ValueError("failed to resolve container agent identity for agy OAuth")
    uid = int(uid_s)
    gid = int(gid_s)
    if is_unsafe_agent_ids(uid, gid):
        raise ValueError(
            f"refusing unsafe container agent identity uid={uid} gid={gid} for agy OAuth"
        )
    if is_unsafe_remote_home(remote_home):
        raise ValueError("refusing unsafe container HOME path for agy OAuth")
    return uid, gid, remote_home


async def acall_attr(
    obj: object,
    name: str,
    *args: object,
    **kwargs: object,
) -> object:
    fn = cast(Callable[..., Awaitable[object]], getattr(obj, name))
    return await fn(*args, **kwargs)


def is_rejected_oauth_provider(agent: object, provider: str | None) -> bool:
    return (
        not bool(read_attr(agent, "skip_model_parsing"))
        and provider not in valid_google_providers
    )


def call_attr(
    obj: object,
    name: str,
    *args: object,
    **kwargs: object,
) -> object:
    fn = cast(Callable[..., object], getattr(obj, name))
    return fn(*args, **kwargs)


def render_clean_agy_env_prefix() -> str:
    return " ".join(("env", *(f"-u {name}" for name in agy_unset_env_names)))


@lru_cache(maxsize=1)
def build_antigravity_oauth_cls() -> type:
    auth_mod = importlib.import_module("harbor.agents.agent_auth_resolution")
    agy_mod = importlib.import_module("harbor.agents.installed.antigravity_cli")
    base_mod = importlib.import_module("harbor.agents.installed.base")

    without_inferred_endpoint = cast(
        Callable[[object], object], read_attr(auth_mod, "without_inferred_endpoint")
    )
    antigravity_base = cast(type, read_attr(agy_mod, "AntigravityCli"))
    with_prompt_template = cast(
        Callable[[object], object], read_attr(base_mod, "with_prompt_template")
    )
    clean_env_prefix = render_clean_agy_env_prefix()

    def agent_name() -> str:
        return "antigravity-cli"

    def check_model_credentials(
        cls: type,
        connection: object,
        *,
        kwargs: object,
        env: object,
        explicit_env: object = None,
    ) -> None:
        _ = (cls, connection, kwargs, env, explicit_env)

    def resolve_model_connection_config(
        cls: type,
        model_name: object,
        resolve_env: object,
        **connection_kwargs: object,
    ) -> object:
        _ = cls
        access = call_attr(
            antigravity_base,
            "resolve_model_connection_config",
            model_name,
            resolve_env,
            **connection_kwargs,
        )
        return without_inferred_endpoint(access)

    async def run_oauth_agent(
        self: object,
        instruction: str,
        environment: object,
        context: object,
    ) -> None:
        _ = context
        model_name = cast(str | None, read_attr(self, "model_name"))
        if not model_name:
            raise ValueError("Model name is required")
        provider, model = cast(
            tuple[str | None, str | None],
            call_attr(
                self,
                "_parse_model_name",
                model_name,
            ),
        )
        if is_rejected_oauth_provider(self, provider):
            raise ValueError(
                f"Antigravity OAuth requires a Google/Gemini model, got {provider!r}"
            )
        token_raw = os.environ.get("RIA_AGY_OAUTH_TOKEN_PATH", "").strip()
        if not token_raw:
            raise ValueError("RIA_AGY_OAUTH_TOKEN_PATH is not set")
        token_path = Path(token_raw)
        logger = read_attr(self, "logger")

        ident = await acall_attr(
            self,
            "exec_as_agent",
            environment,
            command=f'{root_safe_path_prefix}; printf "%s\\t%s\\t%s\\n" "$(id -u)" "$(id -g)" "$HOME"',
        )
        uid, gid, remote_home = validate_remote_agent_identity(
            cast(int, read_attr(ident, "return_code")),
            cast(str | None, read_attr(ident, "stdout")) or "",
        )
        remote_dir = f"{remote_home}/.gemini/antigravity-cli"
        remote_token = f"{remote_dir}/{oauth_token_filename}"
        quoted_dir = shlex.quote(remote_dir)
        quoted_token = shlex.quote(remote_token)
        parent_checks = render_verify_parent_dirs_shell(remote_home, uid=uid)

        mkdir_res = await acall_attr(
            self,
            "exec_as_agent",
            environment,
            command=f"{root_safe_path_prefix}; umask 077 && mkdir -p {quoted_dir} && chmod 700 {quoted_dir}",
        )
        if not is_zero_return_code(mkdir_res):
            raise RuntimeError("failed to prepare container OAuth directory")
        prep_res = await acall_attr(
            self,
            "exec_as_root",
            environment,
            command=render_pinned_token_action_command(
                remote_home,
                uid=uid,
                gid=gid,
                action="prepare",
            ),
        )
        prep_rc = cast(int, read_attr(prep_res, "return_code"))
        if is_no_python_result(prep_res):
            _ = await acall_attr(
                self,
                "exec_as_agent",
                environment,
                command=f"{root_safe_path_prefix}; rm -f -- {quoted_token}",
            )
            prep_res = await acall_attr(
                self,
                "exec_as_root",
                environment,
                command=f"{root_safe_path_prefix}; {parent_checks} && test ! -e {quoted_token} && test ! -L {quoted_token}",
            )
            prep_rc = cast(int, read_attr(prep_res, "return_code"))
        if prep_rc != 0:
            raise RuntimeError(
                "pre-upload OAuth directory custody check failed; refusing to upload OAuth token"
            )
        expected_agy_raw = os.environ.get("RIA_AGY_BINARY_SHA256", "").strip()
        if expected_agy_raw:
            expected_agy = parse_expected_agy_binary_sha256(expected_agy_raw)
            attest_res = await acall_attr(
                self,
                "exec_as_root",
                environment,
                command=render_pre_upload_agy_attest_command(
                    expected_agy, remote_home=remote_home
                ),
            )
            if not is_zero_return_code(attest_res):
                raise RuntimeError(
                    "pre-upload attestation of /usr/local/bin/agy failed; refusing to upload OAuth token"
                )
        agy_bin = "/usr/local/bin/agy" if expected_agy_raw else "$HOME/.local/bin/agy"
        marker_created = False
        try:
            _ = await acall_attr(
                environment,
                "upload_file",
                token_path,
                remote_token,
            )
            custody_res = await acall_attr(
                self,
                "exec_as_root",
                environment,
                command=render_pinned_token_action_command(
                    remote_home,
                    uid=uid,
                    gid=gid,
                    action="custody",
                ),
            )
            custody_rc = cast(int, read_attr(custody_res, "return_code"))
            if is_no_python_result(custody_res):
                custody_res = await acall_attr(
                    self,
                    "exec_as_root",
                    environment,
                    command=f"{root_safe_path_prefix}; {parent_checks} && test -f {quoted_token} && test ! -L {quoted_token} && chown -h {uid}:{gid} {quoted_token} && chmod 600 {quoted_token}",
                )
                custody_rc = cast(int, read_attr(custody_res, "return_code"))
            if custody_rc != 0:
                raise RuntimeError(
                    "post-upload OAuth token custody check failed; aborting agent run"
                )
            forwarded_env = cast(dict[str, str], call_attr(self, "_forwarded_cli_env"))
            env = {
                "GEMINI_CLI_TRUST_WORKSPACE": "true",
                "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
                **forwarded_env,
                "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
            }
            skills_command = cast(
                str | None, call_attr(self, "_build_register_skills_command")
            )
            if skills_command:
                _ = await acall_attr(
                    self,
                    "exec_as_agent",
                    environment,
                    command=skills_command,
                )
            _ = await acall_attr(
                self,
                "exec_as_agent",
                environment,
                command=call_attr(
                    self,
                    "_build_settings_command",
                    model,
                    register_model=False,
                    activate_mcp=False,
                ),
            )
            register_model = False
            if model:
                register_model = True
                try:
                    listing = await acall_attr(
                        self,
                        "exec_as_agent",
                        environment,
                        command=f"{clean_env_prefix} {agy_bin} models </dev/null",
                        env=env,
                        timeout_sec=read_attr(self, "_MODEL_LIST_TIMEOUT_SEC"),
                    )
                    known = call_attr(
                        self,
                        "_parse_known_models",
                        cast(str | None, read_attr(listing, "stdout")) or "",
                    )
                    if known:
                        register_model = not bool(
                            call_attr(
                                self,
                                "_model_is_known",
                                model,
                                known,
                            )
                        )
                except OSError, RuntimeError, ValueError, TimeoutError:
                    _ = call_attr(
                        logger,
                        "debug",
                        "agy models listing failed; registering model",
                    )
            _ = await acall_attr(
                self,
                "exec_as_agent",
                environment,
                command=call_attr(
                    self,
                    "_build_settings_command",
                    model,
                    register_model=register_model,
                ),
            )
            cli_flags = cast(str, call_attr(self, "build_cli_flags"))
            print_timeout = read_attr(self, "_PRINT_TIMEOUT")
            cmd_parts = [
                clean_env_prefix,
                agy_bin,
                "--dangerously-skip-permissions",
                f"--print-timeout {print_timeout}",
                "--output-format stream-json",
                '--add-dir "$PWD"',
            ]
            if model:
                cmd_parts.append(f"--model {shlex.quote(model)}")
            options = read_attr(self, "options")
            reasoning_effort = cast(str | None, read_attr(options, "reasoning_effort"))
            if reasoning_effort:
                cmd_parts.append(f"--effort {shlex.quote(reasoning_effort)}")
            if cli_flags:
                cmd_parts.append(cli_flags)
            cmd_parts.append(f"--prompt={shlex.quote(instruction)}")
            run_cmd = " ".join(cmd_parts)
            stderr_log = read_attr(self, "_STDERR_LOG_FILENAME")
            stream_log = read_attr(self, "_STREAM_LOG_FILENAME")
            stderr_replay = read_attr(self, "_STDERR_REPLAY_BYTES")
            full_cmd = f"""{run_cmd} 2>/logs/agent/{stderr_log} </dev/null | tee /logs/agent/{stream_log}; rc=$?; if [ $rc -ne 0 ]; then tail -c {stderr_replay} /logs/agent/{stderr_log} >&2; fi; exit $rc"""
            try:
                run_marker = read_attr(self, "_RUN_MARKER")
                _ = await acall_attr(
                    self,
                    "exec_as_agent",
                    environment,
                    command=f"touch {run_marker}",
                )
                marker_created = True
            except OSError, RuntimeError, ValueError, TimeoutError:
                _ = call_attr(
                    logger,
                    "debug",
                    "run marker creation failed; collecting unscoped",
                )
            _ = await acall_attr(
                self,
                "exec_as_agent",
                environment,
                command=full_cmd,
                env=env,
            )
        finally:
            try:
                cleanup_res = await acall_attr(
                    self,
                    "exec_as_root",
                    environment,
                    command=render_pinned_token_action_command(
                        remote_home,
                        uid=uid,
                        gid=gid,
                        action="cleanup",
                    ),
                )
                if is_no_python_result(cleanup_res):
                    _ = await acall_attr(
                        self,
                        "exec_as_agent",
                        environment,
                        command=f"{root_safe_path_prefix}; rm -f -- {quoted_token}",
                    )
            except OSError, RuntimeError, ValueError, TimeoutError:
                _ = call_attr(
                    logger,
                    "debug",
                    "oauth token cleanup failed",
                )
            try:
                collect_cmd = call_attr(
                    self,
                    "_build_collect_trajectory_command",
                    scoped=marker_created,
                )
                _ = await acall_attr(
                    self,
                    "exec_as_agent",
                    environment,
                    command=collect_cmd,
                )
            except OSError, RuntimeError, ValueError, TimeoutError:
                _ = call_attr(
                    logger,
                    "debug",
                    "trajectory collection failed",
                )

    return type(
        "AntigravityOAuthCli",
        (antigravity_base,),
        {
            "name": staticmethod(agent_name),
            "check_model_credentials": classmethod(check_model_credentials),
            "resolve_model_connection_config": classmethod(
                resolve_model_connection_config
            ),
            "run": with_prompt_template(run_oauth_agent),
        },
    )


def __getattr__(name: str) -> object:
    if name in oauth_export_names:
        return build_antigravity_oauth_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
