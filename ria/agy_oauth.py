import importlib
import os
import shlex
from collections.abc import Awaitable, Callable
from pathlib import Path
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
)

cached_oauth_cls: dict[str, type] = {}


def read_attr(obj: object, name: str) -> object:
    return cast(object, getattr(obj, name))


def call_attr(obj: object, name: str, *args: object, **kwargs: object) -> object:
    fn = cast(Callable[..., object], getattr(obj, name))
    return fn(*args, **kwargs)


async def acall_attr(obj: object, name: str, *args: object, **kwargs: object) -> object:
    fn = cast(Callable[..., Awaitable[object]], getattr(obj, name))
    return await fn(*args, **kwargs)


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
        if (
            not sep
            or not colon
            or arch not in {"x86_64", "aarch64"}
            or libc not in {"glibc", "musl"}
            or len(sha) != 64
            or any(ch not in "0123456789abcdef" for ch in sha)
        ):
            raise ValueError(f"invalid RIA_AGY_BINARY_SHA256 entry: {cleaned!r}")
        parsed[(arch, libc)] = sha
    return parsed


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
            "set -eu",
            "test -f /usr/local/bin/agy && test ! -L /usr/local/bin/agy",
            "st=\"$(stat -c '%u %g %a %h' /usr/local/bin/agy)\"",
            "set -- $st",
            'test "$1" -eq 0 && test "$2" -eq 0 && test "$3" = "755" && test "$4" -eq 1',
            f'test -L {quoted_home}/.local/bin/agy && test "$(readlink {quoted_home}/.local/bin/agy)" = "/usr/local/bin/agy"',
            'arch="$(uname -m)"; if [ -e /lib/ld-musl-x86_64.so.1 ] || [ -e /lib/ld-musl-aarch64.so.1 ] || (ldd --version 2>&1 || true) | grep -qi musl; then libc=musl; else libc=glibc; fi',
            f'case "${{arch}}:${{libc}}" in {cases} *) echo "unsupported target: ${{arch}}:${{libc}}" >&2; exit 1 ;; esac',
            "printf '%s  %s\\n' \"$sha\" /usr/local/bin/agy | sha256sum -c -",
        ]
    )


def build_antigravity_oauth_cls() -> type:
    existing = cached_oauth_cls.get("cls")
    if existing is not None:
        return existing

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
            call_attr(self, "_parse_model_name", model_name),
        )
        if not bool(read_attr(self, "skip_model_parsing")) and provider not in (
            None,
            "google",
            "gemini",
        ):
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
            command='printf "%s\\t%s\\t%s\\n" "$(id -u)" "$(id -g)" "$HOME"',
        )
        parts = (
            (cast(str | None, read_attr(ident, "stdout")) or "").strip().split("\t", 2)
        )
        if (
            len(parts) != 3
            or not (parts[0].isascii() and parts[0].isdigit())
            or not (parts[1].isascii() and parts[1].isdigit())
            or not parts[2].startswith("/")
        ):
            raise ValueError("failed to resolve container agent identity for agy OAuth")
        uid_s, gid_s, remote_home = parts
        remote_dir = f"{remote_home.rstrip('/')}/.gemini/antigravity-cli"
        remote_token = f"{remote_dir}/antigravity-oauth-token"
        quoted_dir = shlex.quote(remote_dir)
        quoted_token = shlex.quote(remote_token)

        _ = await acall_attr(
            self,
            "exec_as_agent",
            environment,
            command=f"umask 077 && mkdir -p {quoted_dir} && chmod 700 {quoted_dir}",
        )
        _ = await acall_attr(
            self, "exec_as_root", environment, command=f"rm -f {quoted_token}"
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
            if cast(int, read_attr(attest_res, "return_code")) != 0:
                raise RuntimeError(
                    "pre-upload attestation of /usr/local/bin/agy failed; refusing to upload OAuth token"
                )
        marker_created = False
        try:
            _ = await acall_attr(environment, "upload_file", token_path, remote_token)
            _ = await acall_attr(
                self,
                "exec_as_root",
                environment,
                command=f"test -f {quoted_token} && test ! -L {quoted_token} && chown -h {uid_s}:{gid_s} {quoted_token} && chmod 600 {quoted_token}",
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
                    self, "exec_as_agent", environment, command=skills_command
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
                        command=f"{clean_env_prefix} $HOME/.local/bin/agy models </dev/null",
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
                            call_attr(self, "_model_is_known", model, known)
                        )
                except (OSError, RuntimeError, ValueError, TimeoutError):
                    _ = call_attr(
                        logger, "debug", "agy models listing failed; registering model"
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
                "$HOME/.local/bin/agy",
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
                    self, "exec_as_agent", environment, command=f"touch {run_marker}"
                )
                marker_created = True
            except (OSError, RuntimeError, ValueError, TimeoutError):
                _ = call_attr(
                    logger, "debug", "run marker creation failed; collecting unscoped"
                )
            _ = await acall_attr(
                self, "exec_as_agent", environment, command=full_cmd, env=env
            )
        finally:
            try:
                collect_cmd = call_attr(
                    self, "_build_collect_trajectory_command", scoped=marker_created
                )
                _ = await acall_attr(
                    self, "exec_as_agent", environment, command=collect_cmd
                )
            except (OSError, RuntimeError, ValueError, TimeoutError):
                _ = call_attr(logger, "debug", "trajectory collection failed")
            try:
                _ = await acall_attr(
                    self, "exec_as_root", environment, command=f"rm -f {quoted_token}"
                )
            except (OSError, RuntimeError, ValueError, TimeoutError):
                _ = call_attr(logger, "debug", "oauth token cleanup failed")

    oauth_cls = type(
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
    cached_oauth_cls["cls"] = oauth_cls
    return oauth_cls


def __getattr__(name: str) -> object:
    if name in {"AntigravityOAuthCli", "antigravity_oauth_cli"}:
        return build_antigravity_oauth_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
