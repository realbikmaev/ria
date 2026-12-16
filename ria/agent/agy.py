import importlib
import os
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol, cast

from .agy_shell import (
    no_python_sentinel,
    oauth_token_filename,
    parse_expected_agy_binary_sha256,
    render_clean_agy_env_prefix,
    render_pinned_token_action_command,
    render_pre_upload_agy_attest_command,
    render_verify_parent_dirs_shell,
    root_safe_path_prefix,
    validate_remote_agent_identity,
)

valid_google_providers = frozenset({None, "google", "gemini"})
oauth_export_names = frozenset({"AntigravityOAuthCli", "antigravity_oauth_cli"})


class exec_result(Protocol):
    return_code: int
    stdout: str | None


class harbor_env(Protocol):
    async def upload_file(
        self,
        src: Path,
        dst: str,
    ) -> object: ...


class agy_logger(Protocol):
    def debug(self, msg: str) -> object: ...


class agy_options(Protocol):
    reasoning_effort: str | None


class agy_agent(Protocol):
    model_name: str | None
    skip_model_parsing: bool
    logger: agy_logger
    options: agy_options

    def build_cli_flags(self) -> str: ...

    async def exec_as_agent(
        self,
        environment: harbor_env,
        *,
        command: str,
        env: dict[str, str] | None = None,
        timeout_sec: object = None,
    ) -> exec_result: ...

    async def exec_as_root(
        self,
        environment: harbor_env,
        *,
        command: str,
    ) -> exec_result: ...


@dataclass(frozen=True, slots=True)
class oauth_target:
    uid: int
    gid: int
    remote_home: str
    remote_token: str
    parent_checks: str


def call_attr(
    obj: object,
    name: str,
    *args: object,
    **kwargs: object,
) -> object:
    fn = cast(Callable[..., object], getattr(obj, name))
    return fn(*args, **kwargs)


def is_no_python_result(result: exec_result) -> bool:
    return (
        result.return_code == 127 or (result.stdout or "").strip() == no_python_sentinel
    )


async def cleanup_oauth_and_collect(
    agent: agy_agent,
    environment: harbor_env,
    target: oauth_target,
    *,
    marker_created: bool,
) -> None:
    try:
        cleanup_cmd = render_pinned_token_action_command(
            target.remote_home,
            uid=target.uid,
            gid=target.gid,
            action="cleanup",
        )
        cleanup_res = await agent.exec_as_root(environment, command=cleanup_cmd)
        if is_no_python_result(cleanup_res):
            _ = await agent.exec_as_agent(
                environment,
                command=f"{root_safe_path_prefix}; rm -f -- {shlex.quote(target.remote_token)}",
            )
    except OSError, RuntimeError, ValueError, TimeoutError:
        _ = agent.logger.debug("oauth token cleanup failed")
    try:
        collect_cmd = cast(
            str,
            call_attr(
                agent,
                "_build_collect_trajectory_command",
                scoped=marker_created,
            ),
        )
        _ = await agent.exec_as_agent(environment, command=collect_cmd)
    except OSError, RuntimeError, ValueError, TimeoutError:
        _ = agent.logger.debug("trajectory collection failed")


def read_attr(obj: object, name: str) -> object:
    return cast(object, getattr(obj, name))


def build_agy_run_command(
    agent: agy_agent,
    *,
    clean_env_prefix: str,
    agy_bin: str,
    model: str | None,
    instruction: str,
) -> str:
    cli_flags = agent.build_cli_flags()
    print_timeout = read_attr(agent, "_PRINT_TIMEOUT")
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
    if agent.options.reasoning_effort:
        cmd_parts.append(f"--effort {shlex.quote(agent.options.reasoning_effort)}")
    if cli_flags:
        cmd_parts.append(cli_flags)
    cmd_parts.append(f"--prompt={shlex.quote(instruction)}")
    run_cmd = " ".join(cmd_parts)
    stderr_log = read_attr(agent, "_STDERR_LOG_FILENAME")
    stream_log = read_attr(agent, "_STREAM_LOG_FILENAME")
    stderr_replay = read_attr(agent, "_STDERR_REPLAY_BYTES")
    return f"""{run_cmd} 2>/logs/agent/{stderr_log} </dev/null | tee /logs/agent/{stream_log}; rc=$?; if [ $rc -ne 0 ]; then tail -c {stderr_replay} /logs/agent/{stderr_log} >&2; fi; exit $rc"""


async def should_register_model(
    agent: agy_agent,
    environment: harbor_env,
    *,
    clean_env_prefix: str,
    agy_bin: str,
    model: str | None,
    env: dict[str, str],
) -> bool:
    if not model:
        return False
    try:
        listing = await agent.exec_as_agent(
            environment,
            command=f"{clean_env_prefix} {agy_bin} models </dev/null",
            env=env,
            timeout_sec=read_attr(agent, "_MODEL_LIST_TIMEOUT_SEC"),
        )
        known = call_attr(
            agent,
            "_parse_known_models",
            listing.stdout or "",
        )
        if known:
            return not bool(
                call_attr(
                    agent,
                    "_model_is_known",
                    model,
                    known,
                )
            )
    except OSError, RuntimeError, ValueError, TimeoutError:
        _ = agent.logger.debug("agy models listing failed; registering model")
    return True


async def verify_uploaded_oauth_custody(
    agent: agy_agent,
    environment: harbor_env,
    target: oauth_target,
) -> None:
    quoted_token = shlex.quote(target.remote_token)
    custody_cmd = render_pinned_token_action_command(
        target.remote_home,
        uid=target.uid,
        gid=target.gid,
        action="custody",
    )
    custody_res = await agent.exec_as_root(environment, command=custody_cmd)
    if is_no_python_result(custody_res):
        fallback = f"{root_safe_path_prefix}; {target.parent_checks}; test -f {quoted_token}; test ! -L {quoted_token}; test \"$(stat -c '%h' {quoted_token})\" -eq 1; chown -h {target.uid}:{target.gid} {quoted_token}; chmod 600 {quoted_token}"
        custody_res = await agent.exec_as_root(environment, command=fallback)
    if custody_res.return_code != 0:
        raise RuntimeError(
            "post-upload OAuth token custody check failed; aborting agent run"
        )


async def prepare_and_attest_container_oauth(
    agent: agy_agent,
    environment: harbor_env,
    *,
    uid: int,
    gid: int,
    remote_home: str,
) -> tuple[oauth_target, str]:
    remote_dir = f"{remote_home}/.gemini/antigravity-cli"
    remote_token = f"{remote_dir}/{oauth_token_filename}"
    quoted_dir, quoted_token = shlex.quote(remote_dir), shlex.quote(remote_token)
    parent_checks = render_verify_parent_dirs_shell(
        remote_home,
        uid=uid,
        gid=gid,
    )
    mkdir_res = await agent.exec_as_agent(
        environment,
        command=f"{root_safe_path_prefix}; umask 077 && mkdir -p {quoted_dir} && chmod 700 {quoted_dir}",
    )
    if mkdir_res.return_code != 0:
        raise RuntimeError("failed to prepare container OAuth directory")
    prep_cmd = render_pinned_token_action_command(
        remote_home,
        uid=uid,
        gid=gid,
        action="prepare",
    )
    prep_res = await agent.exec_as_root(environment, command=prep_cmd)
    if is_no_python_result(prep_res):
        _ = await agent.exec_as_agent(
            environment, command=f"{root_safe_path_prefix}; rm -f -- {quoted_token}"
        )
        fallback = f"{root_safe_path_prefix}; {parent_checks}; test ! -e {quoted_token}; test ! -L {quoted_token}"
        prep_res = await agent.exec_as_root(environment, command=fallback)
    if prep_res.return_code != 0:
        raise RuntimeError(
            "pre-upload OAuth directory custody check failed; refusing to upload OAuth token"
        )
    expected_agy_raw = os.environ.get("RIA_AGY_BINARY_SHA256", "").strip()
    if expected_agy_raw:
        expected_agy = parse_expected_agy_binary_sha256(expected_agy_raw)
        attest_cmd = render_pre_upload_agy_attest_command(
            expected_agy, remote_home=remote_home
        )
        attest_res = await agent.exec_as_root(environment, command=attest_cmd)
        if attest_res.return_code != 0:
            raise RuntimeError(
                "pre-upload attestation of /usr/local/bin/agy failed; refusing to upload OAuth token"
            )
    agy_bin = "/usr/local/bin/agy" if expected_agy_raw else "$HOME/.local/bin/agy"
    target = oauth_target(
        uid,
        gid,
        remote_home,
        remote_token,
        parent_checks,
    )
    return target, agy_bin


def is_rejected_oauth_provider(agent: agy_agent, provider: str | None) -> bool:
    return not agent.skip_model_parsing and provider not in valid_google_providers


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
        self: agy_agent,
        instruction: str,
        environment: harbor_env,
        context: object,
    ) -> None:
        _ = context
        if not self.model_name:
            raise ValueError("Model name is required")
        provider, model = cast(
            tuple[str | None, str | None],
            call_attr(
                self,
                "_parse_model_name",
                self.model_name,
            ),
        )
        if is_rejected_oauth_provider(self, provider):
            raise ValueError(
                f"Antigravity OAuth requires a Google/Gemini model, got {provider!r}"
            )
        token_raw = os.environ.get("RIA_AGY_OAUTH_TOKEN_PATH", "").strip()
        if not token_raw:
            raise ValueError("RIA_AGY_OAUTH_TOKEN_PATH is not set")
        ident = await self.exec_as_agent(
            environment,
            command=f'{root_safe_path_prefix}; printf "%s\\t%s\\t%s\\n" "$(id -u)" "$(id -g)" "$HOME"',
        )
        uid, gid, remote_home = validate_remote_agent_identity(
            ident.return_code, ident.stdout or ""
        )
        target, agy_bin = await prepare_and_attest_container_oauth(
            self,
            environment,
            uid=uid,
            gid=gid,
            remote_home=remote_home,
        )
        marker_created = False
        try:
            _ = await environment.upload_file(Path(token_raw), target.remote_token)
            await verify_uploaded_oauth_custody(
                self,
                environment,
                target,
            )
            env = {
                "GEMINI_CLI_TRUST_WORKSPACE": "true",
                "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
                **cast(dict[str, str], call_attr(self, "_forwarded_cli_env")),
                "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
            }
            skills_cmd = cast(
                str | None, call_attr(self, "_build_register_skills_command")
            )
            if skills_cmd:
                _ = await self.exec_as_agent(environment, command=skills_cmd)
            init_settings = cast(
                str,
                call_attr(
                    self,
                    "_build_settings_command",
                    model,
                    register_model=False,
                    activate_mcp=False,
                ),
            )
            _ = await self.exec_as_agent(environment, command=init_settings)
            register_model = await should_register_model(
                self,
                environment,
                clean_env_prefix=clean_env_prefix,
                agy_bin=agy_bin,
                model=model,
                env=env,
            )
            final_settings = cast(
                str,
                call_attr(
                    self,
                    "_build_settings_command",
                    model,
                    register_model=register_model,
                ),
            )
            _ = await self.exec_as_agent(environment, command=final_settings)
            full_cmd = build_agy_run_command(
                self,
                clean_env_prefix=clean_env_prefix,
                agy_bin=agy_bin,
                model=model,
                instruction=instruction,
            )
            try:
                run_marker = read_attr(self, "_RUN_MARKER")
                _ = await self.exec_as_agent(environment, command=f"touch {run_marker}")
                marker_created = True
            except OSError, RuntimeError, ValueError, TimeoutError:
                _ = self.logger.debug("run marker creation failed; collecting unscoped")
            _ = await self.exec_as_agent(
                environment,
                command=full_cmd,
                env=env,
            )
        finally:
            await cleanup_oauth_and_collect(
                self,
                environment,
                target,
                marker_created=marker_created,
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
