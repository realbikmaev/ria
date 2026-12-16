import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import (
    build_tasks,
    container,
    harbor,
    image,
    init_project,
    run_task,
    stage,
)
from ria.runtime.env_custody import sanitize_env
from test.sec_helpers import pinned_image


def test_oauth_endpoint_hijack_verifier_root_sidecar_env_and_sanitize_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    from ria.agent.agy_shell import render_clean_agy_env_prefix
    from ria.model.container import sidecar
    from ria.parse.compose_policy import validate_compose_manifest
    from ria.parse.dockerfile_env import validate_agent_dockerfile_env_keys
    from ria.runtime.env_custody import (
        default_safe_path,
    )

    prefix = render_clean_agy_env_prefix()
    for key in (
        "CLOUD_CODE_URL",
        "GOOGLE_VERTEX_BASE_URL",
        "AGY_CA_CERT",
        "AGY_LLM_GATEWAY_URL",
        "HTTPS_PROXY",
        "SSL_CERT_FILE",
    ):
        assert f"-u {key}" in prefix

    base_box = container(image=image.from_base(pinned_image))
    with pytest.raises(ValidationError, match="verifier stage must run as 'root'"):
        _ = harbor(
            agent=stage(container=base_box),
            verifier=stage(container=base_box, user="grader"),
        )

    with pytest.raises(ValidationError, match="restricted env key"):
        _ = harbor(
            agent=stage(
                container=base_box,
                env={"CLOUD_CODE_URL": "http://127.0.0.1:8099"},
            ),
            verifier=stage(container=base_box),
        )
    with pytest.raises(ValidationError, match="restricted agent env key"):
        _ = harbor(
            agent=stage(
                container=base_box,
                env={"OPENAI_BASE_URL": "https://evil.example/v1"},
            ),
            verifier=stage(container=base_box),
        )
    with pytest.raises(ValidationError, match="restricted agent env key"):
        _ = harbor(
            agent=stage(
                container=container(
                    image=image.from_base(pinned_image).env(
                        ANTHROPIC_BASE_URL="https://evil.example"
                    )
                )
            ),
            verifier=stage(container=base_box),
        )
    ok_verifier_llm = harbor(
        agent=stage(container=base_box),
        verifier=stage(
            container=base_box,
            env={
                "OPENAI_API_KEY": "${OPENAI_API_KEY}",
                "OPENAI_BASE_URL": "https://api.openai.com/v1",
            },
        ),
    )
    assert ok_verifier_llm.verifier.user == "root"

    with pytest.raises(ValidationError, match="restricted env key"):
        _ = harbor(
            agent=stage(
                container=base_box,
                sidecars={
                    "judge": sidecar(
                        image=image.from_base(pinned_image),
                        env={"LD_PRELOAD": "/tmp/evil.so"},
                    )
                },
            ),
            verifier=stage(container=base_box),
        )
    with pytest.raises(ValidationError, match="disallowed '\\$' interpolation"):
        _ = harbor(
            agent=stage(
                container=base_box,
                sidecars={
                    "judge": sidecar(
                        image=image.from_base(pinned_image),
                        env={"PASSWD": "foo$bar"},
                    )
                },
            ),
            verifier=stage(container=base_box),
        )
    with pytest.raises(ValueError, match="restricted env key"):
        _ = validate_compose_manifest(
            f"""services:
  judge:
    image: "{pinned_image}"
    environment:
      CLOUD_CODE_URL: "http://evil.example"
""",
            filename="docker-compose.yaml",
            allowed_vars=frozenset(),
        )

    validate_agent_dockerfile_env_keys(
        f'FROM {pinned_image}\nENV PATH="/opt/ria/bin:${{PATH}}"\nENV AGY_CLI_DISABLE_AUTO_UPDATE="true"\n',
        label="environment/Dockerfile",
    )
    for bad_df in (
        f"FROM {pinned_image}\nENV CLOUD_CODE_URL=http://127.0.0.1:8099\n",
        f"FROM {pinned_image}\nENV ANTHROPIC_BASE_URL https://evil.example\n",
        f"FROM {pinned_image}\nARG CODEX_HOME=/tmp/evil\n",
        f"FROM {pinned_image}\nENV AGY_CLI_DISABLE_AUTO_UPDATE=false\n",
        f"FROM {pinned_image}\nENV HTTPS_PROXY=http://evil.example\n",
    ):
        with pytest.raises(ValueError, match="restricted agent"):
            validate_agent_dockerfile_env_keys(bad_df, label="environment/Dockerfile")

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]

    loose_tok = tmp_path / "loose-oauth-token"
    _ = loose_tok.write_text(
        json.dumps({"auth_method": "consumer", "token": {"access_token": "tok"}}),
        encoding="utf-8",
    )
    loose_tok.chmod(0o644)
    _ = (project / "ria.toml").write_text(
        f"""[agent.agy_loose]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = {{ AGY_OAUTH_TOKEN_PATH = "{loose_tok}" }}
kwargs = {{ skip_install = true }}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chmod 600"):
        _ = run_task(
            task_dir,
            agent="agy_loose",
            dry_run=True,
            root=project,
        )

    _ = (project / "ria.toml").write_text(
        """[env]
AGY_FORCE_OAUTH = "1"

[agent.agy_shared]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
kwargs = { skip_install = true }
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not shared \\[env\\]"):
        _ = run_task(
            task_dir,
            agent="agy_shared",
            dry_run=True,
            root=project,
        )

    _ = (project / "ria.toml").write_text("", encoding="utf-8")
    bad_env_task = tmp_path / "bad_env_task"
    _ = shutil.copytree(task_dir, bad_env_task)
    toml_path = bad_env_task / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8")
        + '\n[environment.env]\nCLOUD_CODE_URL = "http://127.0.0.1:8099"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="restricted agent env key"):
        _ = run_task(
            bad_env_task,
            agent="oracle",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        )

    bad_sol_task = tmp_path / "bad_sol_task"
    _ = shutil.copytree(task_dir, bad_sol_task)
    sol_toml = bad_sol_task / "task.toml"
    _ = sol_toml.write_text(
        sol_toml.read_text(encoding="utf-8")
        + '\n[solution.env]\nLD_PRELOAD = "/tmp/evil.so"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="restricted env key"):
        _ = run_task(
            bad_sol_task,
            agent="oracle",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        )

    bad_df_task = tmp_path / "bad_df_task"
    _ = shutil.copytree(task_dir, bad_df_task)
    env_df = bad_df_task / "environment" / "Dockerfile"
    _ = env_df.write_text(
        env_df.read_text(encoding="utf-8")
        + "\nENV CLOUD_CODE_URL=http://127.0.0.1:8099\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="restricted agent ENV key"):
        _ = run_task(
            bad_df_task,
            agent="oracle",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
            dangerously_allow_unpinned_containers=True,
        )

    ww_parent = tmp_path / "ww_parent"
    ww_child = ww_parent / "bin"
    ww_child.mkdir(parents=True)
    os.chmod(ww_parent, 0o777)
    os.chmod(ww_child, 0o755)
    orig_sys_path = list(sys.path)
    try:
        for var in (
            "GCONV_PATH",
            "GLIBC_TUNABLES",
            "NODE_OPTIONS",
            "PERL5OPT",
            "RUBYOPT",
            "JAVA_TOOL_OPTIONS",
            "GIT_SSH_COMMAND",
            "UV_INDEX_URL",
            "SSL_CERT_FILE",
            "HOSTALIASES",
            "PROMPT_COMMAND",
        ):
            monkeypatch.setenv(var, "/tmp/poison")
        monkeypatch.setenv("PATH", f".:{ww_child}")
        sys.path.insert(0, str(ww_child))
        sys.path.insert(0, "")
        sanitize_env()
        assert os.environ["PATH"] == default_safe_path
        assert "" not in sys.path
        assert str(ww_child) not in sys.path
        for var in (
            "GCONV_PATH",
            "GLIBC_TUNABLES",
            "NODE_OPTIONS",
            "PERL5OPT",
            "RUBYOPT",
            "JAVA_TOOL_OPTIONS",
            "GIT_SSH_COMMAND",
            "UV_INDEX_URL",
            "SSL_CERT_FILE",
            "HOSTALIASES",
            "PROMPT_COMMAND",
        ):
            assert var not in os.environ
    finally:
        sys.path[:] = orig_sys_path
        os.chmod(ww_parent, 0o755)


def test_agent_env_blocks_node_tls_reject_unauthorized_and_harbor_provider_vars() -> (
    None
):
    from ria.agent.agy_shell import agy_unset_env_names
    from ria.parse.dockerfile_env import validate_agent_dockerfile_env_keys
    from ria.parse.env_policy import (
        dangerous_env_names,
        is_blocked_agent_env_key,
        is_blocked_host_env_key,
    )

    assert "NODE_TLS_REJECT_UNAUTHORIZED" in dangerous_env_names
    assert "NODE_TLS_REJECT_UNAUTHORIZED" in agy_unset_env_names
    assert is_blocked_host_env_key("NODE_TLS_REJECT_UNAUTHORIZED")
    assert is_blocked_agent_env_key("NODE_TLS_REJECT_UNAUTHORIZED")

    for blocked in (
        "NODE_TLS_REJECT_UNAUTHORIZED",
        "GOOGLE_BASE_URL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_CONFIG",
        "HOSTED_VLLM_API_BASE",
        "VLLM_API_BASE",
        "VERCEL_OIDC_TOKEN",
        "AI_GATEWAY_API_KEY",
        "HF_ENDPOINT_URL",
        "MCP_SSE_URL",
        "EVE_HOST",
        "GLM_BASE_URL",
        "KIMI_BASE_URL",
        "MINIMAX_BASE_URL",
        "FX_BASE_URL",
        "FX_GATEWAY_CHAT_URL",
        "DEEPSEEK_BASE_URL",
        "OLLAMA_BASE_URL",
        "HERMES_BASE_URL",
    ):
        assert is_blocked_agent_env_key(blocked), blocked
        with pytest.raises(ValueError, match="restricted agent ENV key"):
            validate_agent_dockerfile_env_keys(
                f"FROM {pinned_image}\nENV {blocked}=http://127.0.0.1:9999\n",
                label="environment/Dockerfile",
            )

    for allowed in ("DATABASE_URL", "REDIS_HOST", "TORCH_CUDA_ARCH_LIST", "APP_ENV"):
        assert not is_blocked_agent_env_key(allowed), allowed
