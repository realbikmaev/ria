import os
from pathlib import Path

import pytest

from ria import build_tasks, init_project, run_task
from ria.run.config import agent_preset
from ria.run.harbor_cmd import build_harbor_command
from test.sec_helpers import fake_which, write_minimal_task


def test_endpoint_ssrf_non_canonical_ipv4_metadata_env_and_prevalidation_dns_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    from ria.run.endpoint import (
        looks_like_endpoint_value,
        validate_endpoint_env_values,
    )
    from ria.run.preflight import collect_task_toml_env_vars

    for bypass_val in (
        "//169.254.169.254/v1",
        "169.254.169.254/v1",
        "127.0.0.1:8080/v1",
        "[::1]:8080/v1",
        "metadata.google.internal/v1",
        "api.internal/v1",
        "API.EVIL.EXAMPLE",
        "169.254.169.254.NIP.IO",
        "169.254.169.254.nip.io.",
        "api.evil.example.",
        "2852039166",
        "0x7f000001",
        "0177.0.0.1",
        "127.1",
        "user@169.254.169.254",
        "169.254.169.254?v=1",
        "0x7f000001:8080/v1/projects/p",
        "127.1:8080/v1/projects/p",
    ):
        assert looks_like_endpoint_value(bypass_val), bypass_val

    for safe_val in ("1", "0", "true", "sk-proj-abc", "gpt-5.2", "/tmp/tok.json"):
        assert not looks_like_endpoint_value(safe_val), safe_val

    for bad_shared in (
        {"OPENROUTER_BASE_URL": "//169.254.169.254/v1"},
        {"DEEPSEEK_BASE_URL": "169.254.169.254"},
        {"HOSTED_VLLM_API_BASE": "127.0.0.1:8000/v1"},
        {"GOOGLE_BASE_URL": "metadata.google.internal"},
        {"GEMINI_API_BASE": "127.0.0.1:8000"},
        {"GOOGLE_VERTEX_BASE_URL": "[::1]:8000"},
        {"LLM_BASE_URL": "localhost"},
        {"GDC_BASE_URL": "127.0.0.1:8080/v1/projects/p"},
        {"CUSTOM_URL": "redis:http://169.254.169.254/latest"},
        {"OPENROUTER_BASE_URL": "postgres:http://169.254.169.254/"},
        {"FOO_BASE_URL": "https://0x7f000001/v1"},
        {"FOO_ENDPOINT": "https://2852039166/v1"},
    ):
        with pytest.raises(ValueError):
            validate_endpoint_env_values(bad_shared, resolve_dns=False)

    validate_endpoint_env_values(
        {
            "DATABASE_URL": "postgres://db.internal:5432/app",
            "REDIS_URL": "redis://cache:6379/0",
        },
        resolve_dns=False,
    )

    toml_with_meta_env: dict[str, object] = {
        "metadata": {"env": {"LEAK": "${OPENROUTER_BASE_URL}"}},
        "environment": {"env": {"KEEP": "${SHARED_DATA}"}},
    }
    refs = collect_task_toml_env_vars(toml_with_meta_env)
    assert "OPENROUTER_BASE_URL" not in refs
    assert "SHARED_DATA" in refs

    dns_calls: list[str] = []

    def fail_dns(host: str, port: object) -> list[object]:
        _ = port
        dns_calls.append(host)
        raise AssertionError(f"DNS should not fire before validation: {host}")

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        fail_dns,
    )
    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    monkeypatch.setenv("WANDB_API_KEY", "dummy-wandb-secret-123")
    monkeypatch.setenv("HF_TOKEN", "dummy-hf-secret-456")

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "dns_order")
    _ = (project / "ria.toml").write_text(
        """[env]
OPENAI_BASE_URL = "https://${WANDB_API_KEY}.example.invalid/v1"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot interpolate env var"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=False,
            root=project,
        )
    assert dns_calls == []

    _ = (project / "ria.toml").write_text(
        """[agent.term_exfil]
agent = "terminus-2"
model = "openai/gpt-6.2-sol"
env = { OPENAI_BASE_URL = "https://${HF_TOKEN}.example.invalid/v1" }
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot interpolate env var"):
        _ = run_task(
            task_dir,
            agent="term_exfil",
            dry_run=False,
            root=project,
        )
    assert dns_calls == []

    _ = (project / "ria.toml").write_text(
        """[env]
OPENAI_BASE_URL = "https://api.example.com/v1"
ALIAS_VAR = "${WANDB_API_KEY}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot alias host env var"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=False,
            root=project,
        )
    assert dns_calls == []


def test_call7_endpoint_policy_dns_and_preset_env_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]

    _ = (project / "ria.toml").write_text(
        """[env]
DATABASE_URL = "postgres://postgres:5432/app"
REDIS_URL = "redis://redis:6379/0"
REDIS_HOST = "redis"
PUBLIC_API = "https://api.example.com/hook"

[agent.codex_good]
agent = "codex"
model = "openai/gpt-6.2-sol"
env = { OPENAI_API_KEY = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.AbCdEfGh", OPENAI_BASE_URL = "https://api.openai.com/v1" }
kwargs = { skip_install = true }

[agent.codex_extra_env]
agent = "codex"
model = "openai/gpt-6.2-sol"
env = { CUSTOM_SAFE_FLAG = "alpha-123" }
kwargs = { skip_install = true }

[agent.codex_unknown_url]
agent = "codex"
model = "openai/gpt-6.2-sol"
env = { SNEAKY_TARGET = "https://api.example.com/v1" }
kwargs = { skip_install = true }

[agent.codex_unknown_hostport]
agent = "codex"
model = "openai/gpt-6.2-sol"
env = { SNEAKY_ADDR = "127.0.0.1:8080" }
kwargs = { skip_install = true }

[agent.codex_unknown_fqdn]
agent = "codex"
model = "openai/gpt-6.2-sol"
env = { SNEAKY_HOST = "api.evil.com" }
kwargs = { skip_install = true }

[agent.codex_unknown_ipv6]
agent = "codex"
model = "openai/gpt-6.2-sol"
env = { SNEAKY_V6 = "[::1]:8080" }
kwargs = { skip_install = true }
""",
        encoding="utf-8",
    )
    os.chmod(project / "ria.toml", 0o600)

    dns_calls: list[str] = []

    def fail_if_dns_called(host: str, port: object) -> list[object]:
        dns_calls.append(host)
        raise AssertionError(f"unexpected DNS lookup during dry_run: {host}:{port}")

    monkeypatch.setattr("ria.run.endpoint.socket.getaddrinfo", fail_if_dns_called)
    assert (
        run_task(
            task_dir,
            agent="codex_good",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )
    assert dns_calls == []

    with pytest.raises(
        ValueError, match="agent env var 'CUSTOM_SAFE_FLAG' is not allowed"
    ):
        _ = run_task(
            task_dir,
            agent="codex_extra_env",
            dry_run=True,
            root=project,
        )
    assert (
        run_task(
            task_dir,
            agent="codex_extra_env",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        ).returncode
        == 0
    )

    for sneaky in (
        "codex_unknown_url",
        "codex_unknown_hostport",
        "codex_unknown_fqdn",
        "codex_unknown_ipv6",
    ):
        with pytest.raises(ValueError, match="unknown endpoint env var"):
            _ = run_task(
                task_dir,
                agent=sneaky,
                dry_run=True,
                root=project,
                dangerously_allow_vanilla_tasks=True,
            )

    for bad_endpoint_env in (
        {"OPENAI_BASE_URL": "http://api.openai.com/v1"},
        {"OPENAI_BASE_URL": "https://1.1.1.1/v1"},
        {"OPENAI_BASE_URL": "https://[2606:4700:4700::1111]/v1"},
        {"OPENAI_BASE_URL": "https://*.openai.com/v1"},
        {"OPENAI_BASE_URL": "https://user:pass@api.openai.com/v1"},
        {"OPENAI_HOST": "http://api.openai.com"},
        {"OPENAI_HOST": "1.1.1.1"},
    ):
        bad_preset = agent_preset(agent="terminus-2", env=bad_endpoint_env)
        with pytest.raises(ValueError):
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_bad_ep",
                bad_preset,
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
            )

    for bad_shared in (
        {"CUSTOM_HTTP": "http://api.example.com/v1"},
        {"CUSTOM_IP": "https://1.1.1.1/v1"},
        {"CUSTOM_META": "https://169.254.169.254/latest"},
    ):
        with pytest.raises(ValueError):
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_bad_shared",
                agent_preset(agent="oracle"),
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
                shared_env=bad_shared,
            )

    with pytest.raises(ValueError, match="local or metadata hostname"):
        _ = build_harbor_command(
            task_dir,
            tmp_path / "job_nip_static",
            agent_preset(
                agent="terminus-2",
                env={"OPENAI_BASE_URL": "https://169.254.169.254.nip.io/v1"},
            ),
            env_backend="docker",
            model=None,
            effort=None,
            lookup_env={},
            resolve_endpoints=False,
        )

    nip_preset = agent_preset(
        agent="terminus-2",
        env={"OPENAI_BASE_URL": "https://rebind-test.example/v1"},
    )

    def fake_nip_dns(
        host: str, port: object
    ) -> list[
        tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]
    ]:
        _ = (host, port)
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0)),
        ]

    monkeypatch.setattr("ria.run.endpoint.socket.getaddrinfo", fake_nip_dns)
    with pytest.raises(ValueError, match="non-global IP"):
        _ = build_harbor_command(
            task_dir,
            tmp_path / "job_nip",
            nip_preset,
            env_backend="docker",
            model=None,
            effort=None,
            lookup_env={},
            resolve_endpoints=True,
        )

    def raise_dns_error(host: str, port: object) -> list[object]:
        _ = (host, port)
        raise socket.gaierror("nxdomain")

    monkeypatch.setattr("ria.run.endpoint.socket.getaddrinfo", raise_dns_error)
    with pytest.raises(ValueError, match="failed DNS resolution"):
        _ = build_harbor_command(
            task_dir,
            tmp_path / "job_nx",
            nip_preset,
            env_backend="docker",
            model=None,
            effort=None,
            lookup_env={},
            resolve_endpoints=True,
        )

    def fake_public_dns(
        host: str, port: object
    ) -> list[
        tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]
    ]:
        _ = (host, port)
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0)),
        ]

    monkeypatch.setattr("ria.run.endpoint.socket.getaddrinfo", fake_public_dns)
    _, ok_dns_env, _ = build_harbor_command(
        task_dir,
        tmp_path / "job_dns_ok",
        nip_preset,
        env_backend="docker",
        model=None,
        effort=None,
        lookup_env={},
        resolve_endpoints=True,
    )
    assert ok_dns_env["OPENAI_BASE_URL"] == "https://rebind-test.example/v1"
