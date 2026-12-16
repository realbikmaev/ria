import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import (
    build_tasks,
    container,
    image,
    init_project,
    run_task,
    setup_config,
    stage,
)
from ria.policy.bundle import render_verifier_test_sh
from ria.run.config import agent_preset
from ria.run.env_expand import expand_env
from ria.run.harbor_cmd import build_harbor_command
from test.sec_helpers import fake_which, pinned_image, write_minimal_task


def test_p0_endpoint_secret_redaction_stage_env_parity_and_shell_sidecar_scrub(
    tmp_path: Path,
) -> None:
    task_dir = write_minimal_task(tmp_path / "p0_proj", "nvfp4")
    secret_tok = "sk-secret-endpoint-sentinel-8888"
    for leaky_url in (
        f"http://user:{secret_tok}@api.openai.com/v1",
        f"https://10.0.0.1/v1?key={secret_tok}",
        f"https://api.openai.com/v1?key={secret_tok} bad",
    ):
        bad_preset = agent_preset(
            agent="terminus-2", env={"OPENAI_BASE_URL": leaky_url}
        )
        with pytest.raises(ValueError) as exc_info:
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_ep",
                bad_preset,
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
            )
        assert secret_tok not in str(exc_info.value)

    base = image.from_base(pinned_image)
    box = container(image=base)
    with pytest.raises(ValidationError, match="restricted env key"):
        _ = stage(container=box, env={"AWS_REGION": "us-east-1"})
    with pytest.raises(ValidationError, match="restricted env key"):
        _ = stage(container=container(image=base, env={"GITHUB_TOKEN": "x"}))

    model_info_proj = init_project("sdpa", into=tmp_path)
    _ = (model_info_proj / "ria.toml").write_text(
        """[agent.term_mi]
agent = "terminus-2"
model = "openai/gpt-6.2-sol"
kwargs = { model_info = "x" }
""",
        encoding="utf-8",
    )
    built = build_tasks(
        str(model_info_proj / "sdpa" / "task.py"),
        into=model_info_proj / "tasks",
        lint=False,
    )
    with pytest.raises(ValidationError, match="not allowed for 'terminus-2'"):
        _ = run_task(
            built.written[0],
            agent="term_mi",
            dry_run=True,
            root=model_info_proj,
        )

    test_sh = render_verifier_test_sh(
        ria_bin="/opt/ria/bin/ria",
        task_spec="/ria/src/sdpa/task.py:sdpa",
        task_id="nvfp4",
        agent_workdir="/home/agent",
        verifier_workdir="/home/agent",
    )
    assert "ria_blocked_sidecar=/sidecar" in test_sh
    assert "BASH_ENV" in test_sh and "PYTHON" in test_sh


def test_call4_cwd_root_discovery_blocked_env_sources_and_collisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cyclopts import UnknownOptionError

    from ria.ria import ria

    with pytest.raises(UnknownOptionError):
        _ = ria.parse_args(["run", "t", "-r", "."], exit_on_error=False)
    with pytest.raises(UnknownOptionError):
        _ = ria.parse_args(["test", "t", "-r", "."], exit_on_error=False)

    supplier = tmp_path / "supplier"
    supplier.mkdir()
    _ = (supplier / "ria.toml").write_text(
        """[env]
LAUNDER = "${AWS_SECRET_ACCESS_KEY}"

[agent.supplier_preset]
agent = "codex"
""",
        encoding="utf-8",
    )
    supplier_task = write_minimal_task(supplier, "nvfp4")
    unrelated = tmp_path / "unrelated_cwd"
    unrelated.mkdir()

    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-secret")
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk-stripe")
    monkeypatch.chdir(unrelated)

    res = run_task(
        supplier_task,
        agent="oracle",
        dry_run=True,
    )
    assert res.returncode == 0
    assert res.env_keys == ()
    assert res.job_dir.parent == unrelated.resolve() / "job"

    with pytest.raises(ValueError, match="--root DIR"):
        _ = run_task(
            supplier_task,
            agent="supplier_preset",
            dry_run=True,
        )

    with pytest.raises(
        ValueError, match="restricted host variable.*AWS_SECRET_ACCESS_KEY"
    ):
        _ = run_task(
            supplier_task,
            agent="oracle",
            dry_run=True,
            root=supplier,
        )

    monkeypatch.chdir(supplier_task)
    with pytest.raises(ValueError, match="refusing to run from inside task directory"):
        _ = run_task(
            supplier_task,
            agent="oracle",
            dry_run=True,
        )

    outer = tmp_path / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    _ = (outer / "ria.toml").write_text("[env]\n", encoding="utf-8")
    _ = (inner / "ria.toml").write_text("[env]\n", encoding="utf-8")
    os.chmod(inner, 0o777)
    monkeypatch.chdir(inner)
    with pytest.raises(ValueError, match="untrusted ancestor config refused"):
        _ = run_task(
            supplier_task,
            agent="oracle",
            dry_run=True,
        )

    monkeypatch.chdir(unrelated)
    for bad_root in (supplier_task, unrelated):
        with pytest.raises(ValueError):
            _ = run_task(
                supplier_task,
                agent="oracle",
                dry_run=True,
                root=bad_root,
            )
    sym_root = tmp_path / "sym_root"
    os.symlink(outer, sym_root)
    with pytest.raises(ValueError, match="cannot be a symlink"):
        _ = run_task(
            supplier_task,
            agent="oracle",
            dry_run=True,
            root=sym_root,
        )

    for bad_src in (
        "AWS_SECRET_ACCESS_KEY",
        "CLOUDFLARE_API_TOKEN",
        "STRIPE_SECRET_KEY",
        "TURSO_AUTH_TOKEN",
        "SOPS_AGE_KEY",
        "VAULT_TOKEN",
        "TELEGRAM_BOT_TOKEN",
    ):
        with pytest.raises(ValueError, match="restricted host variable"):
            _ = expand_env({"ALIAS": f"${{{bad_src}}}"}, {bad_src: "secret"})

    for bad_tmpl in ("${HF_TOKEN:-fallback}", "$HF_TOKEN", "${A:-${B}}", "bad$"):
        with pytest.raises(ValueError, match="unsupported env interpolation syntax"):
            _ = expand_env({"OUT": bad_tmpl}, {"HF_TOKEN": "tok"})

    _ = (outer / "ria.toml").write_text(
        """[env]
OPENAI_API_KEY = "from-shared"

[agent.collide]
agent = "terminus-2"
env = { OPENAI_API_KEY = "from-preset" }
""",
        encoding="utf-8",
    )
    os.chmod(outer / "ria.toml", 0o600)
    with pytest.raises(ValueError, match="conflicting environment variable"):
        _ = run_task(
            supplier_task,
            agent="collide",
            dry_run=True,
            root=outer,
        )

    _ = (outer / "ria.toml").write_text(
        """[env]
TZ = "UTC"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TZ", "UTC")
    with pytest.raises(ValueError, match="conflicting environment variable"):
        _ = run_task(
            supplier_task,
            agent="oracle",
            dry_run=True,
            root=outer,
        )


def test_allowed_hosts_dns_multistep_verifier_env_and_modal_root_agent_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    for reflection_host in (
        "169.254.169.254.nip.io",
        "*.169.254.169.254.nip.io",
        "127.0.0.1.sslip.io",
        "api.xip.io",
        "localtest.me",
        "*.lvh.me",
        "sub.vcap.me",
    ):
        with pytest.raises(ValidationError):
            _ = setup_config(hosts=[reflection_host])

    project = init_project("sdpa", into=tmp_path)
    dns_task = write_minimal_task(project, "dns_check")
    toml_p = dns_task / "task.toml"
    _ = toml_p.write_text(
        toml_p.read_text(encoding="utf-8").replace(
            'network_mode = "no-network"\nworkdir = "/home/agent"',
            'network_mode = "allowlist"\nallowed_hosts = ["meta-test.example"]\nworkdir = "/home/agent"',
            1,
        ),
        encoding="utf-8",
    )

    def fake_imds_dns(
        host: str, port: object
    ) -> list[
        tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]
    ]:
        _ = (host, port)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0))]

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        fake_imds_dns,
    )
    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    with pytest.raises(ValueError, match="non-global IP"):
        _ = run_task(
            dns_task,
            agent="oracle",
            dry_run=False,
        )

    preset_imds = agent_preset(agent="oracle", allow_hosts=("meta-preset.example",))
    with pytest.raises(ValueError, match="non-global IP"):
        _ = build_harbor_command(
            dns_task,
            tmp_path / "job_preset_imds",
            preset_imds,
            env_backend="docker",
            model=None,
            effort=None,
            lookup_env={},
            resolve_endpoints=True,
        )

    def fake_nxdomain(host: str, port: object) -> list[object]:
        _ = (host, port)
        raise socket.gaierror("nxdomain")

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        fake_nxdomain,
    )
    wildcard_preset = agent_preset(
        agent="oracle", allow_hosts=("*.googleapis.example",)
    )
    cmd_wc, _, _ = build_harbor_command(
        dns_task,
        tmp_path / "job_wc_ok",
        wildcard_preset,
        env_backend="docker",
        model=None,
        effort=None,
        lookup_env={},
        resolve_endpoints=True,
    )
    assert "--allow-agent-host" in cmd_wc

    ms_task = write_minimal_task(project, "ms_shared_step")
    ms_toml = ms_task / "task.toml"
    _ = ms_toml.write_text(
        ms_toml.read_text(encoding="utf-8")
        + """
[verifier.env]
JUDGE_SECRET = "${JUDGE_KEY}"

[[steps]]
[steps.verifier]
environment_mode = "shared"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not 'separate'"):
        _ = run_task(
            ms_task,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )

    no_agent_task = write_minimal_task(project, "modal_no_agent")
    na_toml = no_agent_task / "task.toml"
    na_text = na_toml.read_text(encoding="utf-8")
    _ = na_toml.write_text(
        na_text.replace(
            '[agent]\nuser = "agent"\ntimeout_sec = 600.0\nnetwork_mode = "no-network"\n',
            "",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="required \\[agent\\] table"):
        _ = run_task(
            no_agent_task,
            agent="oracle",
            env="modal",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )

    no_user_task = write_minimal_task(project, "modal_no_user")
    nu_toml = no_user_task / "task.toml"
    _ = nu_toml.write_text(
        nu_toml.read_text(encoding="utf-8").replace('user = "agent"\n', ""),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="agent\\.user is required on -e modal"):
        _ = run_task(
            no_user_task,
            agent="oracle",
            env="modal",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )
