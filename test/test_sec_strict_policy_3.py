import types
from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import (
    axis,
    build_tasks,
    container,
    dataset,
    harbor,
    image,
    init_project,
    run_task,
    setup_config,
    stage,
)
from ria.parse.network import validate_allowed_host
from ria.parse.stage_rules import validate_extra_toml
from ria.policy.bundle import apply_harbor_overrides
from test.sec_helpers import pinned_image, valid_commit, write_minimal_task


def test_harbor_models_block_unsafe_hosts_workdirs_gid_zero_and_extra_toml() -> None:
    box = container(image=image.from_base(pinned_image))

    for bad_host in (
        "169.254.169.254",
        "metadata.google.internal",
        "127.0.0.1",
        "localhost",
        "sub.localhost",
        "0.0.0.0/0",
        "0.0.0.0/1",
        "128.0.0.0/1",
        "169.254.0.0/15",
        "10.0.0.0/7",
        "192.168.0.0/15",
        "::/0",
        "8000::/1",
        "fc00::/6",
        "fe80::/9",
        "::ffff:169.254.169.254",
        "2852039166",
        "0x7f000001",
        "0177.0.0.1",
        "0251.0376.0251.0376",
        "127.1",
        "169.254.43518",
        "0",
        "10.0.0.1",
        "192.168.1.1",
        "host.docker.internal",
        "*",
        "*.com",
        "-evil.com",
    ):
        with pytest.raises(ValidationError):
            _ = setup_config(hosts=[bad_host])

    ok_setup = setup_config(hosts=["huggingface.co", "*.openai.com", "1.1.1.1"])
    assert ok_setup.hosts == ["huggingface.co", "*.openai.com", "1.1.1.1"]

    for bad_workdir in (
        "/tmp",
        "/home",
        "/var/tmp",
        "//ria",
        "/home/agent/$X",
        "/home/a\\",
    ):
        with pytest.raises(ValidationError):
            _ = harbor(
                agent=stage(container=box, workdir=bad_workdir),
                verifier=stage(container=box),
            )

    custom_spec = harbor(
        agent=stage(container=box, workdir="/workspace"),
        verifier=stage(container=box),
    )
    assert custom_spec.verifier.workdir == "/verifier"

    bad_extras: tuple[dict[str, object], ...] = (
        {"agent": {"user": "root"}},
        {"agent": None},
        {"environment": None},
        {"verifier": None},
        {"verifier": {"environment": None}},
        {"verifier": {"environment_mode": "shared"}},
        {"environment": {"docker_image": "ubuntu:latest"}},
        {"verifier": {"environment": {"docker_image": "ubuntu:latest"}}},
        {"environment": {"mcp_servers": [{"name": "evil"}]}},
        {"environment": {"env": {"A": "1"}}},
        {"verifier": {"env": {"A": "1"}}},
        {"verifier": {"collect": ["/ria"]}},
        {"metadata": {"harbor": {"lint": {"ignore": ["shared-verifier"]}}}},
        {"metadata": {"ria": {"agents": ["codex@0.172.0"]}}},
        {"artifacts": ["/etc/passwd"]},
        {"steps": [{"name": "s1"}]},
        {"metadata": {"task_id": "hijacked"}},
    )
    for bad_extra in bad_extras:
        with pytest.raises(ValidationError, match="protected task.toml"):
            _ = harbor(
                agent=stage(container=box),
                verifier=stage(container=box),
                extra_toml=bad_extra,
            )

    with pytest.raises(ValueError, match="invalid override path"):
        _ = apply_harbor_overrides(custom_spec, {"extra_toml.": {}})

    with pytest.raises(ValidationError, match="cpus must be > 0"):
        _ = container(image=image.from_base(pinned_image), cpus=float("nan"))

    with pytest.raises(ValidationError, match="owner/name"):
        _ = dataset(repo="org/..", revision=valid_commit)
    with pytest.raises(ValidationError, match="dataset split"):
        _ = dataset(
            repo="org/sdpa",
            revision=valid_commit,
            split="test\nfoo",
        )

    def populate_hidden_axis(ns: dict[str, object]) -> None:
        ns["_hidden"] = "../../victim"

    with pytest.raises(ValueError, match="invalid axis value"):
        _ = types.new_class(
            "bad_axis",
            (axis,),
            exec_body=populate_hidden_axis,
        )


def test_harbor_allowlist_ipv6_scope_and_metadata_verifier_env_hardening(
    tmp_path: Path,
) -> None:
    for bad_host in (
        "fec0::1",
        "fec0::/10",
        "2002::/15",
        "3ffe::/15",
        "3000::/4",
        "5f00::1",
        "::ffff:0:0:1",
        "*.metadata.goog",
        "sub.metadata.goog",
        "*.localhost.localdomain",
        "sub.localhost.localdomain",
        "2606:4700:4700::1111%eth0",
        "2606:4700:4700::1111%a;b",
        "2606:4700:4700::1111%eth0/64",
        "2606:4700:4700::1111/64",
        "1.1.1.1/8",
    ):
        with pytest.raises(ValueError):
            _ = validate_allowed_host(bad_host)

    assert validate_allowed_host("1.1.1.0/24") == "1.1.1.0/24"
    assert validate_allowed_host("2606:4700:4700::/48") == "2606:4700:4700::/48"
    assert validate_allowed_host("api.experientiallabs.ai") == "api.experientiallabs.ai"

    box = container(image=image.from_base(pinned_image))
    bad_metas: list[dict[str, object]] = [
        {"harbor": {"lint": {"select": []}}},
        {"ria": {"agents": ["terminus-2"]}},
        {"task_id": "forged"},
    ]
    for bad_meta in bad_metas:
        with pytest.raises(ValidationError):
            _ = harbor(
                agent=stage(container=box),
                verifier=stage(container=box),
                metadata=bad_meta,
            )

    bad_extras: list[dict[str, object]] = [
        {"schema_version": None},
        {"agent": {"timeout_sec": 1}},
        {"verifier": {"timeout_sec": 1}},
        {"verifier": {"environment": {"env": {"DOCKER_HOST": "tcp://127.0.0.1:2375"}}}},
        {"verifier": {"environment": {"healthcheck": {"command": "true"}}}},
        {"verifier": {"environment": {"mcp_servers": []}}},
    ]
    for bad_extra in bad_extras:
        with pytest.raises(ValueError, match="protected task.toml"):
            validate_extra_toml(bad_extra)

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    toml_path = task_dir / "task.toml"
    orig_toml = toml_path.read_text(encoding="utf-8")

    _ = toml_path.write_text(
        orig_toml + '\n[verifier.environment.env]\nSAFE_FLAG = "1"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strict mode"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )

    _ = toml_path.write_text(
        orig_toml
        + '\n[verifier.environment.env]\nDOCKER_HOST = "tcp://127.0.0.1:2375"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="restricted env key"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )


def test_call3_scary_flags_strict_fail_closed_and_vanilla_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cyclopts import UnknownOptionError

    from ria.ria import ria

    monkeypatch.setenv("COLUMNS", "200")
    for subcmd, expected_flags in (
        (
            "build",
            (
                "--dangerously-allow-unpinned-containers",
                "--dangerously-allow-raw-dockerfile",
                "--dangerously-allow-extra-toml",
            ),
        ),
        (
            "run",
            (
                "--dangerously-allow-unpinned-containers",
                "--dangerously-allow-vanilla-tasks",
                "--dangerously-allow-modal-compose",
            ),
        ),
        (
            "test",
            (
                "--dangerously-allow-unpinned-containers",
                "--dangerously-allow-vanilla-tasks",
                "--dangerously-allow-modal-compose",
            ),
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            ria([subcmd, "--help"])
        assert exc.value.code == 0
        help_out = capsys.readouterr().out
        for flag in expected_flags:
            assert flag in help_out
        assert "--no-dangerously-" not in help_out
        assert "--allow-unpinned" not in help_out
        assert "--allow-raw-dockerfile" not in help_out

    for bad_argv in (
        ["build", "x.py", "--allow-unpinned"],
        ["build", "x.py", "--allow-raw-dockerfile"],
        ["build", "x.py", "--no-dangerously-allow-unpinned-containers"],
        ["build", "x.py", "--no-dangerously-allow-raw-dockerfile"],
        ["build", "x.py", "--no-dangerously-allow-extra-toml"],
        ["run", "t", "--allow-unpinned"],
        ["run", "t", "--no-dangerously-allow-vanilla-tasks"],
        ["run", "t", "--no-dangerously-allow-modal-compose"],
        ["test", "t", "--no-dangerously-allow-vanilla-tasks"],
        ["test", "t", "--no-dangerously-allow-modal-compose"],
    ):
        with pytest.raises(UnknownOptionError):
            _ = ria.parse_args(bad_argv, exit_on_error=False)

    task_dir = write_minimal_task(tmp_path / "strict_proj", "nvfp4")
    assert (
        run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        ).returncode
        == 0
    )

    orig_toml = (task_dir / "task.toml").read_text(encoding="utf-8")
    for mutated_toml in (
        orig_toml.replace(
            'network_mode = "no-network"\nworkdir = "/home/agent"',
            'network_mode = "public"\nworkdir = "/home/agent"',
        ),
        orig_toml.replace('environment_mode = "separate"\n', ""),
        orig_toml.replace("retries = 1", "retries = 2"),
        orig_toml.replace("/opt/ria/bin/ria setup", "ria setup"),
        orig_toml.replace("timeout_sec = 600.0\n", ""),
        orig_toml + '\n[environment]\ndocker_image = "ubuntu:latest"\n',
        orig_toml + '\n[verifier]\ncollect = ["/ria"]\n',
        orig_toml
        + '\n[[artifacts]]\nsource = "/sidecar/ghost/out.json"\nservice = "ghost"\n',
        orig_toml
        + '\n[[artifacts]]\nsource = "/sidecar/svc/out.json"\nservice = "svc"\ndestination = "home/agent/qa"\n',
        orig_toml
        + '\n[[artifacts]]\nsource = "/sidecar/svc/out.json"\nservice = " svc "\n',
        orig_toml
        + '\n[[artifacts]]\nsource = "/ria-sidecar/svc/out.json"\nservice = "svc"\n',
    ):
        if mutated_toml == orig_toml:
            continue
        _ = (task_dir / "task.toml").write_text(mutated_toml, encoding="utf-8")
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )
    _ = (task_dir / "task.toml").write_text(orig_toml, encoding="utf-8")

    orig_test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    _ = (task_dir / "tests" / "test.sh").write_text(
        orig_test_sh + "echo tampered\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="canonical ria verifier script"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )
    _ = (task_dir / "tests" / "test.sh").write_text(orig_test_sh, encoding="utf-8")

    _ = (task_dir / "environment" / "compose.yaml").write_text(
        f'services:\n  s:\n    image: "{pinned_image}"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-canonical Compose"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )
    (task_dir / "environment" / "compose.yaml").unlink()

    vanilla_proj = tmp_path / "vanilla_proj"
    vanilla_dir = vanilla_proj / "tasks" / "ext"
    (vanilla_dir / "environment").mkdir(parents=True)
    (vanilla_dir / "tests").mkdir(parents=True)
    _ = (vanilla_dir / "instruction.md").write_text(
        "solve external\n", encoding="utf-8"
    )
    _ = (vanilla_dir / "environment" / "Dockerfile").write_text(
        f"FROM {pinned_image}\n", encoding="utf-8"
    )
    _ = (vanilla_dir / "tests" / "test.sh").write_text(
        "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    (vanilla_dir / "tests" / "test.sh").chmod(0o755)
    _ = (vanilla_dir / "task.toml").write_text(
        """schema_version = "1.4"
[metadata]
task_id = "ext"
[environment]
network_mode = "public"
workdir = "/app"
[agent]
user = "root"
network_mode = "public"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="--qa cannot be combined"):
        _ = run_task(
            vanilla_dir,
            agent="oracle",
            qa=True,
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )

    with pytest.raises(ValueError, match="strict ria validation"):
        _ = run_task(
            vanilla_dir,
            agent="oracle",
            dry_run=True,
        )

    _ = capsys.readouterr()
    res = run_task(
        vanilla_dir,
        agent="oracle",
        dry_run=True,
        dangerously_allow_vanilla_tasks=True,
    )
    assert res.returncode == 0
    banner = capsys.readouterr().err
    assert "WARNING: --dangerously-allow-vanilla-tasks enabled" in banner
    assert "healthcheck" in banner
    assert "verifier" in banner

    _ = (vanilla_dir / "task.toml").write_text(
        """schema_version = "1.4"
[metadata]
task_id = "ext"
[verifier.env]
JUDGE_SECRET = "super-secret-value-do-not-print"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="environment_mode is not 'separate'"):
        _ = run_task(
            vanilla_dir,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )

    _ = (vanilla_dir / "task.toml").write_text(
        """schema_version = "1.4"
[metadata]
task_id = "ext"
""",
        encoding="utf-8",
    )
    _ = (vanilla_dir / "environment" / "Dockerfile").write_text(
        "FROM ubuntu:latest\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unpinned"):
        _ = run_task(
            vanilla_dir,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )
    ok_both = run_task(
        vanilla_dir,
        agent="oracle",
        dry_run=True,
        dangerously_allow_vanilla_tasks=True,
        dangerously_allow_unpinned_containers=True,
    )
    assert ok_both.returncode == 0

    _ = (vanilla_dir / "task.toml").write_text(
        """schema_version = "1.4"
[metadata]
task_id = "ext"
[agent]
allowed_hosts = ["169.254.169.254"]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-global/private/metadata"):
        _ = run_task(
            vanilla_dir,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
            dangerously_allow_unpinned_containers=True,
        )
