import shutil
from pathlib import Path

import pytest

from ria import init_project, run_task
from ria.parse.agent_lock import (
    agent_name,
    antigravity_binary_sha256,
    codex_binary_sha256,
    parse_baked_agent_specs,
)
from ria.run.config import agent_preset
from test.sec_helpers import (
    pinned_image,
    run_attest_shell_harness,
    run_pre_upload_agy_shell_harness,
    write_minimal_task,
)


def test_baked_cli_attestation_metadata_skip_install_and_path_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ria.agent.agy_shell import (
        parse_expected_agy_binary_sha256,
        render_pre_upload_agy_attest_command,
    )
    from ria.core.json_toml import load_task_toml
    from ria.parse.dockerfile_env import validate_agent_dockerfile_env_keys
    from ria.run.harbor_cmd import append_agent_attestation_to_dockerfile

    project = init_project("sdpa", into=tmp_path)
    no_meta_task = write_minimal_task(
        project,
        "no_meta",
        include_baked_agents=False,
    )
    baked_task = write_minimal_task(
        project,
        "with_meta",
        include_baked_agents=True,
    )

    fake_home = tmp_path / "home_attest"
    tok = fake_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    tok.parent.mkdir(parents=True)
    _ = tok.write_text(
        '{"auth_method": "consumer", "token": {"refresh_token": "dummy-refresh"}}\n',
        encoding="utf-8",
    )
    tok.chmod(0o600)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("EXPERIENTIAL_LABS_TOKEN", "dummy-exp-token")

    for preset_name in ("claude", "codex", "agy", "deepseek"):
        with pytest.raises(
            ValueError, match="requires baked \\[metadata.ria\\].agents"
        ):
            _ = run_task(
                no_meta_task,
                agent=preset_name,
                dry_run=True,
                root=project,
            )

    _ = (project / "ria.toml").write_text(
        """[agent.cc_noskip]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"

[agent.cx_noskip]
agent = "codex"
model = "openai/gpt-6.2-sol"
""",
        encoding="utf-8",
    )
    for preset_name in ("cc_noskip", "cx_noskip"):
        with pytest.raises(ValueError, match="skip_install"):
            _ = run_task(
                baked_task,
                agent=preset_name,
                dry_run=True,
                root=project,
            )

    with pytest.raises(ValueError, match="invalid metadata.ria.agents"):
        _ = parse_baked_agent_specs(["evil-agent@1.0.0"])
    with pytest.raises(ValueError, match="duplicate agent"):
        _ = parse_baked_agent_specs(["codex@0.172.0", "codex@0.172.0"])
    with pytest.raises(ValueError, match="cannot declare a version"):
        _ = parse_baked_agent_specs(["terminus-2@1.0.0"])
    with pytest.raises(ValueError, match="must pin a version"):
        _ = parse_baked_agent_specs(["codex"])

    validate_agent_dockerfile_env_keys(
        f'FROM {pinned_image}\nENV PATH="/opt/ria/bin:/usr/local/cuda/bin:${{PATH}}"\nARG PATH\n',
        label="environment/Dockerfile",
    )
    for bad_path in (
        'ENV PATH="/tmp/shadow:${PATH}"',
        'ENV PATH=".:/usr/local/bin"',
        'ENV PATH=":/usr/local/bin"',
        'ENV PATH="/home/agent/bin:${PATH}"',
        'ENV PATH="/opt/../tmp/evil:${PATH}"',
    ):
        with pytest.raises(ValueError, match="PATH"):
            validate_agent_dockerfile_env_keys(
                f"FROM {pinned_image}\n{bad_path}\n",
                label="environment/Dockerfile",
            )

    orig_df = (baked_task / "environment" / "Dockerfile").read_text(encoding="utf-8")
    staged_copy = tmp_path / "staged_attest"
    _ = shutil.copytree(baked_task, staged_copy)
    append_agent_attestation_to_dockerfile(
        staged_copy,
        task_toml=load_task_toml(staged_copy),
        preset=agent_preset(
            agent="codex",
            model="openai/gpt-6.2-sol",
            kwargs={"skip_install": True},
        ),
    )
    updated_df = (staged_copy / "environment" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert 'USER root\nRUN ["/bin/sh", "-ec",' in updated_df
    assert codex_binary_sha256["x86_64"] in updated_df
    assert ".nvm/nvm.sh" in updated_df
    assert (baked_task / "environment" / "Dockerfile").read_text(
        encoding="utf-8"
    ) == orig_df

    raw_map = ",".join(
        f"{arch}:{libc}={sha}"
        for (arch, libc), sha in antigravity_binary_sha256.items()
    )
    parsed_map = parse_expected_agy_binary_sha256(raw_map)
    assert parsed_map == antigravity_binary_sha256
    pre_cmd = render_pre_upload_agy_attest_command(
        parsed_map, remote_home="/home/agent"
    )
    assert antigravity_binary_sha256[("x86_64", "glibc")] in pre_cmd
    assert "/home/agent/.local/bin/agy" in pre_cmd


def test_attestation_scripts_enforce_set_e_on_every_check(tmp_path: Path) -> None:
    clean_agy = run_attest_shell_harness(
        tmp_path / "clean_agy",
        target_agent=agent_name.antigravity_cli,
        bin_name="agy",
    )
    assert clean_agy.returncode == 0, clean_agy.stderr

    forged_agy = run_attest_shell_harness(
        tmp_path / "forged_agy",
        target_agent=agent_name.antigravity_cli,
        bin_name="agy",
        forged_home_file=".local/bin/agy",
    )
    assert forged_agy.returncode != 0

    forged_claude = run_attest_shell_harness(
        tmp_path / "forged_claude",
        target_agent=agent_name.claude_code,
        bin_name="claude",
        forged_home_file=".local/bin/claude",
    )
    assert forged_claude.returncode != 0

    forged_nvm = run_attest_shell_harness(
        tmp_path / "forged_nvm",
        target_agent=agent_name.codex,
        bin_name="codex",
        forged_home_file=".nvm/nvm.sh",
    )
    assert forged_nvm.returncode != 0

    world_writable_bin = run_attest_shell_harness(
        tmp_path / "ww_bin",
        target_agent=agent_name.antigravity_cli,
        bin_name="agy",
        bin_stat_meta="0 0 777 1",
    )
    assert world_writable_bin.returncode != 0

    agent_owned_bin = run_attest_shell_harness(
        tmp_path / "owned_bin",
        target_agent=agent_name.antigravity_cli,
        bin_name="agy",
        bin_stat_meta="1000 0 755 1",
    )
    assert agent_owned_bin.returncode != 0

    uid_zero_agent = run_attest_shell_harness(
        tmp_path / "uid0_agent",
        target_agent=agent_name.claude_code,
        bin_name="claude",
        agent_uid=0,
    )
    assert uid_zero_agent.returncode != 0

    path_shadow = run_attest_shell_harness(
        tmp_path / "path_shadow",
        target_agent=agent_name.claude_code,
        bin_name="claude",
        shadow_bin_in_path=True,
    )
    assert path_shadow.returncode != 0

    clean_pre_upload = run_pre_upload_agy_shell_harness(tmp_path / "pre_clean")
    assert clean_pre_upload.returncode == 0, clean_pre_upload.stderr

    forged_pre_upload = run_pre_upload_agy_shell_harness(
        tmp_path / "pre_forged",
        forged_local_agy=True,
    )
    assert forged_pre_upload.returncode != 0

    ww_pre_upload = run_pre_upload_agy_shell_harness(
        tmp_path / "pre_ww",
        bin_stat_meta="0 0 777 1",
    )
    assert ww_pre_upload.returncode != 0

    owned_pre_upload = run_pre_upload_agy_shell_harness(
        tmp_path / "pre_owned",
        bin_stat_meta="1000 0 755 1",
    )
    assert owned_pre_upload.returncode != 0
