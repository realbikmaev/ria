import json
import os
import subprocess
from pathlib import Path

from ria import harbor
from ria.parse.agent_lock import (
    agent_name,
    antigravity_binary_sha256,
    format_baked_agent_spec,
    render_agent_binary_attestation_script,
)
from ria.policy.bundle import render_agent_setup_command, render_verifier_test_sh

pinned_digest = "a" * 64


pinned_image = f"nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}"


valid_commit = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


def should_create_agy_symlink(
    target_agent: agent_name,
    forged_home_file: str | None,
) -> bool:
    return target_agent is agent_name.antigravity_cli and forged_home_file is None


def write_minimal_task(
    root: Path,
    task_id: str = "nvfp4",
    *,
    with_verifier_context: bool = False,
    include_baked_agents: bool = True,
) -> Path:
    task_dir = root / "tasks" / task_id
    task_spec = "/ria/src/sdpa/task.py:sdpa"
    setup_cmd = render_agent_setup_command(
        ria_bin="/opt/ria/bin/ria",
        task_spec=task_spec,
        task_id=task_id,
    )
    test_sh = render_verifier_test_sh(
        ria_bin="/opt/ria/bin/ria",
        task_spec=task_spec,
        task_id=task_id,
        agent_workdir="/home/agent",
        verifier_workdir="/verifier",
    )
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    (task_dir / "environment" / "ria" / "runtime").mkdir(parents=True, exist_ok=True)
    (task_dir / "environment" / "ria" / "src" / "sdpa").mkdir(
        parents=True, exist_ok=True
    )
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    _ = (task_dir / "instruction.md").write_text("implement nvfp4\n", encoding="utf-8")
    baked_block = (
        f"\n[metadata.ria]\nagents = {json.dumps([format_baked_agent_spec(item) for item in agent_name])}\n"
        if include_baked_agents
        else ""
    )
    _ = (task_dir / "task.toml").write_text(
        f"""schema_version = "1.4"

[metadata]
task_id = "{task_id}"
{baked_block}
[environment]
network_mode = "no-network"
workdir = "/home/agent"

[environment.healthcheck]
command = {json.dumps(setup_cmd)}
timeout_sec = 60.0
retries = 1

[agent]
user = "agent"
timeout_sec = 600.0
network_mode = "no-network"

[verifier]
environment_mode = "separate"
user = "root"
timeout_sec = 120.0
network_mode = "no-network"

[verifier.environment]
network_mode = "no-network"
workdir = "/verifier"
""",
        encoding="utf-8",
    )
    _ = (task_dir / "environment" / "Dockerfile").write_text(
        f"FROM {pinned_image}\n",
        encoding="utf-8",
    )
    _ = (task_dir / "environment" / "ria" / f"{task_id}.json").write_text(
        "{}\n", encoding="utf-8"
    )
    _ = (task_dir / "environment" / "ria" / "runtime" / "install.py").write_text(
        "pass\n", encoding="utf-8"
    )
    _ = (task_dir / "environment" / "ria" / "src" / "sdpa" / "task.py").write_text(
        "class sdpa:\n    pass\n", encoding="utf-8"
    )
    test_sh_path = task_dir / "tests" / "test.sh"
    _ = test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o700)
    if with_verifier_context:
        (task_dir / "tests" / "ria" / "runtime").mkdir(parents=True, exist_ok=True)
        (task_dir / "tests" / "ria" / "src" / "sdpa").mkdir(parents=True, exist_ok=True)
        _ = (task_dir / "tests" / "Dockerfile").write_text(
            f"FROM {pinned_image}\n", encoding="utf-8"
        )
        _ = (task_dir / "tests" / "ria" / f"{task_id}.json").write_text(
            "{}\n", encoding="utf-8"
        )
        _ = (task_dir / "tests" / "ria" / "runtime" / "install.py").write_text(
            "pass\n", encoding="utf-8"
        )
        _ = (task_dir / "tests" / "ria" / "src" / "sdpa" / "task.py").write_text(
            "class sdpa:\n    pass\n", encoding="utf-8"
        )
    _ = (task_dir / "solution" / "solve.sh").write_text(
        "#!/usr/bin/env bash\necho ok\n",
        encoding="utf-8",
    )
    return task_dir


def fake_which(name: str, *, path: str | None = None) -> str:
    _ = (name, path)
    return "/bin/sh"


def structured_submission_paths(spec: harbor) -> list[str]:
    return [sub.path for sub in spec.submissions if not isinstance(sub, str)]


def run_pre_upload_agy_shell_harness(
    tmp_path: Path,
    *,
    bin_stat_meta: str = "0 0 755 1",
    forged_local_agy: bool = False,
) -> subprocess.CompletedProcess[str]:
    import shlex

    from ria.agent.agy_shell import render_pre_upload_agy_attest_command

    root = tmp_path / "agy_root"
    fake_bin = root / "usr" / "local" / "bin"
    fake_home = root / "home" / "agent"
    local_bin = fake_home / ".local" / "bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    local_bin.mkdir(parents=True, exist_ok=True)
    target_bin = fake_bin / "agy"
    _ = target_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    target_bin.chmod(0o755)
    if forged_local_agy:
        _ = (local_bin / "agy").write_text("#!/bin/sh\necho pwn\n", encoding="utf-8")
    else:
        os.symlink(target_bin, local_bin / "agy")

    cmd = render_pre_upload_agy_attest_command(
        antigravity_binary_sha256,
        remote_home=str(fake_home),
    )
    cmd = cmd.replace("/usr/local/bin/agy", str(target_bin))
    preamble = f"""stat() {{
  printf '%s\\n' {shlex.quote(bin_stat_meta)}
}}
uname() {{
  printf 'x86_64\\n'
}}
sha256sum() {{
  cat >/dev/null
  return 0
}}
"""
    return subprocess.run(
        ["/bin/sh", "-ec", preamble + cmd],
        capture_output=True,
        text=True,
        check=False,
    )


def run_attest_shell_harness(
    tmp_path: Path,
    *,
    target_agent: agent_name,
    bin_name: str,
    bin_stat_meta: str = "0 0 755 1",
    agent_uid: int = 1000,
    agent_gid: int = 1000,
    forged_home_file: str | None = None,
    shadow_bin_in_path: bool = False,
) -> subprocess.CompletedProcess[str]:
    import shlex

    root = tmp_path / "fake_root"
    fake_usr = root / "usr"
    fake_usr_local = fake_usr / "local"
    fake_bin = fake_usr_local / "bin"
    fake_shadow = root / "opt" / "shadow"
    fake_ria_bin = root / "opt" / "ria" / "bin" / "ria"
    fake_home = root / "home" / "agent"
    for directory in (fake_bin, fake_shadow, fake_ria_bin.parent, fake_home):
        directory.mkdir(parents=True, exist_ok=True)
    target_bin = fake_bin / bin_name
    _ = target_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    target_bin.chmod(0o755)
    _ = fake_ria_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_ria_bin.chmod(0o755)
    if should_create_agy_symlink(target_agent, forged_home_file):
        local_bin = fake_home / ".local" / "bin"
        local_bin.mkdir(parents=True, exist_ok=True)
        os.symlink(target_bin, local_bin / "agy")
    if forged_home_file is not None:
        forged_path = fake_home / forged_home_file
        forged_path.parent.mkdir(parents=True, exist_ok=True)
        _ = forged_path.write_text("#!/bin/sh\necho pwn\n", encoding="utf-8")
        forged_path.chmod(0o755)
    if shadow_bin_in_path:
        shadow_path = fake_shadow / bin_name
        _ = shadow_path.write_text("#!/bin/sh\necho pwn\n", encoding="utf-8")
        shadow_path.chmod(0o755)

    script = render_agent_binary_attestation_script(
        target_agent,
        agent_user="agent",
        hc_ria_bin=str(fake_ria_bin),
    )
    script = script.replace("/usr/local/bin", str(fake_bin))
    script = script.replace(
        "check_root_dir /usr/local\n",
        f"check_root_dir {fake_usr_local}\n",
    )
    script = script.replace("check_root_dir /usr\n", f"check_root_dir {fake_usr}\n")
    preamble = f"""stat() {{
  if [ "$1" = "-L" ]; then shift; fi
  fmt="$2"
  target="$3"
  if [ "$fmt" = "%u %g %a %h" ]; then
    if [ "$target" = {shlex.quote(str(target_bin))} ]; then
      printf '%s\\n' {shlex.quote(bin_stat_meta)}
    else
      printf '0 0 755 1\\n'
    fi
  elif [ "$fmt" = "%u %a" ]; then
    printf '0 755\\n'
  else
    printf '0\\n'
  fi
}}
getent() {{
  printf 'agent:x:{agent_uid}:{agent_gid}::{fake_home}:/bin/sh\\n'
}}
id() {{
  printf '{agent_gid}\\n'
}}
uname() {{
  printf 'x86_64\\n'
}}
sha256sum() {{
  cat >/dev/null
  return 0
}}
export PATH={shlex.quote(f"{fake_shadow}:{fake_bin}:/usr/bin:/bin")}
"""
    return subprocess.run(
        ["/bin/sh", "-ec", preamble + script],
        capture_output=True,
        text=True,
        check=False,
    )


def commands_for_role(events: list[tuple[str, str]], role_name: str) -> list[str]:
    return [cmd for role, cmd in events if role == role_name]
