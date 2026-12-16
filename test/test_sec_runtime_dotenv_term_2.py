import os
import types
from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import (
    build_tasks,
    container,
    image,
    init_project,
    phase,
    run_task,
    stage_qa_task,
)
from ria.build.render_docker import stage_image_steps
from ria.core.dotenv import is_env_secret_filename, parse_dotenv
from ria.parse.network import validate_allowed_host
from ria.parse.stage_rules import validate_extra_toml
from ria.qa.mirror import mirror_task_without_secrets
from ria.qa.tree_copy import copy_task_tree_safe
from ria.runtime.setup import resolve_non_root_uid_gid
from test.sec_helpers import pinned_image


def test_neon_runtime_modal_user_wipe_chown_extra_toml_submissions_and_user_layer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pwd

    import ria.runtime.env_custody as env_custody_mod
    import ria.runtime.setup as setup_mod
    import ria.runtime.wipe as wipe_mod
    from ria.build.render_docker import render_non_root_user_layer
    from ria.build.runtime_bundle import render_runtime_installer
    from ria.model.harbor import submission
    from ria.parse.stage_rules import (
        validate_agent_user,
        validate_stage_user,
    )
    from ria.policy.invariants import (
        validate_modal_agent_user,
        validate_modal_verifier_user,
    )
    from ria.runtime.env_custody import assert_ria_runtime_custody
    from ria.runtime.setup import (
        chown_tree,
        wait_for_sidecar_ports,
    )
    from ria.runtime.staging import stage_one_submission
    from ria.runtime.wipe import (
        agent_wipe_task_id,
        wipe_agent_bundle,
    )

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
        env_custody_mod,
        "default_marker_dir",
        fake_ria,
    )
    monkeypatch.setattr(
        wipe_mod,
        "default_marker_dir",
        fake_ria,
    )
    monkeypatch.setattr(
        setup_mod,
        "default_marker_dir",
        fake_ria,
    )
    monkeypatch.setattr(
        env_custody_mod,
        "is_expected_root_uid",
        accept_root_uid,
    )
    monkeypatch.setattr(
        wipe_mod,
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
