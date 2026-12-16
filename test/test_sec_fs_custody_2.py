import json
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import override

import pytest

from ria import build_tasks, init_project, run_task
from ria.core.dotenv import parse_dotenv
from ria.policy.loader import resolve_task_class, verified_package_root_for
from ria.run.config import (
    find_project_root,
    is_trusted_config_dir,
    is_trusted_config_file,
    load_config,
    load_dotenv_map,
)
from ria.run.outcome import run_harbor_with_optional_log
from test.sec_helpers import fake_which, pinned_image, write_minimal_task


def test_posix_acl_mask_rejected_on_linux_and_dotenv_shell_compound_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno as errno_mod

    import ria.core.trust as fs_mod
    from ria.core.dotenv import (
        parse_dotenv_entries,
    )
    from ria.core.trust import has_unsafe_write_mode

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


def test_host_fs_custody_private_job_dir_pinned_config_and_symlink_task_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ria.run.config as run_mod
    from ria.run.outcome import ensure_private_job_dir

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
    os.chmod(p1 / ".env", 0o600)
    _ = (p2 / ".env").write_text("SHARED_TOK=PROJ2_SPLICED_SECRET\n", encoding="utf-8")
    os.chmod(p2 / ".env", 0o600)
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

    monkeypatch.setattr("ria.run.execute.load_config_from_fd", swap_after_config)
    monkeypatch.setattr("ria.run.harbor_cmd.shutil.which", fake_which)
    monkeypatch.setattr("ria.run.execute.subprocess.run", fake_run_splice)
    _ = run_task(
        task_dir,
        agent="oracle",
        dry_run=False,
        root=p1,
    )
    assert seen_env.get("SHARED_TOK") == "PROJ1_REAL"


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
        mp.setattr("ria.core.trust.is_user_private_group", fake_non_upg)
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

        mp.setattr("ria.core.trust.is_user_private_group", fake_upg)
        os.chmod(cfg_path, 0o664)
        assert is_trusted_config_dir(proj)
        assert is_trusted_config_file(cfg_path)
        assert load_config(proj).env == {"SAFE_ALIAS": "${HF_TOKEN}"}
        with pytest.raises(ValueError, match="chmod 600"):
            _ = load_dotenv_map(dotenv_path)
        os.chmod(dotenv_path, 0o600)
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

    import ria.policy.loader as codegen_mod
    from ria.core.json_toml import load_json_object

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
