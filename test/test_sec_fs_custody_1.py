import os
import subprocess
import sys
import types
from collections.abc import Mapping
from pathlib import Path

import pytest

from ria import build_tasks, image, init_project, stage_qa_task
from ria.build.emit import run_harbor_lint
from ria.build.render_docker import stage_image_steps
from ria.build.source_stage import copy_optional_solve_script, copy_venv_files
from ria.core.file_io import write_executable
from ria.policy.loader import resolve_task_class, verified_package_root_for
from test.sec_helpers import fake_which, pinned_image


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
        mp.setattr("ria.core.trust.is_user_private_group", fake_non_upg)
        with pytest.raises(ValueError, match="untrusted ancestor"):
            _ = verified_package_root_for(grp_pkg.resolve(), expected_uid=uid)

        mp.setattr("ria.core.trust.is_user_private_group", fake_upg)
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
        mp.setattr("ria.core.trust.pwd.getpwuid", fake_pwuid)
        mp.setattr("ria.core.trust.grp.getgrgid", fake_upg_grgid)
        mp.setattr("ria.core.trust.pwd.getpwall", fake_pwall_solo)
        mp.setattr("ria.core.trust.grp.getgrall", fake_grall_solo)
        assert (
            verified_package_root_for(upg_pkg.resolve(), expected_uid=uid)
            == upg_pkg.resolve()
        )

        mp.setattr("ria.core.trust.pwd.getpwall", fake_pwall_peer)
        with pytest.raises(ValueError, match="untrusted task package"):
            _ = verified_package_root_for(upg_pkg.resolve(), expected_uid=uid)

        mp.setattr("ria.core.trust.pwd.getpwall", fake_pwall_solo)
        mp.setattr("ria.core.trust.grp.getgrgid", fake_shared_grgid)
        mp.setattr("ria.core.trust.grp.getgrall", fake_grall_shared)
        with pytest.raises(ValueError, match="untrusted task package"):
            _ = verified_package_root_for(upg_pkg.resolve(), expected_uid=uid)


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
        env: Mapping[str, str] | None = None,
        stdin: object = None,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = (env, stdin, capture_output, text, check)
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

    monkeypatch.setattr("ria.build.emit.shutil.which", fake_which)
    monkeypatch.setattr("ria.build.emit.subprocess.run", fake_lint_run)
    run_harbor_lint([prod_dir])
    assert seen_stop_files == [(True, 0o600)]
    assert str(prod_dir.resolve()) not in seen_lint_args
