import json
import os
import pwd
import shutil
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import ria.runtime.env_custody as env_custody_mod
import ria.runtime.setup as setup_mod
import ria.runtime.wipe as wipe_mod
from ria import phase, run_setup
from ria.runtime.env_custody import sanitize_env
from ria.runtime.wipe import default_marker_for
from test.runtime_helpers import fake_agent_pw, write_runtime_sdpa


def test_setup_is_idempotent_with_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workdir = tmp_path / "home"
    setup_log = tmp_path / "setup.log"
    marker = tmp_path / "ria" / ".setup"
    monkeypatch.setenv("DATASET_TAG", "blackwell-v1")

    task_py, cfg_path = write_runtime_sdpa(
        tmp_path,
        workdir,
        setup_log=setup_log,
    )

    ran_first = run_setup(
        phase.agent,
        f"{task_py}:sdpa_rt",
        cfg_path,
        marker_path=marker,
    )
    assert ran_first is True
    assert marker.is_file()
    assert marker.read_bytes() == b""

    ran_second = run_setup(
        phase.agent,
        f"{task_py}:sdpa_rt",
        cfg_path,
        marker_path=marker,
    )
    assert ran_second is False
    lines = setup_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("agent:blackwell-v1:")
    assert default_marker_for(phase.agent) == Path("/ria/.setup.agent")
    assert default_marker_for(phase.verifier) == Path("/ria/.setup.verifier")


def test_sanitize_env_strips_poisoned_vars_and_workdir_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_dir = tmp_path / "home"
    agent_dir.mkdir()
    world_writable = tmp_path / "world_bin"
    world_writable.mkdir()
    os.chmod(world_writable, 0o777)

    monkeypatch.setenv("LD_PRELOAD", "/home/agent/evil.so")
    monkeypatch.setenv("LD_PROFILE", "evil")
    monkeypatch.setenv("PYTHONPATH", "/home/agent")
    monkeypatch.setenv("PYTHONINSPECT", "1")
    monkeypatch.setenv("PYTHONBREAKPOINT", "os.system")
    monkeypatch.setenv("BASH_ENV", "/home/agent/hook.sh")
    monkeypatch.setenv("ENV", "/home/agent/hook.sh")
    monkeypatch.setenv("CDPATH", "/home/agent")
    monkeypatch.setenv("IFS", ":")
    monkeypatch.setenv("TMPDIR", str(agent_dir))
    monkeypatch.setenv(
        "PATH",
        f".:{agent_dir}:{agent_dir / 'bin'}:{world_writable}:/tmp:/usr/bin",
    )

    sanitize_env(blocked_roots=(agent_dir,))

    for blocked in (
        "LD_PRELOAD",
        "LD_PROFILE",
        "PYTHONPATH",
        "PYTHONINSPECT",
        "PYTHONBREAKPOINT",
        "BASH_ENV",
        "ENV",
        "CDPATH",
        "IFS",
        "TMPDIR",
    ):
        assert blocked not in os.environ
    assert os.environ["PYTHONSAFEPATH"] == "1"
    assert os.environ["PYTHONNOUSERSITE"] == "1"
    assert os.environ["PATH"] == "/usr/bin"


def test_run_setup_wipes_live_agent_ria_bundle_and_recovers_on_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_ria = tmp_path / "ria"
    fake_src = fake_ria / "src"
    fake_runtime = fake_ria / "runtime"
    fake_src.mkdir(parents=True)
    fake_runtime.mkdir(parents=True)
    _ = (fake_runtime / "install.py").write_text("pass\n", encoding="utf-8")

    workdir = tmp_path / "agent_home"
    task_py, cfg_src = write_runtime_sdpa(fake_src, workdir)
    cfg_path = fake_ria / "nvfp4.json"
    _ = shutil.move(str(cfg_src), str(cfg_path))
    os.chmod(fake_ria, 0o700)
    os.chmod(fake_src, 0o700)
    os.chmod(fake_runtime, 0o700)
    os.chmod(task_py, 0o600)
    os.chmod(cfg_path, 0o600)

    real_uid = os.lstat(fake_ria).st_uid

    def match_real_uid(uid: int) -> bool:
        return uid == real_uid

    def noop_fchown(
        fd: int,
        uid: int,
        gid: int,
    ) -> None:
        _ = (fd, uid, gid)

    monkeypatch.setattr(
        sys,
        "path",
        list(sys.path),
    )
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
        match_real_uid,
    )
    monkeypatch.setattr(
        wipe_mod,
        "is_expected_root_uid",
        match_real_uid,
    )
    monkeypatch.setattr(
        os,
        "geteuid",
        lambda: 0,
    )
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

    ran = run_setup(
        phase.agent,
        f"{task_py}:sdpa_rt",
        cfg_path,
    )
    assert ran is True
    assert sorted(os.listdir(fake_ria)) == [".setup.agent"]
    assert not (fake_ria / "src").exists()
    assert not cfg_path.exists()
    assert not (fake_ria / "runtime").exists()

    (fake_ria / "src").mkdir(mode=0o700)
    _ = (fake_ria / "src" / "leftover.py").write_text("x = 1\n", encoding="utf-8")
    _ = cfg_path.write_text("{}\n", encoding="utf-8")
    os.chmod(cfg_path, 0o600)

    ran_retry = run_setup(
        phase.agent,
        f"{task_py}:sdpa_rt",
        cfg_path,
    )
    assert ran_retry is False
    assert sorted(os.listdir(fake_ria)) == [".setup.agent"]

    rogue = fake_ria / "unexpected.txt"
    _ = rogue.write_text("keep\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unexpected entries remaining in /ria"):
        _ = run_setup(
            phase.agent,
            f"{task_py}:sdpa_rt",
            cfg_path,
        )
    assert rogue.is_file()


def test_run_setup_probes_sidecar_tcp_ports_and_times_out(tmp_path: Path) -> None:
    workdir = tmp_path / "home"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1,
        )
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        live_port = cast(tuple[str, int], listener.getsockname())[1]

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed_sock:
            closed_sock.bind(("127.0.0.1", 0))
            closed_port = cast(tuple[str, int], closed_sock.getsockname())[1]

        task_py = tmp_path / "sdpa_probe.py"
        _ = task_py.write_text(
            f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, setup_config, sidecar, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa_probe(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "probe sidecars"

    @override
    def build(self) -> harbor:
        base = image.from_base("python:3.14-slim")
        box = container(image=base)
        return harbor(
            agent=stage(
                container=box,
                workdir={str(workdir)!r},
                sidecars={{"svc": sidecar(image=base, ports=[{live_port}])}},
            ),
            verifier=stage(
                container=box,
                workdir={str(tmp_path / "verifier_probe")!r},
                timeout_sec=0.35,
                sidecars={{"judge": sidecar(image=base, ports=[{closed_port}])}},
            ),
            setup=setup_config(timeout_sec=2.0),
        )
""",
            encoding="utf-8",
        )
        cfg_path = tmp_path / "nvfp4.json"
        _ = cfg_path.write_text(
            json.dumps({"seed": 7, "config": {"dtype": "nvfp4"}}), encoding="utf-8"
        )

        ran_agent = run_setup(
            phase.agent,
            f"{task_py}:sdpa_probe",
            cfg_path,
            marker_path=tmp_path / ".setup.agent",
        )
        assert ran_agent is True

        with pytest.raises(
            TimeoutError, match=f"verifier.*'judge'.*127\\.0\\.0\\.1:{closed_port}"
        ):
            _ = run_setup(
                phase.verifier,
                f"{task_py}:sdpa_probe",
                cfg_path,
                marker_path=tmp_path / ".setup.verifier",
            )


def test_run_setup_blocks_symlinked_workdir_and_preserves_qa_mirror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symlink_workdir = tmp_path / "home_link"
    os.symlink("/etc", symlink_workdir)
    task_py, cfg_path = write_runtime_sdpa(tmp_path, symlink_workdir)
    with pytest.raises(RuntimeError, match="cannot be a symlink"):
        _ = run_setup(
            phase.agent,
            f"{task_py}:sdpa_rt",
            cfg_path,
            marker_path=tmp_path / "ria" / ".setup-link",
        )

    workdir = tmp_path / "qa_home"
    mirror = workdir / "task"
    mirror.mkdir(parents=True)
    mirror_toml = mirror / "task.toml"
    _ = mirror_toml.write_text('schema_version = "1.4"\n', encoding="utf-8")
    os.chmod(mirror_toml, 0o444)
    os.chmod(mirror, 0o555)

    try:
        task_py_qa, cfg_path_qa = write_runtime_sdpa(tmp_path, workdir)
        os.chmod(cfg_path_qa, 0o600)
        chowned_inodes: set[tuple[int, int]] = set()
        real_lstat = os.lstat

        mirror_str = str(mirror)
        cfg_str = str(cfg_path_qa)
        spoofed_paths = {mirror_str, cfg_str}

        def fake_lstat(path: str | os.PathLike[str]) -> object:
            st = real_lstat(path)
            fspath = os.fspath(path)
            if fspath in spoofed_paths:
                return SimpleNamespace(
                    st_mode=st.st_mode,
                    st_uid=0,
                    st_dev=st.st_dev,
                    st_ino=st.st_ino,
                    st_nlink=st.st_nlink,
                )
            return st

        monkeypatch.setattr(
            sys,
            "path",
            list(sys.path),
        )
        monkeypatch.setattr(
            os,
            "geteuid",
            lambda: 0,
        )
        monkeypatch.setattr(
            os,
            "lstat",
            fake_lstat,
        )
        monkeypatch.setattr(
            pwd,
            "getpwnam",
            fake_agent_pw,
        )

        def record_fchown(
            fd: int,
            uid: int,
            gid: int,
        ) -> None:
            _ = (uid, gid)
            st = os.fstat(fd)
            chowned_inodes.add((st.st_dev, st.st_ino))

        def record_chown(
            path: str | bytes | os.PathLike[str],
            uid: int,
            gid: int,
            *,
            dir_fd: int | None = None,
            follow_symlinks: bool = True,
        ) -> None:
            _ = (uid, gid, follow_symlinks)
            st = os.stat(
                path,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            chowned_inodes.add((st.st_dev, st.st_ino))

        monkeypatch.setattr(
            os,
            "fchown",
            record_fchown,
        )
        monkeypatch.setattr(
            os,
            "chown",
            record_chown,
        )

        ran = run_setup(
            phase.agent,
            f"{task_py_qa}:sdpa_rt",
            cfg_path_qa,
            marker_path=tmp_path / "ria" / ".setup-qa",
        )
        assert ran is True
        ready_st = real_lstat(workdir / "ready.txt")
        mirror_st = real_lstat(mirror)
        mirror_toml_st = real_lstat(mirror_toml)
        assert (ready_st.st_dev, ready_st.st_ino) in chowned_inodes
        assert (mirror_st.st_dev, mirror_st.st_ino) not in chowned_inodes
        assert (mirror_toml_st.st_dev, mirror_toml_st.st_ino) not in chowned_inodes
    finally:
        os.chmod(mirror, 0o755)
        os.chmod(mirror_toml, 0o644)
