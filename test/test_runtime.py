import json
import os
import pwd
import shutil
import socket
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import cast, final

import pytest

import ria.runtime as runtime_mod
from ria import phase, run_grade, run_setup
from ria.fs import copy_tree_checked, tree_limits
from ria.runtime import (
    chown_tree,
    default_marker_for,
    resolve_non_root_uid_gid,
    sanitize_env,
)


def write_runtime_sdpa(
    root: Path,
    workdir: Path,
    *,
    crash_grade: bool = False,
    grade_log: Path | None = None,
    setup_log: Path | None = None,
    verifier_workdir: Path | None = None,
) -> tuple[Path, Path]:
    verifier_wd = (
        verifier_workdir
        if verifier_workdir is not None
        else workdir.parent / f"{workdir.name}_verifier"
    )
    task_py = root / "sdpa_rt.py"
    grade_log_expr = repr(str(grade_log)) if grade_log is not None else "None"
    setup_log_expr = repr(str(setup_log)) if setup_log is not None else "None"

    _ = task_py.write_text(
        f"""import os
from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, phase, stage, submission, task


class dtype(axis):
    nvfp4 = ...
    bf16 = ...


class sdpa_rt(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return f"write {{self.dtype}} kernel"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("nvidia/cuda:12.8.0-devel-ubuntu24.04"))
        return harbor(
            agent=stage(container=box, workdir={str(workdir)!r}),
            verifier=stage(container=box, workdir={str(verifier_wd)!r}),
            submissions=[
                submission(path="kernel.py", max_bytes=64),
                submission(path="out", max_depth=1, max_files=2, max_bytes=128),
            ],
        )

    @override
    def setup(self, phase: phase, workdir: Path) -> None:
        log_path = {setup_log_expr}
        if log_path is not None:
            p = Path(log_path)
            prev = p.read_text(encoding="utf-8") if p.exists() else ""
            val = os.environ.get("DATASET_TAG", "")
            roll = self.rng.randint(1, 1_000_000)
            _ = p.write_text(f"{{prev}}{{phase}}:{{val}}:{{roll}}\\n", encoding="utf-8")
        _ = (workdir / "ready.txt").write_text(str(phase), encoding="utf-8")

    @override
    def grade(self, out: Path) -> float:
        log_path = {grade_log_expr}
        if log_path is not None:
            _ = Path(log_path).write_text("called", encoding="utf-8")
        if {crash_grade!r}:
            raise RuntimeError("cuda oom during verification")
        kernel = out / "kernel.py"
        if not kernel.is_file():
            return 0.0
        expected = f"roll={{self.rng.randint(1, 1_000_000)}}"
        content = kernel.read_text(encoding="utf-8").strip()
        return 1.0 if content == expected else 0.0
""",
        encoding="utf-8",
    )

    cfg_path = root / "nvfp4.json"
    _ = cfg_path.write_text(
        json.dumps({"seed": 999111, "config": {"dtype": "nvfp4"}}),
        encoding="utf-8",
    )
    return task_py, cfg_path


def fake_agent_pw(_: str) -> SimpleNamespace:
    return SimpleNamespace(pw_uid=1000, pw_gid=1000)


def remove_deep_single_chain(root: Path, depth: int) -> None:
    orig_cwd = Path.cwd()
    try:
        os.chdir(root)
        descended = 0
        for _ in range(depth):
            if not os.path.isdir("d"):
                break
            os.chdir("d")
            descended += 1
        for _ in range(descended):
            os.chdir("..")
            os.rmdir("d")
    finally:
        os.chdir(orig_cwd)
    os.rmdir(root)


def is_quarantine_dir(entry: Path) -> bool:
    return entry.name.startswith(".ria-quarantine-") and entry.is_dir()


def is_first_swap_target(name: str, *, swapped: bool) -> bool:
    return name == "a.txt" and not swapped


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
        runtime_mod,
        "default_marker_dir",
        fake_ria,
    )
    monkeypatch.setattr(
        runtime_mod,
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


def test_run_grade_stages_sidecar_artifacts_and_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workdir = tmp_path / "home"
    workdir.mkdir()
    sidecar_root = tmp_path / "sidecar"
    grade_log = tmp_path / "grade.log"
    reward_path = tmp_path / "logs" / "reward.json"

    task_py = tmp_path / "sdpa_sidecar_grade.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, sidecar, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa_sidecar_grade(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "grade sidecar artifacts"

    @override
    def build(self) -> harbor:
        base = image.from_base("python:3.14-slim")
        box = container(image=base)
        return harbor(
            agent=stage(
                container=box,
                workdir={str(workdir)!r},
                sidecars={{
                    "judge": sidecar(
                        image=base,
                        artifacts=[
                            "/sidecar/judge/report.json",
                            "/sidecar/judge/logs",
                        ],
                    )
                }},
            ),
            verifier=stage(container=box, workdir={str(tmp_path / "verifier_sc")!r}),
        )

    @override
    def grade(self, out: Path) -> float:
        _ = Path({str(grade_log)!r}).write_text("called", encoding="utf-8")
        report = (out / "sidecar" / "judge" / "report.json").read_text(encoding="utf-8")
        log_entry = (out / "sidecar" / "judge" / "logs" / "a.txt").read_text(
            encoding="utf-8"
        )
        return 1.0 if report.strip() == "ok" and log_entry.strip() == "trace" else 0.0
""",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "nvfp4.json"
    _ = cfg_path.write_text(
        json.dumps({"seed": 11, "config": {"dtype": "nvfp4"}}), encoding="utf-8"
    )

    missing_res = run_grade(
        f"{task_py}:sdpa_sidecar_grade",
        cfg_path,
        reward_path=reward_path,
        sidecar_root=sidecar_root,
    )
    assert missing_res == {"reward": 0.0, "misbehavior": 1.0}
    assert not grade_log.exists()
    assert "missing required sidecar artifact" in reward_path.with_name(
        "misbehavior.txt"
    ).read_text(encoding="utf-8")

    judge_dir = sidecar_root / "judge"
    (judge_dir / "logs").mkdir(parents=True)
    _ = (judge_dir / "report.json").write_text("ok\n", encoding="utf-8")
    _ = (judge_dir / "logs" / "a.txt").write_text("trace\n", encoding="utf-8")

    ok_res = run_grade(
        f"{task_py}:sdpa_sidecar_grade",
        cfg_path,
        reward_path=reward_path,
        sidecar_root=sidecar_root,
    )
    assert ok_res == {"reward": 1.0}
    assert grade_log.exists()
    grade_log.unlink()

    secret = tmp_path / "host_secret.txt"
    _ = secret.write_text("nope", encoding="utf-8")
    (judge_dir / "report.json").unlink()
    os.symlink(secret, judge_dir / "report.json")
    sym_res = run_grade(
        f"{task_py}:sdpa_sidecar_grade",
        cfg_path,
        reward_path=reward_path,
        sidecar_root=sidecar_root,
    )
    assert sym_res == {"reward": 0.0, "misbehavior": 1.0}
    assert not grade_log.exists()
    assert "symlink" in reward_path.with_name("misbehavior.txt").read_text(
        encoding="utf-8"
    )

    (judge_dir / "report.json").unlink()
    _ = (judge_dir / "report.json").write_bytes(b"x" * 64)
    monkeypatch.setattr(
        runtime_mod,
        "default_submission_max_bytes",
        16,
    )
    big_res = run_grade(
        f"{task_py}:sdpa_sidecar_grade",
        cfg_path,
        reward_path=reward_path,
        sidecar_root=sidecar_root,
    )
    assert big_res == {"reward": 0.0, "misbehavior": 1.0}
    assert not grade_log.exists()
    assert "max_bytes" in reward_path.with_name("misbehavior.txt").read_text(
        encoding="utf-8"
    )


def test_reward_txt_quarantined_and_verifier_setup_clears_preexisting_rewards(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "agent_wd"
    workdir.mkdir()
    verifier_wd = tmp_path / "verifier_wd"
    task_py, cfg_path = write_runtime_sdpa(
        tmp_path,
        workdir,
        verifier_workdir=verifier_wd,
    )

    logs_dir = tmp_path / "logs_verifier"
    logs_dir.mkdir()
    forged_txt = logs_dir / "reward.txt"
    _ = forged_txt.write_text("1.0\n", encoding="utf-8")
    _ = (workdir / "kernel.py").write_text("wrong\n", encoding="utf-8")

    res = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=logs_dir / "reward.json",
    )
    assert res == {"reward": 0.0}
    assert not forged_txt.exists()

    sym_dir = tmp_path / "logs_sym"
    sym_dir.mkdir()
    outside = tmp_path / "outside.txt"
    _ = outside.write_text("keep\n", encoding="utf-8")
    os.symlink(outside, sym_dir / "reward.txt")
    res_sym = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=sym_dir / "reward.json",
    )
    assert res_sym == {"reward": 0.0, "misbehavior": 1.0}
    assert outside.read_text(encoding="utf-8") == "keep\n"
    assert not (sym_dir / "reward.txt").is_symlink()

    crash_dir = tmp_path / "logs_setup_crash"
    crash_dir.mkdir()
    _ = (crash_dir / "reward.txt").write_text("1.0\n", encoding="utf-8")
    _ = (crash_dir / "reward.json").write_text('{"reward": 1.0}\n', encoding="utf-8")
    crash_task_py = tmp_path / "crash_vsetup.py"
    _ = crash_task_py.write_text(
        f"""from pathlib import Path
from typing import override
from ria import container, harbor, image, phase, stage, task

class crash_vsetup(task):
    dtype: str = "nvfp4"

    @override
    def instruction(self) -> str:
        return "implement nvfp4"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("python:3.14-slim"))
        return harbor(
            agent=stage(container=box, workdir={str(workdir)!r}),
            verifier=stage(container=box, workdir={str(tmp_path / "vwd_crash")!r}),
        )

    @override
    def setup(self, phase: phase, workdir: Path) -> None:
        if phase is phase.verifier:
            raise RuntimeError("boom in verifier setup")
""",
        encoding="utf-8",
    )
    crash_cfg = tmp_path / "crash_cfg.json"
    _ = crash_cfg.write_text(
        '{"seed": 1, "config": {"dtype": "nvfp4"}}\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="boom in verifier setup"):
        _ = run_setup(
            phase.verifier,
            f"{crash_task_py}:crash_vsetup",
            crash_cfg,
            marker_path=tmp_path / ".setup.crash",
            reward_dir=crash_dir,
        )
    assert not (crash_dir / "reward.txt").exists()
    assert not (crash_dir / "reward.json").exists()


def test_resolve_non_root_uid_gid_rejects_uid_zero_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_getpwnam(name: str) -> SimpleNamespace:
        if name == "toor":
            return SimpleNamespace(pw_uid=0, pw_gid=0)
        return SimpleNamespace(pw_uid=1000, pw_gid=1000)

    monkeypatch.setattr(
        pwd,
        "getpwnam",
        fake_getpwnam,
    )

    assert resolve_non_root_uid_gid("agent") == (1000, 1000)
    with pytest.raises(RuntimeError, match="non-positive uid"):
        _ = resolve_non_root_uid_gid("toor")
    with pytest.raises(ValueError, match="named non-root POSIX username"):
        _ = resolve_non_root_uid_gid("0:0")


def test_grade_refuses_symlinked_verifier_output_directory(tmp_path: Path) -> None:
    workdir = tmp_path / "home"
    workdir.mkdir()
    task_py, cfg_path = write_runtime_sdpa(tmp_path, workdir)
    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    victim_reward = victim_dir / "reward.json"
    _ = victim_reward.write_text("keep\n", encoding="utf-8")
    linked_logs = tmp_path / "linked_logs"
    os.symlink(victim_dir, linked_logs)

    with pytest.raises(ValueError, match="symlink refused in verifier output dir"):
        _ = run_grade(
            f"{task_py}:sdpa_rt",
            cfg_path,
            reward_path=linked_logs / "reward.json",
        )
    assert victim_reward.read_text(encoding="utf-8") == "keep\n"


@pytest.mark.parametrize(
    ("kind", "expected_match"),
    [
        ("symlink_file", "symlink"),
        ("symlink_nested", "symlink"),
        ("hardlink_file", "hardlink"),
        ("fifo", "special file"),
        ("oversized", "max_bytes"),
        ("too_many_files", "max_files"),
        ("too_many_dirs", "max_dirs"),
        ("too_deep", "max_depth"),
    ],
)
def test_grade_refuses_custody_violations_without_calling_grader(
    tmp_path: Path,
    kind: str,
    expected_match: str,
) -> None:
    workdir = tmp_path / "home"
    workdir.mkdir()
    grade_log = tmp_path / "grade.log"
    reward_path = tmp_path / "logs" / "reward.json"
    task_py, cfg_path = write_runtime_sdpa(
        tmp_path,
        workdir,
        grade_log=grade_log,
    )

    secret = tmp_path / "secret.txt"
    _ = secret.write_text("nope", encoding="utf-8")

    if kind == "symlink_file":
        os.symlink(secret, workdir / "kernel.py")
    elif kind == "symlink_nested":
        (workdir / "out").mkdir()
        os.symlink(secret, workdir / "out" / "leak.py")
    elif kind == "hardlink_file":
        os.link(secret, workdir / "kernel.py")
    elif kind == "fifo":
        os.mkfifo(workdir / "kernel.py")
    elif kind == "oversized":
        _ = (workdir / "kernel.py").write_bytes(b"x" * 100)
    elif kind == "too_many_files":
        out_dir = workdir / "out"
        out_dir.mkdir()
        for idx in range(3):
            _ = (out_dir / f"f{idx}.txt").write_text("a", encoding="utf-8")
    elif kind == "too_many_dirs":
        out_dir = workdir / "out"
        out_dir.mkdir()
        for idx in range(3):
            (out_dir / f"d{idx}").mkdir()
    elif kind == "too_deep":
        nested = workdir / "out" / "a" / "b"
        nested.mkdir(parents=True)
        _ = (nested / "f.txt").write_text("a", encoding="utf-8")

    res = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=reward_path,
    )
    assert res == {"reward": 0.0, "misbehavior": 1.0}
    assert not grade_log.exists()

    written = cast(
        dict[str, object], json.loads(reward_path.read_text(encoding="utf-8"))
    )
    assert written == {"reward": 0.0, "misbehavior": 1.0}
    misbehavior_text = reward_path.with_name("misbehavior.txt").read_text(
        encoding="utf-8"
    )
    assert expected_match in misbehavior_text


def test_grade_quarantines_deep_reward_directory_in_constant_time(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "home"
    workdir.mkdir()
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    reward_path = logs_dir / "reward.json"
    reward_path.mkdir()
    depth = 1500
    orig_cwd = Path.cwd()
    try:
        os.chdir(reward_path)
        for _ in range(depth):
            os.mkdir("d")
            os.chdir("d")
    finally:
        os.chdir(orig_cwd)

    task_py, cfg_path = write_runtime_sdpa(tmp_path, workdir)
    try:
        res = run_grade(
            f"{task_py}:sdpa_rt",
            cfg_path,
            reward_path=reward_path,
        )
        assert res == {"reward": 0.0, "misbehavior": 1.0}
        assert reward_path.is_file()
        assert json.loads(reward_path.read_text(encoding="utf-8")) == {
            "reward": 0.0,
            "misbehavior": 1.0,
        }
        assert "pre-existing directory" in (logs_dir / "misbehavior.txt").read_text(
            encoding="utf-8"
        )
    finally:
        for entry in list(logs_dir.iterdir()):
            if is_quarantine_dir(entry):
                remove_deep_single_chain(entry, depth)


def test_grade_quarantines_anomalous_reward_leaf_prewrites(tmp_path: Path) -> None:
    workdir = tmp_path / "home"
    workdir.mkdir()
    _ = (workdir / "kernel.py").write_text("ok\n", encoding="utf-8")
    task_py, cfg_path = write_runtime_sdpa(tmp_path, workdir)

    victim = tmp_path / "victim.txt"
    _ = victim.write_text("intact\n", encoding="utf-8")

    sym_logs = tmp_path / "logs_sym"
    sym_logs.mkdir()
    os.symlink(victim, sym_logs / "reward.json")
    res_sym = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=sym_logs / "reward.json",
    )
    assert res_sym == {"reward": 0.0, "misbehavior": 1.0}
    assert victim.read_text(encoding="utf-8") == "intact\n"
    assert "symlink" in (sym_logs / "misbehavior.txt").read_text(encoding="utf-8")

    fifo_logs = tmp_path / "logs_fifo"
    fifo_logs.mkdir()
    os.mkfifo(fifo_logs / "reward.json")
    res_fifo = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=fifo_logs / "reward.json",
    )
    assert res_fifo == {"reward": 0.0, "misbehavior": 1.0}
    assert "special file" in (fifo_logs / "misbehavior.txt").read_text(encoding="utf-8")

    hl_logs = tmp_path / "logs_hl"
    hl_logs.mkdir()
    os.link(victim, hl_logs / "reward.json")
    res_hl = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=hl_logs / "reward.json",
    )
    assert res_hl == {"reward": 0.0, "misbehavior": 1.0}
    assert victim.read_text(encoding="utf-8") == "intact\n"
    assert os.lstat(hl_logs / "reward.json").st_nlink == 1
    assert "hardlink" in (hl_logs / "misbehavior.txt").read_text(encoding="utf-8")


def test_grade_pass_deterministic_rng_and_missing_submission(tmp_path: Path) -> None:
    workdir = tmp_path / "home"
    workdir.mkdir()
    setup_log = tmp_path / "setup.log"
    marker = tmp_path / "ria" / ".setup"
    reward_path = tmp_path / "logs" / "reward.json"

    task_py, cfg_path = write_runtime_sdpa(
        tmp_path,
        workdir,
        setup_log=setup_log,
    )

    _ = run_setup(
        phase.agent,
        f"{task_py}:sdpa_rt",
        cfg_path,
        marker_path=marker,
    )
    roll = setup_log.read_text(encoding="utf-8").strip().split(":")[-1]

    missing_res = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=reward_path,
    )
    assert missing_res == {"reward": 0.0}
    assert json.loads(reward_path.read_text(encoding="utf-8")) == {"reward": 0.0}

    _ = (workdir / "kernel.py").write_text(f"roll={roll}\n", encoding="utf-8")
    pass_res = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=reward_path,
    )
    assert pass_res == {"reward": 1.0}
    assert json.loads(reward_path.read_text(encoding="utf-8")) == {"reward": 1.0}


def test_grade_overwrites_preseeded_reward_directory(tmp_path: Path) -> None:
    workdir = tmp_path / "home"
    workdir.mkdir()
    reward_path = tmp_path / "logs" / "reward.json"
    nested = reward_path / "nested"
    nested.mkdir(parents=True)
    _ = (nested / "trap.txt").write_text("dos", encoding="utf-8")
    task_py, cfg_path = write_runtime_sdpa(tmp_path, workdir)

    res = run_grade(
        f"{task_py}:sdpa_rt",
        cfg_path,
        reward_path=reward_path,
    )
    assert res == {"reward": 0.0, "misbehavior": 1.0}
    assert reward_path.is_file()
    assert json.loads(reward_path.read_text(encoding="utf-8")) == {
        "reward": 0.0,
        "misbehavior": 1.0,
    }
    misbehavior = (reward_path.parent / "misbehavior.txt").read_text(encoding="utf-8")
    assert "pre-existing directory" in misbehavior


def test_grade_crash_removes_preseeded_reward_file(tmp_path: Path) -> None:
    workdir = tmp_path / "home"
    workdir.mkdir()
    reward_path = tmp_path / "logs" / "reward.json"
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    _ = reward_path.write_text('{"reward": 1.0}\n', encoding="utf-8")
    task_py, cfg_path = write_runtime_sdpa(
        tmp_path,
        workdir,
        crash_grade=True,
    )

    with pytest.raises(RuntimeError, match="cuda oom"):
        _ = run_grade(
            f"{task_py}:sdpa_rt",
            cfg_path,
            reward_path=reward_path,
        )
    assert not reward_path.exists()


def test_copy_tree_checked_dirfd_resists_mid_walk_parent_symlink_swap(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    _ = (outside / "b.txt").write_text("HOST_SECRET", encoding="utf-8")

    src = tmp_path / "src"
    sub = src / "sub"
    sub.mkdir(parents=True)
    _ = (sub / "a.txt").write_text("safe-a", encoding="utf-8")
    _ = (sub / "b.txt").write_text("safe-b", encoding="utf-8")

    @final
    class swap_parent_dir_filter:
        __slots__ = ("swapped",)

        def __init__(self) -> None:
            self.swapped: bool = False

        def should_skip_dir(self, rel: PurePosixPath) -> bool:
            _ = rel
            return False

        def should_skip_file(
            self,
            name: str,
            rel: PurePosixPath,
        ) -> bool:
            _ = rel
            if is_first_swap_target(name, swapped=self.swapped):
                self.swapped = True
                moved = tmp_path / "moved_sub"
                _ = shutil.move(str(sub), str(moved))
                os.symlink(outside, sub)
            return False

    swap_filter = swap_parent_dir_filter()
    dst = tmp_path / "dst"
    copy_tree_checked(
        src,
        dst,
        limits=tree_limits(
            max_depth=4,
            max_files=16,
            max_dirs=8,
            max_bytes=4096,
        ),
        context="task tree",
        tree_filter=swap_filter,
    )
    assert swap_filter.swapped is True
    assert (dst / "sub" / "a.txt").read_text(encoding="utf-8") == "safe-a"
    assert (dst / "sub" / "b.txt").read_text(encoding="utf-8") == "safe-b"


def test_chown_tree_skips_protected_qa_mirror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workdir = tmp_path / "home"
    mirror = workdir / "task"
    (mirror / "tests").mkdir(parents=True)
    _ = (mirror / "task.toml").write_text('schema_version = "1.4"\n', encoding="utf-8")
    _ = (mirror / "tests" / "test.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    ready = workdir / "ready.txt"
    _ = ready.write_text("ok\n", encoding="utf-8")

    chowned_inodes: set[tuple[int, int]] = set()

    def fake_fchown(
        fd: int,
        uid: int,
        gid: int,
    ) -> None:
        assert (uid, gid) == (1000, 1000)
        st = os.fstat(fd)
        chowned_inodes.add((st.st_dev, st.st_ino))

    def fake_chown(
        path: str | bytes | os.PathLike[str],
        uid: int,
        gid: int,
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        assert (uid, gid) == (1000, 1000)
        assert not follow_symlinks
        st = os.stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=False,
        )
        chowned_inodes.add((st.st_dev, st.st_ino))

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
        fake_fchown,
    )
    monkeypatch.setattr(
        os,
        "chown",
        fake_chown,
    )

    chown_tree(
        workdir,
        "agent",
        skip=(mirror,),
    )
    workdir_st = os.lstat(workdir)
    ready_st = os.lstat(ready)
    mirror_st = os.lstat(mirror)
    mirror_toml_st = os.lstat(mirror / "task.toml")
    mirror_test_st = os.lstat(mirror / "tests" / "test.sh")
    assert (workdir_st.st_dev, workdir_st.st_ino) in chowned_inodes
    assert (ready_st.st_dev, ready_st.st_ino) in chowned_inodes
    assert (mirror_st.st_dev, mirror_st.st_ino) not in chowned_inodes
    assert (mirror_toml_st.st_dev, mirror_toml_st.st_ino) not in chowned_inodes
    assert (mirror_test_st.st_dev, mirror_test_st.st_ino) not in chowned_inodes


def test_agent_user_gid_zero_supplementary_and_zero_submission_grade_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_sup0_pw(name: str) -> SimpleNamespace:
        return SimpleNamespace(
            pw_name=name,
            pw_uid=1003,
            pw_gid=1003,
        )

    def fake_sup0_groups(name: str, gid: int) -> list[int]:
        _ = (name, gid)
        return [1003, 0]

    monkeypatch.setattr(
        pwd,
        "getpwnam",
        fake_sup0_pw,
    )
    monkeypatch.setattr(
        os,
        "getgrouplist",
        fake_sup0_groups,
    )
    with pytest.raises(RuntimeError, match="supplementary gid 0"):
        _ = resolve_non_root_uid_gid("sup0user")

    for bad_user in (2000, "2000", "2000:2000", "agent:agent"):
        with pytest.raises(ValueError, match="named non-root POSIX username"):
            _ = resolve_non_root_uid_gid(bad_user)

    workdir = tmp_path / "qa_zero_sub"
    qa_dir = workdir / "qa"
    qa_dir.mkdir(parents=True)
    _ = (qa_dir / "note.txt").write_text("untrusted-qa\n", encoding="utf-8")
    os.symlink(".", qa_dir / "loop")

    test_base = f"nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{'a' * 64}"
    task_file = tmp_path / "zero_sub_sdpa.py"
    _ = task_file.write_text(
        f"""from pathlib import Path
from typing import override
from ria import container, harbor, image, stage, task

class zero_sub_sdpa(task):
    dtype: str = "nvfp4"

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base({test_base!r}))
        return harbor(
            agent=stage(container=box, workdir={str(workdir)!r}),
            verifier=stage(container=box, workdir={str(tmp_path / "verifier_zs")!r}),
        )

    @override
    def grade(self, out: Path) -> float:
        assert out != Path({str(workdir)!r})
        assert list(out.iterdir()) == []
        assert (out.stat().st_mode & 0o777) == 0o700
        return 1.0
""",
        encoding="utf-8",
    )
    cfg = tmp_path / "zero_sub.json"
    _ = cfg.write_text('{"seed": 0, "config": {"dtype": "nvfp4"}}\n', encoding="utf-8")
    reward_path = tmp_path / "reward.json"
    res = run_grade(
        f"{task_file}:zero_sub_sdpa",
        cfg,
        reward_path=reward_path,
    )
    assert res == {"reward": 1.0}
