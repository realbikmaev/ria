import json
import os
import pwd
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import ria.runtime.staging as staging_mod
from ria import phase, run_grade, run_setup
from ria.runtime.setup import resolve_non_root_uid_gid
from test.runtime_helpers import (
    is_quarantine_dir,
    remove_deep_single_chain,
    write_runtime_sdpa,
)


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
        staging_mod,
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
