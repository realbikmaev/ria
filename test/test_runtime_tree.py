import json
import os
import pwd
import shutil
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import final

import pytest

from ria import phase, run_grade, run_setup
from ria.core.tree_io import copy_tree_checked, tree_limits
from ria.runtime.setup import chown_tree, resolve_non_root_uid_gid
from test.runtime_helpers import fake_agent_pw, is_first_swap_target, write_runtime_sdpa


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
