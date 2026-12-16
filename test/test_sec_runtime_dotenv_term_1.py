import os
import types
from pathlib import Path
from typing import override

import pytest

from ria import axis, container, harbor, image, phase, run_grade, run_setup, stage, task
from ria.runtime.env_custody import sanitize_env
from ria.runtime.reward_io import record_misbehavior
from ria.runtime.setup import resolve_non_root_uid_gid
from test.sec_helpers import pinned_image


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
        mp.setattr("ria.runtime.setup.pwd.getpwnam", fake_gid0_pw)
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
