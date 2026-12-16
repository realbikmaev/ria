import json
import os
from pathlib import Path
from types import SimpleNamespace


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
