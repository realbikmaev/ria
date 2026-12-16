import os
import tomllib
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, image, init_project, sidecar, stage_qa_task
from ria.build.render_docker import stage_image_steps
from ria.build.render_sidecar import render_compose
from ria.core.tree_io import copy_dir_fd_checked, tree_limits
from ria.core.trust import open_dir_checked
from ria.qa.tree_copy import copy_task_tree_safe
from ria.runtime.env_custody import load_task_and_spec
from test.sec_helpers import pinned_image, structured_submission_paths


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
