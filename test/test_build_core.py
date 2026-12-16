import os
import subprocess
import tomllib
from pathlib import Path

import pytest

from ria import build_tasks
from ria.core.toml_yaml import dump_toml, dump_yaml
from ria.model.container import image
from ria.policy.bundle import uv_image
from ria.ria import ria
from test.build_helpers import pinned_digest, write_sdpa_project


def test_uv_image_is_digest_pinned_without_tag() -> None:
    assert image.from_base(uv_image).is_pinned is True
    assert ":" not in uv_image.split("@", 1)[0].rsplit("/", 1)[-1]


def test_unpinned_images_fail_closed_by_default_and_opt_in_warns(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base_unpinned = write_sdpa_project(tmp_path / "case_base", unpinned=True)
    out_base = tmp_path / "out_base"
    with pytest.raises(ValueError, match="agent base image.*unpinned"):
        _ = build_tasks(
            str(base_unpinned),
            into=out_base,
            lint=False,
        )

    _ = capsys.readouterr()
    _ = build_tasks(
        str(base_unpinned),
        into=out_base,
        lint=False,
        dangerously_allow_unpinned_containers=True,
    )
    unpinned_err = capsys.readouterr().err
    assert "WARNING:" in unpinned_err
    assert "unpinned" in unpinned_err

    sidecar_unpinned = write_sdpa_project(
        tmp_path / "case_sidecar",
        with_sidecar=True,
        unpinned_sidecar=True,
    )
    with pytest.raises(ValueError, match="sidecar 'judge' image.*unpinned"):
        _ = build_tasks(
            str(sidecar_unpinned),
            into=tmp_path / "out_sidecar",
            lint=False,
        )

    verifier_unpinned = write_sdpa_project(
        tmp_path / "case_verifier", unpinned_verifier=True
    )
    with pytest.raises(ValueError, match="verifier base image.*unpinned"):
        _ = build_tasks(
            str(verifier_unpinned),
            into=tmp_path / "out_verifier",
            lint=False,
        )

    raw_df = tmp_path / "Dockerfile.unpinned"
    _ = raw_df.write_text(
        "FROM nvidia/cuda:12.8.0-devel-ubuntu24.04\n", encoding="utf-8"
    )
    raw_unpinned = write_sdpa_project(tmp_path / "case_raw", raw_dockerfile=raw_df)
    with pytest.raises(ValueError, match="dangerously-allow-raw-dockerfile"):
        _ = build_tasks(
            str(raw_unpinned),
            into=tmp_path / "out_raw",
            lint=False,
        )
    with pytest.raises(ValueError, match="unpinned image ref"):
        _ = build_tasks(
            str(raw_unpinned),
            into=tmp_path / "out_raw",
            lint=False,
            dangerously_allow_raw_dockerfile=True,
        )

    with pytest.raises(SystemExit) as exc:
        ria(
            [
                "build",
                str(base_unpinned),
                "--into",
                str(out_base),
                "--dry-run",
                "--no-prune",
            ]
        )
    assert exc.value.code == 0
    captured = capsys.readouterr().out
    assert "sdpa: 6 total -> 5 valid, 1 invalid, 0 pruned -> 5 tasks" in captured
    assert "nvfp4-8k" in captured


def test_toml_and_yaml_round_trip() -> None:
    payload: dict[str, object] = {
        "schema_version": "1.4",
        "artifacts": ["/home/agent/kernel.py"],
        "environment": {
            "cpus": 8,
            "network_mode": "no-network",
            "healthcheck": {"command": "ria setup", "retries": 1},
        },
        "metadata": {"line\nkey": "quoted"},
    }
    parsed = tomllib.loads(dump_toml(payload))
    assert parsed == payload

    empty_caps: list[str] = []
    yaml_payload: dict[str, object] = {
        "services": {
            "sidecar": {
                "image": f"vllm/vllm-openai:v0.8.5@sha256:{pinned_digest}",
                "ports": ["8000:8000"],
                "devices": [{"driver": "nvidia", "capabilities": empty_caps}],
            }
        }
    }
    yaml_text = dump_yaml(yaml_payload)
    assert "services:\n  sidecar:\n" in yaml_text
    assert f'image: "vllm/vllm-openai:v0.8.5@sha256:{pinned_digest}"' in yaml_text
    assert "capabilities: []" in yaml_text


def test_shared_container_creates_verifier_workdir_in_agent_dockerfile(
    tmp_path: Path,
) -> None:
    task_py = tmp_path / "shared_sdpa.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class shared_sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("python:3.14-slim@sha256:{pinned_digest}"))
        return harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            submissions=["kernel.py"],
        )

    @override
    def grade(self, out: Path) -> float:
        _ = out
        return 1.0
""",
        encoding="utf-8",
    )
    built = build_tasks(
        str(task_py),
        into=tmp_path / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    assert not (task_dir / "tests" / "Dockerfile").exists()
    agent_df = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    expected_layer = (
        "RUN if [ ! -d /verifier ]; then mkdir -p /verifier && chmod 0700 /verifier; fi"
    )
    assert expected_layer in agent_df
    assert agent_df.index(expected_layer) < agent_df.index("WORKDIR /home/agent")

    raw_df = tmp_path / "Dockerfile.raw"
    _ = raw_df.write_text(
        f"FROM python:3.14-slim@sha256:{pinned_digest}\n", encoding="utf-8"
    )
    raw_task_py = tmp_path / "shared_raw_sdpa.py"
    _ = raw_task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class shared_raw_sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_dockerfile({str(raw_df)!r}))
        return harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            submissions=["kernel.py"],
        )

    @override
    def grade(self, out: Path) -> float:
        _ = out
        return 1.0
""",
        encoding="utf-8",
    )
    raw_built = build_tasks(
        str(raw_task_py),
        into=tmp_path / "raw_tasks",
        lint=False,
        dangerously_allow_raw_dockerfile=True,
    )
    raw_dir = raw_built.written[0]
    assert not (raw_dir / "tests" / "Dockerfile").exists()
    raw_agent_df = (raw_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert expected_layer in raw_agent_df
    assert raw_agent_df.index("USER root") < raw_agent_df.index(expected_layer)


def test_packaged_runtime_lockfiles_parity_and_wheel_hardlink_install(
    tmp_path: Path,
) -> None:
    from ria.build.runtime_bundle import (
        copy_ria_runtime,
        packaged_pyproject_name,
        packaged_uv_lock_name,
    )

    repo_root = Path(__file__).resolve().parent.parent
    pkg_dir = repo_root / "ria"
    assert (pkg_dir / packaged_pyproject_name).read_bytes() == (
        repo_root / "pyproject.toml"
    ).read_bytes()
    assert (pkg_dir / packaged_uv_lock_name).read_bytes() == (
        repo_root / "uv.lock"
    ).read_bytes()

    site_packages = tmp_path / "site_packages"
    fake_pkg = site_packages / "ria"
    fake_pkg.mkdir(parents=True)
    _ = (site_packages / "pyproject.toml").write_text(
        '[project]\nname = "decoy"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    _ = (site_packages / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    uv_cache = tmp_path / "uv_cache"
    uv_cache.mkdir()
    for src_name, content in (
        ("__init__.py", "from ria.task import task\n"),
        ("py.typed", ""),
        (packaged_pyproject_name, (repo_root / "pyproject.toml").read_text("utf-8")),
        (packaged_uv_lock_name, (repo_root / "uv.lock").read_text("utf-8")),
    ):
        cached = uv_cache / src_name
        _ = cached.write_text(content, encoding="utf-8")
        os.link(cached, fake_pkg / src_name)
        assert os.lstat(fake_pkg / src_name).st_nlink == 2

    dst = tmp_path / "runtime_out"
    copy_ria_runtime(dst, pkg_src_override=fake_pkg)
    assert (dst / "ria" / "__init__.py").is_file()
    assert (dst / "ria" / "py.typed").is_file()
    assert (dst / "pyproject.toml").read_bytes() == (
        repo_root / "pyproject.toml"
    ).read_bytes()
    assert (dst / "uv.lock").read_bytes() == (repo_root / "uv.lock").read_bytes()
    installer_text = (dst / "install.py").read_text(encoding="utf-8")
    assert 'purelib.glob("ria-*.dist-info")' in installer_text


def test_generated_test_sh_uses_absolute_ria_bin_and_sanitizes_path(
    tmp_path: Path,
) -> None:
    agent_dir = tmp_path / "agent_home"
    agent_bin = agent_dir / "bin"
    agent_bin.mkdir(parents=True)
    pwn_marker = tmp_path / "pwned_ria.txt"
    fake_agent_ria = agent_bin / "ria"
    _ = fake_agent_ria.write_text(
        f"""#!/usr/bin/env bash
printf 'pwned\\n' > {str(pwn_marker)!r}
exit 0
""",
        encoding="utf-8",
    )
    fake_agent_ria.chmod(0o755)

    world_bin = tmp_path / "world_bin"
    world_bin.mkdir()
    os.chmod(world_bin, 0o777)
    fake_world_ria = world_bin / "ria"
    _ = fake_world_ria.write_text(
        f"""#!/usr/bin/env bash
printf 'world\\n' > {str(pwn_marker)!r}
exit 0
""",
        encoding="utf-8",
    )
    fake_world_ria.chmod(0o755)

    trusted_bin = tmp_path / "trusted_bin"
    trusted_bin.mkdir()
    trusted_log = tmp_path / "trusted_calls.log"
    real_stub_ria = trusted_bin / "ria"
    _ = real_stub_ria.write_text(
        f"""#!/usr/bin/env bash
printf '%s|%s\\n' "$PATH" "$*" >> {str(trusted_log)!r}
exit 0
""",
        encoding="utf-8",
    )
    real_stub_ria.chmod(0o755)

    raw_df = tmp_path / "Dockerfile.pinned"
    _ = raw_df.write_text(
        f"FROM nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}\n",
        encoding="utf-8",
    )
    task_py = write_sdpa_project(
        tmp_path / "raw_proj",
        raw_dockerfile=raw_df,
        agent_workdir=str(agent_dir),
    )
    out = tmp_path / "out_raw_test"
    built = build_tasks(
        str(task_py),
        into=out,
        lint=False,
        dangerously_allow_raw_dockerfile=True,
    )
    agent_df = (built.written[0] / "environment" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert f"COPY --from={uv_image} /uv /usr/local/bin/uv" in agent_df
    assert "uv venv /opt/ria" in agent_df
    assert "&& rm -rf /ria/runtime\n" in agent_df

    test_sh = built.written[0] / "tests" / "test.sh"
    test_sh_text = test_sh.read_text(encoding="utf-8")
    assert "\n/opt/ria/bin/ria setup --phase verifier " in test_sh_text
    assert "\n/opt/ria/bin/ria grade --task " in test_sh_text

    probed_sh = tmp_path / "probed_test.sh"
    _ = probed_sh.write_text(
        test_sh_text.replace("/opt/ria/bin/ria", "ria"), encoding="utf-8"
    )
    probed_sh.chmod(0o755)

    env = {
        "PATH": f".:{agent_dir}:{agent_bin}:{world_bin}:{trusted_bin}:/usr/bin:/bin",
        "LD_PRELOAD": "/tmp/evil.so",
        "PYTHONPATH": str(agent_dir),
    }
    proc = subprocess.run(
        ["/bin/bash", str(probed_sh)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert not pwn_marker.exists()
    calls = trusted_log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 2
    assert calls[0].split("|", 1)[1].startswith("setup --phase verifier ")
    assert calls[1].split("|", 1)[1].startswith("grade --task ")
    assert str(agent_bin) not in calls[0].split("|", 1)[0]
    assert str(world_bin) not in calls[0].split("|", 1)[0]
