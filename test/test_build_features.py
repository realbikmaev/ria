import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, init_project
from ria.model.container import image
from ria.parse.dockerfile_check import dockerfile_unpinned_refs
from ria.policy.bundle import uv_image
from test.build_helpers import pinned_digest, write_sdpa_project


def test_build_split_verifier_and_sidecar_and_dry_run(tmp_path: Path) -> None:
    task_py = write_sdpa_project(
        tmp_path,
        split_venv=True,
        with_sidecar=True,
    )
    out = tmp_path / "tasks"

    dry = build_tasks(
        str(task_py),
        into=out,
        dry_run=True,
        prune=False,
    )
    assert len(dry.gen.tasks) == 5
    assert dry.written == []
    assert not out.exists()

    with pytest.raises(ValueError, match="dangerously-allow-sidecar-host-env"):
        _ = build_tasks(
            str(task_py),
            into=out,
            prune=False,
        )

    built = build_tasks(
        str(task_py),
        into=out,
        prune=False,
        dangerously_allow_sidecar_host_env=True,
    )
    assert len(built.written) == 5

    task_dir = out / "nvfp4-8k"
    assert (task_dir / "environment" / "docker-compose.yaml").is_file()
    compose = (task_dir / "environment" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "judge:" in compose
    assert "nvidia" in compose
    assert "ports:" not in compose
    assert "expose:" not in compose
    assert not (task_dir / "tests" / "docker-compose.yaml").exists()

    verifier_df = (task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY test.sh /tests/test.sh" in verifier_df
    assert (task_dir / "tests" / "venv" / "uv.lock").is_file()


def test_build_single_image_emits_valid_harbor_and_lints_clean(tmp_path: Path) -> None:
    task_py = write_sdpa_project(tmp_path)
    out = tmp_path / "tasks"

    result = build_tasks(
        str(task_py),
        into=out,
        with_hints=True,
        overrides=["warmup=9", "agent.timeout_sec=300"],
    )

    assert result.gen.total == 6
    assert len(result.gen.valid) == 5
    assert result.gen.pruned == 2
    assert [path.name for path in result.written] == [
        "nvfp4-8k",
        "bf16-8k",
        "bf16-32k",
    ]

    task_dir = out / "nvfp4-8k"
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    assert "implement nvfp4 sdpa for 8k" in instruction
    assert "## Hints\n\nuse tcgen05 mma" in instruction

    parsed_toml = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    assert parsed_toml["schema_version"] == "1.4"
    assert parsed_toml["artifacts"] == ["/home/agent/kernel.py"]
    assert parsed_toml["agent"]["user"] == "agent"
    assert parsed_toml["agent"]["timeout_sec"] == 300.0
    assert parsed_toml["agent"]["network_mode"] == "no-network"
    assert parsed_toml["verifier"]["environment_mode"] == "separate"
    assert parsed_toml["verifier"]["user"] == "root"
    assert parsed_toml["verifier"]["env"] == {"HF_TOKEN": "${HF_TOKEN}"}
    assert parsed_toml["environment"]["network_mode"] == "allowlist"
    assert parsed_toml["environment"]["allowed_hosts"] == ["huggingface.co"]
    hc_cmd = cast(str, parsed_toml["environment"]["healthcheck"]["command"])
    assert hc_cmd.startswith("/opt/venv/bin/ria setup --phase agent ")

    cfg_path = task_dir / "environment" / "ria" / "nvfp4-8k.json"
    cfg = cast(dict[str, object], json.loads(cfg_path.read_text(encoding="utf-8")))
    assert isinstance(cfg["seed"], int)
    assert cfg["config"] == {"dtype": "nvfp4", "shape": "8k", "warmup": 9}

    dockerfile = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    df_lines = dockerfile.splitlines()
    assert (
        df_lines[0]
        == f"FROM nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}"
    )
    assert df_lines[1] == f"COPY --from={uv_image} /uv /usr/local/bin/uv"
    assert df_lines[-2] == "COPY ria/nvfp4-8k.json /ria/nvfp4-8k.json"
    assert df_lines[-1] == "RUN chmod 0600 /ria/nvfp4-8k.json"
    assert "COPY ria/.env" not in dockerfile
    assert "uv sync --project /opt/venv-src --frozen" in dockerfile
    assert (
        "uv sync --project /ria/runtime --inexact --frozen --no-install-project --no-dev"
        in dockerfile
    )
    assert (
        "/opt/venv/bin/python /ria/runtime/install.py && rm -rf /ria/runtime /opt/venv-src"
        in dockerfile
    )
    assert 'test "$(id -u agent)" -ge 1000' in dockerfile
    assert 'test "$(id -u agent)" -ne 65534' in dockerfile
    assert not (task_dir / "environment" / "ria" / ".env").exists()
    assert (task_dir / "environment" / "ria" / "src" / "sdpa" / "helper.py").is_file()
    assert (task_dir / "environment" / "ria" / "runtime" / "uv.lock").is_file()
    assert (task_dir / "environment" / "ria" / "runtime" / "install.py").is_file()
    assert (task_dir / "solution" / "solve.sh").is_file()
    assert not (task_dir / "tests" / "Dockerfile").exists()

    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    assert '"${!LD_@}" "${!PYTHON@}"' in test_sh
    assert "export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1" in test_sh
    assert "export PATH=" in test_sh
    test_lines = test_sh.splitlines()
    assert test_lines[-2].startswith("/opt/venv/bin/ria setup --phase verifier ")
    assert test_lines[-1].startswith("/opt/venv/bin/ria grade --task ")
    assert shutil.which("harbor") is not None


def test_build_sidecars_lifecycle_buildable_and_artifacts(tmp_path: Path) -> None:
    helper = tmp_path / "serve.py"
    _ = helper.write_text("print('ready')\n", encoding="utf-8")
    raw_sc_df = tmp_path / "Dockerfile.sidecar"
    _ = raw_sc_df.write_text(
        f"FROM python:3.14-slim@sha256:{pinned_digest}\n", encoding="utf-8"
    )

    task_py = tmp_path / "sidecar_sdpa.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, sidecar, stage, task


class mode(axis):
    agent_only = ...
    verifier_only = ...
    symmetric = ...
    raw_df = ...


class sidecar_sdpa(task):
    mode: mode

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa with sidecars"

    @override
    def build(self) -> harbor:
        base = image.from_base("python:3.14-slim@sha256:{pinned_digest}")
        box = container(image=base)
        buildable_sc = sidecar(
            image=base.run("echo ready").copy({str(helper)!r}, "/opt/serve.py"),
            cpus=2,
            memory_mb=1024,
            ports=[8080],
            command=["python", "/opt/serve.py"],
            artifacts=["/sidecar/svc/result.json"],
        )
        plain_sc = sidecar(
            image=base,
            ports=[8081],
            command=["python", "-m", "http.server", "8081"],
        )
        if self.mode is mode.agent_only:
            return harbor(
                agent=stage(container=box, sidecars={{"svc": buildable_sc}}),
                verifier=stage(container=box),
                submissions=["kernel.py"],
            )
        if self.mode is mode.verifier_only:
            return harbor(
                agent=stage(container=box),
                verifier=stage(container=box, sidecars={{"judge": plain_sc}}),
            )
        if self.mode is mode.symmetric:
            return harbor(
                agent=stage(container=box, sidecars={{"svc": buildable_sc}}),
                verifier=stage(container=box, sidecars={{"svc": buildable_sc}}),
            )
        raw_sc = sidecar(image=image.from_dockerfile(Path({str(raw_sc_df)!r})))
        return harbor(
            agent=stage(container=box, sidecars={{"raw": raw_sc}}),
            verifier=stage(container=box),
        )

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dangerously-allow-raw-dockerfile"):
        _ = build_tasks(
            str(task_py),
            into=tmp_path / "out_denied",
            lint=False,
        )

    built = build_tasks(
        str(task_py),
        into=tmp_path / "out_ok",
        lint=False,
        dangerously_allow_raw_dockerfile=True,
    )
    by_id = {path.name: path for path in built.written}

    agent_dir = by_id["agent-only"]
    env_compose = (agent_dir / "environment" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert 'context: "sidecar/svc"' in env_compose
    assert 'dockerfile: "Dockerfile"' in env_compose
    assert "ports:" not in env_compose
    assert "expose:" not in env_compose
    assert (agent_dir / "environment" / "sidecar" / "svc" / "Dockerfile").is_file()
    assert not (agent_dir / "environment" / "sidecar" / "svc" / "ria").exists()
    assert (agent_dir / "tests" / "Dockerfile").is_file()
    assert not (agent_dir / "tests" / "docker-compose.yaml").exists()
    agent_toml = tomllib.loads((agent_dir / "task.toml").read_text(encoding="utf-8"))
    assert agent_toml["artifacts"] == [
        {"source": "/home/agent/kernel.py"},
        {"source": "/sidecar/svc/result.json", "service": "svc"},
    ]

    verifier_dir = by_id["verifier-only"]
    assert not (verifier_dir / "environment" / "docker-compose.yaml").exists()
    assert (verifier_dir / "tests" / "Dockerfile").is_file()
    v_compose = (verifier_dir / "tests" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "judge:" in v_compose
    assert "ports:" not in v_compose
    assert "expose:" not in v_compose

    sym_dir = by_id["symmetric"]
    assert (sym_dir / "environment" / "docker-compose.yaml").is_file()
    assert (sym_dir / "tests" / "docker-compose.yaml").is_file()
    assert (sym_dir / "tests" / "Dockerfile").is_file()
    sym_toml = tomllib.loads((sym_dir / "task.toml").read_text(encoding="utf-8"))
    assert sym_toml["artifacts"] == [
        {"source": "/sidecar/svc/result.json", "service": "svc"}
    ]

    raw_dir = by_id["raw-df"]
    assert (raw_dir / "environment" / "sidecar" / "raw" / "Dockerfile").is_file()


def test_alpine_musl_and_uv_python_install_dir_layers(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    agent_df = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    verifier_df = (task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8")

    assert "elif command -v apk >/dev/null 2>&1; then apk add --no-cache --" in agent_df
    assert "apk add --no-cache bash" in agent_df
    assert "apk add --no-cache bash" in verifier_df
    assert 'adduser -D -G agent -s "$ria_sh" agent' in agent_df
    assert "UV_PYTHON_INSTALL_DIR=/opt/uv-python" in agent_df
    assert "chmod -R a+rX,go-w /opt/uv-python" in agent_df
    assert "UV_PYTHON_INSTALL_DIR=/opt/uv-python" in verifier_df
    assert "mkdir -p /verifier && chmod 0700 /verifier" not in agent_df


def test_agent_builders_emit_verified_multistage_dockerfile_and_airgapped_setup(
    tmp_path: Path,
) -> None:
    base = image.from_base(
        f"nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}"
    )
    with pytest.raises(ValueError, match="already added"):
        _ = base.codex().codex()
    with pytest.raises(ValueError, match="from_dockerfile"):
        _ = image.from_dockerfile(tmp_path / "Dockerfile").claude_code()

    task_py = tmp_path / "baked_sdpa.py"
    _ = task_py.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, task


class dtype(axis):
    nvfp4 = ...


class baked_sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    @override
    def build(self) -> harbor:
        base = image.from_base("nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{pinned_digest}")
        return harbor(
            agent=stage(
                container=container(
                    image=base.claude_code().codex().antigravity().terminus_2()
                )
            ),
            verifier=stage(container=container(image=base.terminus_2())),
        )

    @override
    def grade(self, out: Path) -> float:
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
    agent_df = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert f"FROM nvidia/cuda@sha256:{pinned_digest} AS ria_agents" in agent_df
    assert "sha256sum -c -" in agent_df
    assert "ca-certificates coreutils procps ripgrep findutils tmux" in agent_df
    assert "COPY --from=ria_agents /ria-agents/claude /usr/local/bin/claude" in agent_df
    assert "COPY --from=ria_agents /ria-agents/codex /usr/local/bin/codex" in agent_df
    assert "COPY --from=ria_agents /ria-agents/agy /usr/local/bin/agy" in agent_df
    assert 'ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"' in agent_df
    assert 'ln -sf /usr/local/bin/agy "$ria_home/.local/bin/agy"' in agent_df
    assert agent_df.index("useradd") < agent_df.index("ln -sf /usr/local/bin/agy")
    for line in agent_df.splitlines():
        if line.startswith("RUN "):
            check = subprocess.run(
                ["/bin/sh", "-n", "-c", line.removeprefix("RUN ")],
                capture_output=True,
                text=True,
                check=False,
            )
            assert check.returncode == 0, (
                f"invalid POSIX sh in {line!r}: {check.stderr}"
            )

    verifier_df = (task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8")
    assert "AS ria_agents" not in verifier_df
    assert "ca-certificates coreutils tmux" in verifier_df

    parsed = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    assert parsed["environment"]["network_mode"] == "no-network"
    assert parsed["metadata"]["ria"]["agents"] == [
        "claude-code@2.1.332",
        "codex@0.172.0",
        "antigravity-cli@1.5.24",
        "terminus-2",
    ]
    assert dockerfile_unpinned_refs(task_dir / "environment" / "Dockerfile") == ()
    assert dockerfile_unpinned_refs(task_dir / "tests" / "Dockerfile") == ()
