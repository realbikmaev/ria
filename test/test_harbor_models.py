from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import (
    container,
    dataset,
    harbor,
    image,
    image_step,
    setup_config,
    sidecar,
    stage,
    submission,
)

valid_commit_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
valid_digest = "a" * 64


def test_submission_path_custody_validation() -> None:
    base = image.from_base(f"python@sha256:{valid_digest}")
    box = container(image=base)

    for bad in (
        "",
        "/etc/passwd",
        "../escape.py",
        "a/../b",
        ".",
        "./kernel.py",
        "a/./b",
        "my file.txt",
        "a//b",
        "a\\b",
        "foo$bar",
    ):
        with pytest.raises(ValidationError):
            _ = submission(path=bad)

    with pytest.raises(ValidationError, match="duplicate submission path"):
        _ = harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            submissions=["kernel.py", "kernel.py"],
        )

    with pytest.raises(ValidationError, match="overlapping submission paths"):
        _ = harbor(
            agent=stage(container=box),
            verifier=stage(container=box),
            submissions=["out", "out/result.txt"],
        )


def test_sidecar_and_stage_validation() -> None:
    base = image.from_base(f"python:3.14-slim@sha256:{valid_digest}")
    box = container(image=base)

    with pytest.raises(ValidationError, match="agent CLI builders"):
        _ = sidecar(image=base.claude_code())
    with pytest.raises(ValidationError, match="gpu_types requires gpus > 0"):
        _ = sidecar(image=base, gpu_types=["B200"])
    with pytest.raises(ValidationError, match="port must be in 1..65535"):
        _ = sidecar(image=base, ports=[70000])
    with pytest.raises(ValidationError, match="valid integer"):
        _ = sidecar.model_validate({"image": base, "ports": [True]})
    with pytest.raises(ValidationError, match="valid integer"):
        _ = sidecar.model_validate({"image": base, "ports": ["8000"]})
    with pytest.raises(ValidationError, match="reserved by Harbor"):
        _ = sidecar(image=base, ports=[12345])
    with pytest.raises(ValidationError, match="duplicate sidecar port"):
        _ = sidecar(image=base, ports=[8000, 8000])
    with pytest.raises(ValidationError, match="command items"):
        _ = sidecar(image=base, command=[""])
    with pytest.raises(ValidationError, match="command items"):
        _ = sidecar(image=base, command=["echo", "bad\nline"])
    with pytest.raises(ValidationError, match="invalid sidecar env var"):
        _ = sidecar(image=base, env={"BAD KEY": "1"})

    for bad_name in ("main", "harbor-proxy", "Judge", "1svc", "bad_name", ""):
        with pytest.raises(ValidationError, match="sidecar service name"):
            _ = stage(container=box, sidecars={bad_name: sidecar(image=base)})

    with pytest.raises(ValidationError, match="sidecar port 8080 collides"):
        _ = stage(
            container=box,
            sidecars={
                "svc-a": sidecar(image=base, ports=[8080]),
                "svc-b": sidecar(image=base, ports=[8080]),
            },
        )

    for bad_artifact in (
        "relative/path.json",
        "/ria-sidecar/svc/out.json",
        "/sidecar/svc",
        "/sidecar/other/out.json",
        "/sidecar/svc/../other/out.json",
        "/sidecar/svc//out.json",
        "/sidecar/svc/has space.json",
        "/sidecar/svc/$VAR.json",
        "/tmp/out.json",
    ):
        with pytest.raises(ValidationError):
            _ = stage(
                container=box,
                sidecars={"svc": sidecar(image=base, artifacts=[bad_artifact])},
            )

    with pytest.raises(ValidationError, match="protected path"):
        _ = harbor(
            agent=stage(container=box, workdir="/sidecar/svc"),
            verifier=stage(container=box),
        )

    with pytest.raises(ValidationError, match="overlaps"):
        _ = stage(
            container=box,
            sidecars={
                "svc": sidecar(
                    image=base,
                    artifacts=["/sidecar/svc/out", "/sidecar/svc/out/a.json"],
                )
            },
        )

    verifier_only_art = sidecar(image=base, artifacts=["/sidecar/judge/report.json"])
    with pytest.raises(ValidationError, match="verifier-only sidecar"):
        _ = harbor(
            agent=stage(container=box),
            verifier=stage(container=box, sidecars={"judge": verifier_only_art}),
        )

    with pytest.raises(ValidationError, match="out/sidecar"):
        _ = harbor(
            agent=stage(
                container=box,
                sidecars={
                    "judge": sidecar(
                        image=base, artifacts=["/sidecar/judge/report.json"]
                    )
                },
            ),
            verifier=stage(container=box),
            submissions=["sidecar/report.json"],
        )


def test_setup_config_rejects_persisted_env_field() -> None:
    cfg = setup_config(timeout_sec=300, hosts=["huggingface.co"])
    assert cfg.timeout_sec == 300
    assert cfg.hosts == ["huggingface.co"]

    with pytest.raises(ValidationError):
        _ = setup_config.model_validate({"env": {"HF_TOKEN": "secret"}})


def test_image_from_dockerfile_forbids_layering_and_checks_pins(tmp_path: Path) -> None:
    pinned_df = tmp_path / "Dockerfile.pinned"
    _ = pinned_df.write_text(
        f"""FROM --platform=linux/amd64 nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{valid_digest} AS builder
COPY --from=ghcr.io/astral-sh/uv@sha256:{valid_digest} /uv /usr/local/bin/uv
FROM scratch
COPY --from=builder /usr/local/bin/uv /uv
COPY --from=0 /usr/local/bin/uv /uv2
""",
        encoding="utf-8",
    )
    raw = image.from_dockerfile(pinned_df)
    assert raw.is_pinned is True
    assert raw.dockerfile == pinned_df

    unpinned_from_df = tmp_path / "Dockerfile.unpinned_from"
    _ = unpinned_from_df.write_text(
        "FROM nvidia/cuda:12.8.0-devel-ubuntu24.04\n",
        encoding="utf-8",
    )
    assert image.from_dockerfile(unpinned_from_df).is_pinned is False

    unpinned_copy_df = tmp_path / "Dockerfile.unpinned_copy"
    _ = unpinned_copy_df.write_text(
        f"""FROM nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{valid_digest}
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
""",
        encoding="utf-8",
    )
    assert image.from_dockerfile(unpinned_copy_df).is_pinned is False
    assert image.from_dockerfile(tmp_path / "missing.Dockerfile").is_pinned is False

    with pytest.raises(ValueError, match="from_dockerfile"):
        _ = raw.apt("git")

    with pytest.raises(ValueError, match="exactly one"):
        _ = image()


def test_image_dsl_immutable_and_pin_detection() -> None:
    base = image.from_base(
        f"nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:{valid_digest}"
    )
    derived = (
        base.apt("git", "ninja-build")
        .env(CUDA_HOME="/usr/local/cuda", TORCH_CUDA_ARCH_LIST="10.0a")
        .run("echo ready")
        .copy("sdpa/ref.py", "/opt/ref.py")
    )

    assert base.steps == ()
    assert derived.steps == (
        image_step(kind="apt", args=("git", "ninja-build")),
        image_step(kind="env", args=("CUDA_HOME", "/usr/local/cuda")),
        image_step(kind="env", args=("TORCH_CUDA_ARCH_LIST", "10.0a")),
        image_step(kind="run", args=("echo ready",)),
        image_step(kind="copy", args=("sdpa/ref.py", "/opt/ref.py")),
    )

    assert base.is_pinned is True
    assert image.from_base(f"python@sha256:{valid_digest}").is_pinned is True
    assert image.from_base("python@sha256:deadbeef").is_pinned is False
    assert image.from_base("nvidia/cuda:12.8.0-devel-ubuntu24.04").is_pinned is False
    assert image.from_base("python:latest").is_pinned is False
    assert image.from_base("python").is_pinned is False
    assert image.from_base("localhost:5000/sdpa").is_pinned is False
    assert image.from_base("localhost:5000/sdpa:1.2").is_pinned is False


def test_harbor_defaults_submissions_and_root_guard() -> None:
    base = image.from_base(f"nvidia/cuda@sha256:{valid_digest}").apt("ninja-build")
    agent_box = container(
        image=base,
        venv=Path("sdpa/venv/agent"),
        gpus=1,
    )
    verifier_box = container(
        image=base,
        venv=Path("sdpa/venv/verifier"),
        gpus=1,
    )
    judge_sc = sidecar(
        image=image.from_base(f"vllm/vllm-openai@sha256:{valid_digest}"),
        gpus=1,
        gpu_types=["B200"],
        env={"HF_TOKEN": "${HF_TOKEN}"},
        ports=[8000],
        command=["vllm", "serve", "org/judge"],
        artifacts=["/sidecar/judge/trace.json"],
    )

    spec = harbor(
        agent=stage(
            container=agent_box,
            timeout_sec=1800,
            sidecars={"judge": judge_sc},
        ),
        verifier=stage(
            container=verifier_box,
            timeout_sec=600,
            sidecars={"judge": judge_sc},
        ),
        setup=setup_config(timeout_sec=1200, hosts=["huggingface.co"]),
        submissions=["kernel.py", submission(path="out/", max_bytes=1024)],
        metadata={"difficulty": "hard"},
    )

    assert spec.agent.user == "agent"
    assert spec.agent.workdir == "/home/agent"
    assert spec.verifier.user == "root"
    assert spec.verifier.workdir == "/verifier"
    assert spec.agent.sidecars == {"judge": judge_sc}
    assert spec.verifier.sidecars == {"judge": judge_sc}
    assert spec.submissions == (
        submission(path="kernel.py"),
        submission(path="out/", max_bytes=1024),
    )

    with pytest.raises(ValidationError):
        _ = harbor.model_validate(
            {
                "agent": stage(container=agent_box),
                "verifier": stage(container=verifier_box),
                "sidecar": judge_sc,
            }
        )

    for bad_user in (
        "root",
        "ROOT",
        "root:agent",
        "agent:root",
        "agent:0",
        "0",
        "00",
        "+0",
        "0:0",
        "0:1000",
        "2000",
        "2000:2000",
        "agent:agent",
        2000,
        "-1",
        0,
        -1,
        "",
        " agent",
    ):
        with pytest.raises(ValidationError):
            _ = harbor(
                agent=stage(container=agent_box, user=bad_user),
                verifier=stage(container=verifier_box),
            )


def test_dataset_validates_repo_and_pinned_revision() -> None:
    ds = dataset(
        repo="flashinfer/sdpa-bench",
        revision=valid_commit_sha,
        split="test",
    )
    assert ds.repo == "flashinfer/sdpa-bench"
    assert ds.revision == valid_commit_sha
    assert ds.split == "test"

    for bad_repo in ("", "noslash", "a/b/c", "org/ name"):
        with pytest.raises(ValidationError, match="owner/name"):
            _ = dataset(repo=bad_repo, revision=valid_commit_sha)

    for bad_rev in (
        "",
        "main",
        "MAIN",
        "master",
        "HEAD",
        "dev",
        "v1.0",
        "a1b2c3d4",
        valid_commit_sha.upper(),
        " " + valid_commit_sha,
    ):
        with pytest.raises(ValidationError, match="40-character lowercase hex"):
            _ = dataset(repo="org/bench", revision=bad_rev)

    with pytest.raises(ValidationError):
        _ = dataset.model_validate(
            {
                "repo": "org/bench",
                "revision": valid_commit_sha,
                "subset": "default",
            }
        )


def test_container_validates_resources_and_venv() -> None:
    img = image.from_base(f"nvidia/cuda@sha256:{valid_digest}")
    box = container(
        image=img,
        venv=Path("sdpa/venv/agent"),
        cpus=8,
        gpus=1,
        memory_mb=32768,
        storage_mb=20480,
        gpu_types=["B200"],
        env={"TORCH_COMPILE_CACHE_DIR": "/tmp/cache"},
    )
    assert box.venv == Path("sdpa/venv/agent")
    assert box.gpu_types == ["B200"]

    with pytest.raises(ValidationError, match="gpu_types requires gpus > 0"):
        _ = container(image=img, gpu_types=["B200"])

    with pytest.raises(ValidationError, match="cpus must be > 0"):
        _ = container(image=img, cpus=0)

    with pytest.raises(ValidationError):
        _ = container.model_validate({"image": img, "ports": [8000]})

    with pytest.raises(ValidationError):
        _ = container.model_validate({"image": img, "command": ["echo", "hi"]})


def test_agent_workdir_rejects_reserved_and_dot_segment_paths() -> None:
    box = container(image=image.from_base(f"python@sha256:{valid_digest}"))

    for bad_dir in (
        "/",
        "/ria",
        "/ria/src",
        "/tests",
        "/logs",
        "/opt/venv",
        "/etc",
        "/usr/local",
        "/root",
        "/var",
        "/var/lib/apt",
        "/home/agent/../ria",
        "/home/./agent",
        "relative/dir",
        "/home/agent\n",
    ):
        with pytest.raises(ValidationError):
            _ = harbor(
                agent=stage(container=box, workdir=bad_dir),
                verifier=stage(container=box),
            )

    for ok_dir in ("/home/agent", "/workspace", "/app/sdpa", "/tmp/work"):
        spec = harbor(
            agent=stage(container=box, workdir=ok_dir),
            verifier=stage(container=box),
        )
        assert spec.agent.workdir == ok_dir
