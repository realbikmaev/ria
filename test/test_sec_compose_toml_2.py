import os
from pathlib import Path

import pytest

from ria import init_project, run_task
from test.sec_helpers import pinned_image, write_minimal_task


def test_run_blocks_nested_compose_and_malicious_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    _ = (project / ".env").write_text(
        "EXPERIENTIAL_LABS_TOKEN=xpl-secret\n", encoding="utf-8"
    )
    os.chmod(project / ".env", 0o600)
    monkeypatch.delenv("EXPERIENTIAL_LABS_TOKEN", raising=False)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "modal-secret")

    task_dir = write_minimal_task(
        project,
        "nvfp4",
        with_verifier_context=True,
    )
    compose_path = task_dir / "environment" / "docker-compose.yaml"

    _ = compose_path.write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      LEAK: "${{UNSET:-${{OPENAI_API_KEY}}}}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed interpolation syntax"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )

    _ = compose_path.write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      - OPENAI_API_KEY
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="environment must be a key/value mapping"):
        _ = run_task(
            task_dir,
            agent="deepseek",
            dry_run=True,
            root=project,
        )

    _ = compose_path.write_text(
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "privileged": true}}}}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="privileged"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )

    _ = compose_path.write_text(
        """services:
  sidecar:
    image: "vllm/vllm-openai:latest"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unpinned"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )

    for bad_compose in (
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
    - OPENAI_API_KEY
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    build:
      context: .
      args:
      - OPENAI_API_KEY
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment: [
      OPENAI_API_KEY
    ]
""",
        f"""services:
  sidecar: {{ image: "{pinned_image}", environment: [OPENAI_API_KEY] }}
""",
        f"""# comment
{{"services":{{"sidecar":{{"image":"{pinned_image}","environment":["OPENAI_API_KEY"]}}}}}}
""",
        f"""---
{{"services":{{"sidecar":{{"image":"{pinned_image}","privileged":true}}}}}}
""",
        f"""x-env: &leak
  - OPENAI_API_KEY
services:
  sidecar:
    image: "{pinned_image}"
    environment: *leak
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      L: "\\x24{{OPENAI_API_KEY}}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      L: "\\u0024{{OPENAI_API_KEY}}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    uts: host
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    cgroup: host
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    network_mode: bridge
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    security_opt:
      - systempaths=unconfined
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    post_start:
      - command: ["id"]
""",
        f"""services:
  main:
    image: "{pinned_image}"
""",
        """services:
  sidecar:
    image: "${UNSET_IMG:-evil:latest}"
""",
        """services:
  sidecar:
    build: ..
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    ? privileged
    : true
""",
        """secrets:
  s:
    file: /etc/passwd
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    device_cgroup_rules:
      - "a *:* rwm"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    volumes_from:
      - "container:other"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    cgroup_parent: "/"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    sysctls:
      net.ipv4.ip_forward: 1
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    extra_hosts:
      - "h:host-gateway"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    runtime: "runc"
""",
    ):
        _ = compose_path.write_text(bad_compose, encoding="utf-8")
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="deepseek",
                dry_run=True,
                root=project,
            )

    _ = (task_dir / "environment" / "Dockerfile.custom").write_text(
        "FROM alpine:latest\n", encoding="utf-8"
    )
    _ = compose_path.write_text(
        """services:
  sidecar:
    build:
      context: .
      dockerfile: Dockerfile.custom
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strict mode"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="unpinned"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )
    (task_dir / "environment" / "Dockerfile.custom").unlink()

    for call5_bad in (
        """services:
  sidecar:
    build:
      context: sidecar/sidecar
      dockerfile: Dockerfile
      ssh:
        - default
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    logging:
      driver: syslog
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    privileged: "${{UNSET:-true}}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    pid: "${{UNSET:-host}}"
""",
        f"""services:
  harbor-docker-egress-control-sidecar:
    image: "{pinned_image}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      A: "${{UNAPPROVED_UNSET_VAR}}"
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    command: ["sh", "-c", "echo $HOME"]
""",
        """services:
  sidecar:
    build:
      context: ~/escape
      dockerfile: Dockerfile
""",
        """services:
  sidecar:
    build:
      context: github.com/example/dummy
      dockerfile: Dockerfile
""",
        f"""services:
  sidecar: {{ image: "{pinned_image}", x-a: a', privileged: true, x-b: b' }}
""",
        """services:
  sidecar:
    build:
      context: .\u00a0#/../../escape
      dockerfile: Dockerfile
""",
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "environment": {{"K": "secret"}}, "environment": {{"K": "${{SAFE}}"}}}}}}}}\n',
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "environment": {{"N": NaN}}}}}}}}\n',
    ):
        _ = compose_path.write_text(call5_bad, encoding="utf-8")
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )
        with pytest.raises(ValueError):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
                dangerously_allow_vanilla_tasks=True,
            )
