import json
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from ria import build_tasks, container, harbor, image, stage
from ria.model.container import image_step
from ria.parse.compose_yaml import parse_compose_manifest
from ria.parse.dockerfile_check import dockerfile_unpinned_refs_text
from test.sec_helpers import pinned_digest, pinned_image


def test_image_step_and_verifier_user_block_dockerfile_newline_injection() -> None:
    base = image.from_base(pinned_image)
    with pytest.raises(ValueError, match="image env var"):
        _ = base.env(**{"A=1\nFROM evil:latest": "2"})
    with pytest.raises(ValueError, match="single line"):
        _ = base.run("echo ok\nFROM evil:latest")
    with pytest.raises(ValueError, match="invalid apt package"):
        _ = base.apt("--allow-unauthenticated")
    with pytest.raises(ValueError, match="clean non-empty"):
        _ = base.copy("a.py", "/tmp/a.py\nRUN id")
    with pytest.raises(ValueError, match="single line"):
        _ = image_step(kind="run", args=("echo ok\nUSER root",))

    box = container(image=base)
    with pytest.raises(ValidationError, match="invalid stage user"):
        _ = harbor(
            agent=stage(container=box),
            verifier=stage(container=box, user="root\nFROM evil:latest"),
        )


def test_buildkit_dockerfile_and_compose_differential_regressions(
    tmp_path: Path,
) -> None:
    from ria.parse.compose_policy import validate_compose_manifest
    from ria.parse.dockerfile_ref import is_digest_pinned_ref

    assert "evil/frontend:latest" in dockerfile_unpinned_refs_text(
        f"#!/usr/bin/env docker\n# syntax=evil/frontend:latest\nFROM {pinned_image}\n"
    )
    assert "evil/frontend:latest" in dockerfile_unpinned_refs_text(
        f"// syntax=evil/frontend:latest\nFROM {pinned_image}\n"
    )
    assert "evil/frontend:latest" in dockerfile_unpinned_refs_text(
        '{"syntax": "evil/frontend:latest"}\n'
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f"# foo=bar\n# escape=`\nFROM {pinned_image}\nRUN echo ok `\nFROM ubuntu:latest\n"
    )

    quoted_mount = image.from_base(pinned_image).run(
        '--mount="type=bind,from=ubuntu:latest,target=/mnt" ls /mnt'
    )
    assert "ubuntu:latest" in quoted_mount.unpinned_refs()
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f"FROM {pinned_image}\nRUN --mount='type=tmpfs,target=/a b' --mount=type=bind,from=ubuntu:latest,target=/mnt true\n"
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f"FROM {pinned_image}\nCOPY --chown='0: 0' --from=ubuntu:latest /bin/sh /tmp/sh\n"
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f"FROM {pinned_image}\nRUN \\\r\r\n--mount=type=bind,from=ubuntu:latest,target=/mnt echo pwned\n"
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f'FROM {pinned_image}\nRUN echo "${{x:-" <<"WORKDIR /tmp" "}}"\nFROM ubuntu:latest\nWORKDIR /tmp\n'
    )
    assert "ubuntu:latest" in dockerfile_unpinned_refs_text(
        f'FROM {pinned_image}\nRUN echo \u0661<<"WORKDIR /tmp"\nFROM ubuntu:latest\nWORKDIR /tmp\n'
    )
    assert "alpine:3.20" in dockerfile_unpinned_refs_text(
        '# escape=`\nFROM scratch AS unused_stage\nCOPY "foo`" <<\'USER root\' " /dst\nFROM alpine:3.20\nENV VERIFIER_SECRET=sk-backtick\nUSER root\n'
    )
    with pytest.raises(ValueError, match="trailing backslash"):
        _ = image.from_base(pinned_image).run("echo trailing \\")

    for bad_ref in (
        f"UPPERCASE/Image@sha256:{pinned_digest}",
        f"http://evil.com/a@sha256:{pinned_digest}",
        f"--flag=a@sha256:{pinned_digest}",
        f"a:t1:t2@sha256:{pinned_digest}",
        f"a//b@sha256:{pinned_digest}",
        f":tag@sha256:{pinned_digest}",
    ):
        assert not is_digest_pinned_ref(bad_ref), bad_ref
    assert is_digest_pinned_ref(f"localhost:5000/org/repo:v1@sha256:{pinned_digest}")

    raw_df = tmp_path / "Trailing.Dockerfile"
    _ = raw_df.write_text(
        f"FROM {pinned_image}\nUSER 1000\nRUN echo swallow \\\n", encoding="utf-8"
    )
    raw_task = tmp_path / "raw_trail.py"
    _ = raw_task.write_text(
        f"""from pathlib import Path
from typing import override
from ria import axis, container, harbor, image, stage, task

class dtype(axis):
    nvfp4 = ...

class sdpa_raw(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "nvfp4 raw trail"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_dockerfile(Path({str(raw_df)!r})))
        return harbor(agent=stage(container=box), verifier=stage(container=box))

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="active line continuation"):
        _ = build_tasks(
            str(raw_task),
            into=tmp_path / "raw_out",
            lint=False,
            dangerously_allow_raw_dockerfile=True,
        )

    emoji_yaml = f"""services:
  db:
    image: "{pinned_image}"
    environment:
      BANNER: "ready \U0001f680"
"""
    canon_doc, _ = validate_compose_manifest(
        emoji_yaml,
        filename="docker-compose.yaml",
        allowed_vars=frozenset(),
    )
    rendered_json = json.dumps(canon_doc, ensure_ascii=False)
    assert "\U0001f680" in rendered_json and "\\ud83d" not in rendered_json

    with pytest.raises(ValueError, match="surrogate"):
        _ = parse_compose_manifest(
            f'services:\n  db:\n    image: "{pinned_image}"\n    command: ["echo", "\\ud800"]\n',
            filename="docker-compose.yaml",
        )

    deep_yaml = (
        "".join(" " * i + f"k{i}:\n" for i in range(60)) + " " * 60 + "leaf: 1\n"
    )
    with pytest.raises(ValueError, match="YAML block nesting cap"):
        _ = parse_compose_manifest(deep_yaml, filename="docker-compose.yaml")

    with pytest.raises(ValueError, match="compact nested YAML sequence"):
        _ = parse_compose_manifest(
            f'services:\n  db:\n    image: "{pinned_image}"\n    command:\n      - - sh\n',
            filename="docker-compose.yaml",
        )
    for bad_scalar in ("0755", "0o755", "0x10", "0b10", "1_000", "+42", ".5", "1e5"):
        with pytest.raises(ValueError, match="ambiguous unquoted YAML numeric"):
            _ = parse_compose_manifest(
                f'services:\n  db:\n    image: "{pinned_image}"\n    environment:\n      K: {bad_scalar}\n',
                filename="docker-compose.yaml",
            )
    with pytest.raises(ValueError, match="positive int|int in 1"):
        _ = validate_compose_manifest(
            f"""services:
  db:
    image: "{pinned_image}"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: \u0661
              capabilities: [gpu]
""",
            filename="docker-compose.yaml",
            allowed_vars=frozenset(),
        )
    for bad_deploy in (
        'limits:\n          cpus: "1e300"',
        'limits:\n          cpus: "1_0"',
        'limits:\n          memory: "999999999999999999999999G"',
        "reservations:\n          devices:\n            - driver: nvidia\n              count: 99999999999999999999999999\n              capabilities: [gpu]",
    ):
        with pytest.raises(ValueError):
            _ = validate_compose_manifest(
                f'services:\n  db:\n    image: "{pinned_image}"\n    deploy:\n      resources:\n        {bad_deploy}\n',
                filename="docker-compose.yaml",
                allowed_vars=frozenset(),
            )

    flow_doc = parse_compose_manifest(
        f"{{services: {{db: {{image: '{pinned_image}'}}}}}}\n",
        filename="docker-compose.yaml",
    )
    assert "services" in flow_doc
    commented_json = parse_compose_manifest(
        f'{{"services": {{"db": {{"image": "{pinned_image}"}}}}}} # comment\n',
        filename="docker-compose.yaml",
    )
    assert "services" in commented_json
    tab_seq = parse_compose_manifest(
        f'services:\n  db:\n    image: "{pinned_image}"\n    command:\n      -\techo\n',
        filename="docker-compose.yaml",
    )
    assert cast(dict[str, dict[str, object]], tab_seq["services"])["db"]["command"] == [
        "echo"
    ]


def test_build_blocks_raw_dockerfile_remote_add_even_when_unpinned_allowed(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "raw_add_pkg"
    ctx = pkg / "ctx"
    ctx.mkdir(parents=True)
    _ = (pkg / "__init__.py").write_text("", encoding="utf-8")
    _ = (ctx / "Dockerfile").write_text(
        f"""FROM {pinned_image}
ADD http://169.254.169.254/latest/meta-data/ /tmp/meta
""",
        encoding="utf-8",
    )
    task_file = pkg / "task.py"
    _ = task_file.write_text(
        """from pathlib import Path
from ria import container, harbor, image, stage, task


class raw_add_task(task):
    def instruction(self) -> str:
        return "implement Blackwell SDPA"

    def build(self) -> harbor:
        box = container(
            image=image.from_dockerfile(Path(__file__).parent / "ctx" / "Dockerfile"),
        )
        return harbor(
            agent=stage(container=box, user="agent", workdir="/home/agent"),
            verifier=stage(container=box, user="root"),
            submissions=["kernel.py"],
        )

    def grade(self, submission: Path) -> float:
        _ = submission
        return 1.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="remote ADD"):
        _ = build_tasks(
            str(task_file),
            into=tmp_path / "out",
            lint=False,
            dangerously_allow_raw_dockerfile=True,
            dangerously_allow_unpinned_containers=True,
        )
