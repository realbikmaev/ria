import time
from pathlib import Path

import pytest

from ria import build_tasks, stage_qa_task
from ria.parse.dockerfile_check import dockerfile_unpinned_refs_text
from ria.qa.redact_docker import sanitize_dockerfile_text
from test.sec_helpers import pinned_image


def test_qa_dockerfile_sanitizer_arg_escape_dos_sidecar_and_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dos_payload = "RUN" + " <<A" * 1000 + "\n" + "x\n" * 2000
    t0 = time.monotonic()
    _, dos_changed = sanitize_dockerfile_text(
        dos_payload,
        rel_label="tests/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=True,
        redacted=[],
    )
    assert dos_changed is True
    assert time.monotonic() - t0 < 1.0
    assert dockerfile_unpinned_refs_text(dos_payload) == ("<unterminated heredoc>",)

    qa_cases = [
        ("ARG VERIFIER_TOKEN=dummy-arg-1234\n", "dummy-arg-1234"),
        ("ONBUILD ARG OB_TOKEN=dummy-ob-arg-1235\n", "dummy-ob-arg-1235"),
        ("ARG A=dummy-a-1234 B=dummy-b-5678\n", "dummy-b-5678"),
        ("ENV DUMMY_SPLIT=dummy-part1\\\npart2-5678\n", "dummy-part1part2-5678"),
        ("# escape=`\nENV DUMMY_BS=dummy-bs-3333\\\n", "dummy-bs-3333\\"),
        ('# escape=`\nENV DUMMY_QBS="dummy-qbs-4444\\"\n', "dummy-qbs-4444\\"),
        ("ENV DUMMY_EOF=dummy-eof-6666\\\n", "dummy-eof-6666"),
        (
            "RUN !((0<<EOF)) || true\nENV DUMMY_BANG=dummy-bang-7777\nRUN <<EOF\ntrue\nEOF\n",
            "dummy-bang-7777",
        ),
        ("ENV X=it's-dummy-9999\n", "it's-dummy-9999"),
        (
            "# check=skip=all\n# escape=`\nRUN true # \\\nENV CHECK_SEC=dummy-chk-8888\n",
            "dummy-chk-8888",
        ),
    ]
    for df_text, secret in qa_cases:
        redacted: list[tuple[str, str]] = []
        rendered, changed = sanitize_dockerfile_text(
            df_text,
            rel_label="tests/Dockerfile",
            strip_dotenv_copy=True,
            redact_env=True,
            redacted=redacted,
        )
        assert changed is True, df_text
        assert secret not in rendered, (df_text, rendered)
        assert any(val == secret for _, val in redacted), (df_text, redacted)

    monkeypatch.setenv("SIDECAR_DUMMY_TOKEN", "dummy-sidecar-secret-1234")
    sidecar_mod = tmp_path / "sidecar_secret_sdpa.py"
    _ = sidecar_mod.write_text(
        f"""import os
from pathlib import Path
from ria import container, harbor, image, sidecar, stage, task

class sidecar_secret_sdpa_task(task):
    dtype: str = "nvfp4"

    def instruction(self) -> str:
        return "implement nvfp4 sdpa"

    def grade(self, out: Path) -> float:
        _ = out
        return 1.0

    def build(self) -> harbor:
        return harbor(
            agent=stage(
                container=container(
                    image=image.from_base({pinned_image!r}).env(
                        AGENT_PUBLIC="keep-visible-1234"
                    )
                ),
                sidecars={{
                    "api": sidecar(
                        image=image.from_base({pinned_image!r}).env(
                            SIDECAR_TOKEN=os.environ.get("SIDECAR_DUMMY_TOKEN", "")
                        ),
                        command=["sleep", "infinity"],
                    )
                }},
            ),
            verifier=stage(
                container=container(image=image.from_base({pinned_image!r}))
            ),
        )
""",
        encoding="utf-8",
    )
    built_root = tmp_path / "built"
    result = build_tasks(
        str(sidecar_mod),
        into=built_root,
        lint=False,
    )
    task_dir = result.written[0]
    qa_dir = stage_qa_task(task_dir, tmp_path / "qa")
    sidecar_mirror = (
        qa_dir
        / "environment"
        / "task"
        / "environment"
        / "sidecar"
        / "api"
        / "Dockerfile"
    ).read_text(encoding="utf-8")
    agent_mirror = (
        qa_dir / "environment" / "task" / "environment" / "Dockerfile"
    ).read_text(encoding="utf-8")
    assert "dummy-sidecar-secret-1234" not in sidecar_mirror
    assert "keep-visible-1234" in agent_mirror

    _ = (task_dir / "tests" / "extra.Dockerfile").write_text(
        f"FROM {pinned_image}\nENV EXTRA_SECRET=dummy-case-secret-4321\n",
        encoding="utf-8",
    )
    qa_case_dir = stage_qa_task(task_dir, tmp_path / "qa_case")
    extra_mirror = (
        qa_case_dir / "environment" / "task" / "tests" / "extra.Dockerfile"
    ).read_text(encoding="utf-8")
    assert "dummy-case-secret-4321" not in extra_mirror

    _ = (task_dir / "tests" / "Dockerfile").write_text(
        f"FROM {pinned_image}\n" + "# pad\n" * 60_000,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exceeds max_bytes limit"):
        _ = stage_qa_task(task_dir, tmp_path / "qa_big")
