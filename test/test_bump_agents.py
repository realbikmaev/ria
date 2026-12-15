from pathlib import Path

import pytest

from ria.agent import (
    antigravity_sha256,
    antigravity_version,
    claude_code_sha256,
    claude_code_version,
    codex_sha256,
    codex_version,
)
from tools import bump_agents


def test_bump_agents_parsers_rewriter_and_check_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude_digests = {plat: sha for _, (plat, sha) in claude_code_sha256.items()}
    manifest: dict[str, object] = {
        "platforms": {plat: {"checksum": sha} for plat, sha in claude_digests.items()}
    }
    assert bump_agents.parse_claude_manifest(manifest) == claude_digests

    with pytest.raises(ValueError, match="missing platform"):
        _ = bump_agents.parse_claude_manifest(
            {"platforms": {"linux-x64": {"checksum": "a" * 64}}}
        )

    checksums = bump_agents.parse_checksums_text(
        f"""
{"a" * 64}  agy_cli_linux_x64.tar.gz
{"b" * 64} *dist/agy_cli_linux_arm64.tar.gz
"""
    )
    assert checksums == {
        "agy_cli_linux_x64.tar.gz": "a" * 64,
        "agy_cli_linux_arm64.tar.gz": "b" * 64,
    }

    gh_payload: dict[str, object] = {
        "tag_name": "rust-v0.180.0",
        "assets": [
            {
                "name": "codex-x86_64-unknown-linux-musl.tar.gz",
                "browser_download_url": "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex-x86_64-unknown-linux-musl.tar.gz",
                "digest": f"sha256:{'1' * 64}",
            },
            {
                "name": "codex-aarch64-unknown-linux-musl.tar.gz",
                "browser_download_url": "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex-aarch64-unknown-linux-musl.tar.gz",
            },
        ],
    }
    ver, digests, urls, cs_url = bump_agents.parse_github_release(
        gh_payload,
        expected_assets=dict(bump_agents.codex_targets),
        tag_prefix="rust-v",
        label="codex",
    )
    assert ver == "0.180.0"
    assert digests == {"x86_64": "1" * 64}
    assert set(urls) == {"x86_64", "aarch64"}
    assert cs_url is None

    agent_py = Path(__file__).resolve().parents[1] / "ria" / "agent.py"
    original = agent_py.read_text(encoding="utf-8")
    current_releases = (
        bump_agents.agent_release(version=claude_code_version, digests=claude_digests),
        bump_agents.agent_release(version=codex_version, digests=dict(codex_sha256)),
        bump_agents.agent_release(
            version=antigravity_version,
            digests={target: sha for _, (target, sha) in antigravity_sha256.items()},
        ),
    )
    round_tripped = bump_agents.update_agent_lock_source(
        original,
        claude=current_releases[0],
        codex=current_releases[1],
        agy=current_releases[2],
    )
    assert round_tripped == original

    bumped_releases = (
        bump_agents.agent_release(
            version="2.2.0",
            digests={plat: "c" * 64 for plat in claude_digests},
        ),
        bump_agents.agent_release(
            version="0.180.0",
            digests={"x86_64": "d" * 64, "aarch64": "e" * 64},
        ),
        bump_agents.agent_release(
            version="1.6.0",
            digests={target: "f" * 64 for _, (target, _) in antigravity_sha256.items()},
        ),
    )
    copy_agent = tmp_path / "agent.py"
    _ = copy_agent.write_text(original, encoding="utf-8")

    def fake_current() -> tuple[
        bump_agents.agent_release,
        bump_agents.agent_release,
        bump_agents.agent_release,
    ]:
        return current_releases

    def fake_bumped() -> tuple[
        bump_agents.agent_release,
        bump_agents.agent_release,
        bump_agents.agent_release,
    ]:
        return bumped_releases

    monkeypatch.setattr(bump_agents, "fetch_latest_releases", fake_current)
    assert bump_agents.main(["--check", "--agent-file", str(copy_agent)]) == 0
    assert "up to date" in capsys.readouterr().out

    monkeypatch.setattr(bump_agents, "fetch_latest_releases", fake_bumped)
    assert bump_agents.main(["--check", "--agent-file", str(copy_agent)]) == 1
    assert "updates available" in capsys.readouterr().out
    assert copy_agent.read_text(encoding="utf-8") == original

    assert bump_agents.main(["--agent-file", str(copy_agent)]) == 0
    assert "updated" in capsys.readouterr().out
    new_text = copy_agent.read_text(encoding="utf-8")
    assert 'claude_code_version = "2.2.0"' in new_text
    assert 'codex_version = "0.180.0"' in new_text
    assert 'antigravity_version = "1.6.0"' in new_text
    assert "c" * 64 in new_text
    assert "d" * 64 in new_text
    assert "f" * 64 in new_text

    with pytest.raises(ValueError, match="invalid claude-code version"):
        _ = bump_agents.validate_version("bad-ver", label="claude-code")
    with pytest.raises(ValueError, match="invalid codex sha256"):
        _ = bump_agents.validate_sha256("not-a-sha", label="codex")
