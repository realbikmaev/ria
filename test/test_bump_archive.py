import http.client
import io
import os
import stat
import urllib.request
from pathlib import Path
from typing import Self, cast

import pytest

from ria.parse.agent_lock import (
    antigravity_binary_sha256,
    antigravity_sha256,
    antigravity_version,
    claude_code_sha256,
    claude_code_version,
    codex_binary_sha256,
    codex_sha256,
    codex_version,
)
from tool import bump_agents, bump_archive, bump_file, bump_lock


def make_tar_gz_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, payload in entries:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def test_fetch_verified_tarball_streams_and_rejects_tar_bombs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gzip
    import hashlib
    import tarfile

    asset_url = (
        "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex.tar.gz"
    )

    def forbid_getmembers(self: tarfile.TarFile) -> list[tarfile.TarInfo]:
        _ = self
        raise AssertionError("getmembers() must not be called on untrusted tarballs")

    monkeypatch.setattr(
        tarfile.TarFile,
        "getmembers",
        forbid_getmembers,
    )

    def serve_bytes(payload: bytes) -> None:
        def fake_open(
            req: urllib.request.Request, *, timeout: float = 30.0
        ) -> http.client.HTTPResponse:
            _ = (req, timeout)

            class fake_resp:
                def __init__(self) -> None:
                    self.status: int = 200
                    self.headers: dict[str, str] = {"Content-Length": str(len(payload))}
                    self.offset: int = 0

                def __enter__(self) -> Self:
                    return self

                def __exit__(self, *args: object) -> None:
                    _ = args

                def read(self, size: int = -1) -> bytes:
                    if size < 0:
                        out = payload[self.offset :]
                        self.offset = len(payload)
                        return out
                    out = payload[self.offset : self.offset + size]
                    self.offset += len(out)
                    return out

            return cast(http.client.HTTPResponse, cast(object, fake_resp()))

        def fake_build_opener(**kwargs: object) -> urllib.request.OpenerDirector:
            _ = kwargs
            return cast(
                urllib.request.OpenerDirector,
                cast(
                    object,
                    type(
                        "op",
                        (),
                        {"open": staticmethod(fake_open)},
                    )(),
                ),
            )

        monkeypatch.setattr(
            bump_archive,
            "build_strict_opener",
            fake_build_opener,
        )

    valid_bin = b"#!/bin/sh\necho ok\n"
    valid_tar = make_tar_gz_bytes([("codex", valid_bin)])
    serve_bytes(valid_tar)
    got_sha = bump_archive.fetch_verified_tarball_member_sha256(
        asset_url,
        expected_tarball_sha256=hashlib.sha256(valid_tar).hexdigest(),
        member_name="codex",
        label="codex x86_64",
    )
    assert got_sha == hashlib.sha256(valid_bin).hexdigest()

    bomb_entries = [("codex", valid_bin)] + [(f"junk-{idx}", b"") for idx in range(500)]
    bomb_tar = make_tar_gz_bytes(bomb_entries)
    serve_bytes(bomb_tar)
    with pytest.raises(ValueError, match="must contain exactly 1 member"):
        _ = bump_archive.fetch_verified_tarball_member_sha256(
            asset_url,
            expected_tarball_sha256=hashlib.sha256(bomb_tar).hexdigest(),
            member_name="codex",
            label="codex x86_64",
        )

    padded_raw = io.BytesIO()
    with tarfile.open(fileobj=padded_raw, mode="w:") as raw_archive:
        info = tarfile.TarInfo(name="codex")
        info.size = len(valid_bin)
        raw_archive.addfile(info, io.BytesIO(valid_bin))
    padded_gz = gzip.compress(padded_raw.getvalue() + (b"\x00" * 16_384))
    serve_bytes(padded_gz)
    monkeypatch.setattr(
        bump_archive,
        "max_tar_metadata_bytes",
        2048,
    )
    with pytest.raises(ValueError, match="decompressed tarball exceeded cap"):
        _ = bump_archive.fetch_verified_tarball_member_sha256(
            asset_url,
            expected_tarball_sha256=hashlib.sha256(padded_gz).hexdigest(),
            member_name="codex",
            label="codex x86_64",
            max_bytes=1024,
        )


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
    ver, digests, urls, cs_url, cs_digest = bump_agents.parse_github_release(
        gh_payload,
        expected_assets=dict(bump_lock.codex_targets),
        tag_prefix="rust-v",
        label="codex",
    )
    assert ver == "0.180.0"
    assert digests == {"x86_64": "1" * 64}
    assert set(urls) == {"x86_64", "aarch64"}
    assert cs_url is None
    assert cs_digest is None

    agent_py = Path(__file__).resolve().parents[1] / "ria" / "parse" / "agent_lock.py"
    original = agent_py.read_text(encoding="utf-8")
    agy_bin_digests = {
        target: antigravity_binary_sha256[pair]
        for pair, (target, _) in antigravity_sha256.items()
    }
    current_releases = (
        bump_file.agent_release(version=claude_code_version, digests=claude_digests),
        bump_file.agent_release(
            version=codex_version,
            digests=dict(codex_sha256),
            binary_digests=dict(codex_binary_sha256),
        ),
        bump_file.agent_release(
            version=antigravity_version,
            digests={target: sha for _, (target, sha) in antigravity_sha256.items()},
            binary_digests=dict(agy_bin_digests),
        ),
    )
    round_tripped = bump_lock.update_agent_lock_source(
        original,
        claude=current_releases[0],
        codex=current_releases[1],
        agy=current_releases[2],
    )
    assert round_tripped == original

    bumped_releases = (
        bump_file.agent_release(
            version="2.2.0",
            digests={plat: "c" * 64 for plat in claude_digests},
        ),
        bump_file.agent_release(
            version="0.180.0",
            digests={"x86_64": "d" * 64, "aarch64": "e" * 64},
            binary_digests={"x86_64": "1" * 64, "aarch64": "2" * 64},
        ),
        bump_file.agent_release(
            version="1.6.0",
            digests={target: "f" * 64 for _, (target, _) in antigravity_sha256.items()},
            binary_digests={
                target: "3" * 64 for _, (target, _) in antigravity_sha256.items()
            },
        ),
    )
    copy_agent = tmp_path / "agent.py"
    _ = copy_agent.write_text(original, encoding="utf-8")
    copy_agent.chmod(0o640)

    def fake_current(
        *, allow_tofu: bool = False
    ) -> tuple[
        bump_file.agent_release,
        bump_file.agent_release,
        bump_file.agent_release,
    ]:
        _ = allow_tofu
        return current_releases

    def fake_bumped(
        *, allow_tofu: bool = False
    ) -> tuple[
        bump_file.agent_release,
        bump_file.agent_release,
        bump_file.agent_release,
    ]:
        _ = allow_tofu
        return bumped_releases

    monkeypatch.setattr(
        bump_agents,
        "fetch_latest_releases",
        fake_current,
    )
    assert bump_agents.main(["--check", "--agent-file", str(copy_agent)]) == 0
    assert "up to date" in capsys.readouterr().out

    monkeypatch.setattr(
        bump_agents,
        "fetch_latest_releases",
        fake_bumped,
    )
    assert bump_agents.main(["--check", "--agent-file", str(copy_agent)]) == 1
    assert "updates available" in capsys.readouterr().out
    assert copy_agent.read_text(encoding="utf-8") == original

    assert bump_agents.main(["--agent-file", str(copy_agent)]) == 0
    assert "updated" in capsys.readouterr().out
    assert stat.S_IMODE(os.lstat(copy_agent).st_mode) == 0o640
    new_text = copy_agent.read_text(encoding="utf-8")
    assert 'claude_code_version = "2.2.0"' in new_text
    assert 'codex_version = "0.180.0"' in new_text
    assert 'antigravity_version = "1.6.0"' in new_text
    assert "c" * 64 in new_text
    assert "d" * 64 in new_text
    assert "f" * 64 in new_text

    with pytest.raises(ValueError, match="invalid claude-code version"):
        _ = bump_lock.validate_version("bad-ver", label="claude-code")
    with pytest.raises(ValueError, match="invalid codex sha256"):
        _ = bump_lock.validate_sha256("not-a-sha", label="codex")
