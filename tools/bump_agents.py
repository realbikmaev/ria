import argparse
import hashlib
import http.client
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

version_re = re.compile(r"[0-9]+(?:\.[0-9]+){2}(?:-[A-Za-z0-9.]+)?")
sha256_re = re.compile(r"[0-9a-f]{64}")
checksum_line_re = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(\S+)\s*$")
request_timeout_sec = 30
stream_chunk_bytes = 65_536
max_json_bytes = 2 * 1024 * 1024
user_agent = "ria-bump-agents"

claude_latest_url = "https://downloads.claude.ai/claude-code-releases/latest"
claude_manifest_template = (
    "https://downloads.claude.ai/claude-code-releases/{version}/manifest.json"
)
claude_binary_template = (
    "https://downloads.claude.ai/claude-code-releases/{version}/{plat}/claude"
)
codex_release_url = "https://api.github.com/repos/openai/codex/releases/latest"
agy_release_url = (
    "https://api.github.com/repos/google-antigravity/antigravity-cli/releases/latest"
)

claude_targets: tuple[tuple[str, str, str], ...] = (
    ("x86_64", "glibc", "linux-x64"),
    ("aarch64", "glibc", "linux-arm64"),
    ("x86_64", "musl", "linux-x64-musl"),
    ("aarch64", "musl", "linux-arm64-musl"),
)
codex_targets: tuple[tuple[str, str], ...] = (
    ("x86_64", "codex-x86_64-unknown-linux-musl.tar.gz"),
    ("aarch64", "codex-aarch64-unknown-linux-musl.tar.gz"),
)
agy_targets: tuple[tuple[str, str, str, str], ...] = (
    ("x86_64", "glibc", "x64", "agy_cli_linux_x64.tar.gz"),
    ("aarch64", "glibc", "arm64", "agy_cli_linux_arm64.tar.gz"),
    ("x86_64", "musl", "x64_musl", "agy_cli_linux_x64_musl.tar.gz"),
    ("aarch64", "musl", "arm64_musl", "agy_cli_linux_arm64_musl.tar.gz"),
)


@dataclass(frozen=True, slots=True)
class agent_release:
    version: str
    digests: dict[str, str]


def validate_https_url(url: str) -> str:
    if not url.startswith("https://") or any(ch.isspace() for ch in url):
        raise ValueError(f"expected clean https URL, got {url!r}")
    return url


def validate_version(raw: str, *, label: str) -> str:
    cleaned = raw.strip()
    if not version_re.fullmatch(cleaned):
        raise ValueError(f"invalid {label} version: {raw!r}")
    return cleaned


def validate_sha256(raw: str, *, label: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned.startswith("sha256:"):
        cleaned = cleaned.removeprefix("sha256:")
    if not sha256_re.fullmatch(cleaned):
        raise ValueError(f"invalid {label} sha256 digest: {raw!r}")
    return cleaned


def build_request(url: str) -> urllib.request.Request:
    safe_url = validate_https_url(url)
    headers = {"User-Agent": user_agent}
    if safe_url.startswith("https://api.github.com/"):
        headers["Accept"] = "application/vnd.github+json"
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(safe_url, headers=headers)


def fetch_text(url: str) -> str:
    req = build_request(url)
    with cast(
        http.client.HTTPResponse,
        urllib.request.urlopen(req, timeout=request_timeout_sec),
    ) as resp:
        data = resp.read(max_json_bytes + 1)
    if len(data) > max_json_bytes:
        raise ValueError(f"response from {url} exceeded {max_json_bytes} bytes")
    return data.decode("utf-8")


def fetch_json_object(url: str) -> dict[str, object]:
    raw = cast(object, json.loads(fetch_text(url)))
    match raw:
        case dict():
            return cast(dict[str, object], raw)
        case _:
            raise ValueError(f"expected JSON object from {url}")


def fetch_sha256(url: str) -> str:
    req = build_request(url)
    hasher = hashlib.sha256()
    with cast(
        http.client.HTTPResponse,
        urllib.request.urlopen(req, timeout=request_timeout_sec),
    ) as resp:
        while True:
            chunk = resp.read(stream_chunk_bytes)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_claude_manifest(payload: Mapping[str, object]) -> dict[str, str]:
    raw_platforms = payload.get("platforms")
    match raw_platforms:
        case Mapping():
            platforms = cast(Mapping[str, object], raw_platforms)
        case _:
            raise ValueError("claude-code manifest missing 'platforms' mapping")
    digests: dict[str, str] = {}
    for _, _, plat in claude_targets:
        raw_entry = platforms.get(plat)
        match raw_entry:
            case Mapping():
                entry = cast(Mapping[str, object], raw_entry)
            case _:
                raise ValueError(f"claude-code manifest missing platform {plat!r}")
        raw_sum = entry.get("checksum")
        match raw_sum:
            case str():
                digests[plat] = validate_sha256(raw_sum, label=f"claude-code {plat}")
            case _:
                raise ValueError(f"claude-code manifest missing checksum for {plat!r}")
    return digests


def parse_checksums_text(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in text.splitlines():
        matched = checksum_line_re.match(line)
        if matched is None:
            continue
        digest = matched.group(1).lower()
        filename = Path(matched.group(2)).name
        found[filename] = digest
    return found


def parse_github_release(
    payload: Mapping[str, object],
    *,
    expected_assets: Mapping[str, str],
    tag_prefix: str,
    label: str,
) -> tuple[str, dict[str, str], dict[str, str], str | None]:
    raw_tag = payload.get("tag_name")
    if not isinstance(raw_tag, str) or not raw_tag.strip():
        raise ValueError(f"{label} GitHub release missing tag_name")
    tag = raw_tag.strip()
    if tag_prefix:
        if not tag.startswith(tag_prefix):
            raise ValueError(
                f"{label} release tag {tag!r} missing expected prefix {tag_prefix!r}"
            )
        version = validate_version(tag.removeprefix(tag_prefix), label=label)
    else:
        version = validate_version(tag.removeprefix("v"), label=label)

    raw_assets = payload.get("assets")
    match raw_assets:
        case list():
            assets_list = cast(list[object], raw_assets)
        case _:
            raise ValueError(f"{label} GitHub release missing assets list")

    by_filename = {filename: key for key, filename in expected_assets.items()}
    digests: dict[str, str] = {}
    download_urls: dict[str, str] = {}
    checksums_url: str | None = None
    for item in assets_list:
        if not isinstance(item, Mapping):
            continue
        asset = cast(Mapping[str, object], item)
        name = asset.get("name")
        url = asset.get("browser_download_url")
        if not isinstance(name, str) or not isinstance(url, str):
            continue
        lower_name = name.lower()
        if "checksum" in lower_name or lower_name.endswith(".sha256"):
            checksums_url = validate_https_url(url)
        key = by_filename.get(name)
        if key is None:
            continue
        download_urls[key] = validate_https_url(url)
        raw_digest = asset.get("digest")
        if isinstance(raw_digest, str) and raw_digest.strip():
            digests[key] = validate_sha256(raw_digest, label=f"{label} {name}")
    return version, digests, download_urls, checksums_url


def fetch_claude_release() -> agent_release:
    version = validate_version(fetch_text(claude_latest_url), label="claude-code")
    manifest_url = claude_manifest_template.format(version=version)
    try:
        digests = parse_claude_manifest(fetch_json_object(manifest_url))
    except (urllib.error.URLError, ValueError, json.JSONDecodeError):
        digests = {
            plat: fetch_sha256(
                claude_binary_template.format(version=version, plat=plat)
            )
            for _, _, plat in claude_targets
        }
    return agent_release(version=version, digests=digests)


def fetch_github_agent_release(
    url: str,
    *,
    expected_assets: Mapping[str, str],
    tag_prefix: str,
    label: str,
) -> agent_release:
    payload = fetch_json_object(url)
    version, digests, download_urls, checksums_url = parse_github_release(
        payload,
        expected_assets=expected_assets,
        tag_prefix=tag_prefix,
        label=label,
    )
    if len(digests) < len(expected_assets) and checksums_url is not None:
        checksum_map = parse_checksums_text(fetch_text(checksums_url))
        for key, filename in expected_assets.items():
            if key not in digests and filename in checksum_map:
                digests[key] = validate_sha256(
                    checksum_map[filename], label=f"{label} {filename}"
                )
    for key, filename in expected_assets.items():
        if key in digests:
            continue
        asset_url = download_urls.get(key)
        if asset_url is None:
            raise ValueError(f"{label} release {version} missing asset {filename!r}")
        digests[key] = validate_sha256(
            fetch_sha256(asset_url), label=f"{label} {filename}"
        )
    return agent_release(version=version, digests=digests)


def render_lock_section(
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> str:
    claude_ver = validate_version(claude.version, label="claude-code")
    codex_ver = validate_version(codex.version, label="codex")
    agy_ver = validate_version(agy.version, label="antigravity-cli")

    claude_entries = "\n".join(
        f'''    ("{arch}", "{libc}"): (
        "{plat}",
        "{validate_sha256(claude.digests[plat], label=f"claude-code {plat}")}",
    ),'''
        for arch, libc, plat in claude_targets
    )
    codex_entries = "\n".join(
        f'    "{arch}": "{validate_sha256(codex.digests[arch], label=f"codex {arch}")}",'
        for arch, _ in codex_targets
    )
    agy_entries = "\n".join(
        f'''    ("{arch}", "{libc}"): (
        "{target}",
        "{validate_sha256(agy.digests[target], label=f"antigravity-cli {target}")}",
    ),'''
        for arch, libc, target, _ in agy_targets
    )
    return f'''claude_code_version = "{claude_ver}"
claude_code_sha256: dict[tuple[str, str], tuple[str, str]] = {{
{claude_entries}
}}

codex_version = "{codex_ver}"
codex_sha256: dict[str, str] = {{
{codex_entries}
}}

antigravity_version = "{agy_ver}"
antigravity_sha256: dict[tuple[str, str], tuple[str, str]] = {{
{agy_entries}
}}'''


def update_agent_lock_source(
    source: str,
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> str:
    start_marker = "claude_code_version = "
    end_marker = "\n\nagent_lock:"
    start_idx = source.find(start_marker)
    if start_idx < 0:
        raise ValueError("ria/agent.py missing claude_code_version anchor")
    end_idx = source.find(end_marker, start_idx)
    if end_idx < 0:
        raise ValueError("ria/agent.py missing agent_lock anchor")
    rendered = render_lock_section(claude=claude, codex=codex, agy=agy)
    return source[:start_idx] + rendered + source[end_idx:]


def fetch_latest_releases() -> tuple[agent_release, agent_release, agent_release]:
    claude = fetch_claude_release()
    codex = fetch_github_agent_release(
        codex_release_url,
        expected_assets=dict(codex_targets),
        tag_prefix="rust-v",
        label="codex",
    )
    agy = fetch_github_agent_release(
        agy_release_url,
        expected_assets={target: filename for _, _, target, filename in agy_targets},
        tag_prefix="",
        label="antigravity-cli",
    )
    return claude, codex, agy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Update pinned agent CLI versions and SHA-256 digests in ria/agent.py."
    )
    _ = parser.add_argument(
        "--check",
        action="store_true",
        help="Check for newer agent releases without modifying ria/agent.py.",
    )
    _ = parser.add_argument(
        "--agent-file",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "ria" / "agent.py",
        help="Path to ria/agent.py.",
    )
    ns = parser.parse_args(argv)
    agent_file = cast(Path, ns.agent_file)
    check_only = cast(bool, ns.check)

    current_source = agent_file.read_text(encoding="utf-8")
    claude, codex, agy = fetch_latest_releases()
    updated_source = update_agent_lock_source(
        current_source, claude=claude, codex=codex, agy=agy
    )
    summary = f"claude-code={claude.version} codex={codex.version} antigravity-cli={agy.version}"
    if updated_source == current_source:
        print(f"up to date ({summary})")
        return 0
    if check_only:
        print(f"updates available ({summary})")
        return 1
    _ = agent_file.write_text(updated_source, encoding="utf-8")
    print(f"updated {agent_file} ({summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
