import argparse
import http.client
import json
import re
import sys
import tokenize
import urllib.error
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ria.core.terminal import sanitize_terminal_text
from tool.bump_archive import populate_tarball_binary_digests
from tool.bump_file import (
    agent_release,
    atomic_write_text,
    bump_options,
    close_pinned_agent_file,
    open_pinned_agent_file,
    pinned_agent_file,
)
from tool.bump_http import fetch_json_object, fetch_sha256, fetch_text
from tool.bump_lock import (
    agy_targets,
    check_lock_policy,
    claude_targets,
    codex_targets,
    extract_current_lock,
    has_release_changes,
    update_agent_lock_source,
    validate_sha256,
    validate_version,
)
from tool.bump_url import (
    agy_release_url,
    ascii_del,
    ascii_space,
    claude_binary_template,
    claude_latest_url,
    claude_manifest_template,
    claude_url_prefixes,
    codex_release_url,
    github_repo_slugs,
    validate_https_url,
)

checksum_line_re = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(\S+)\s*$")


def can_backfill_digest(
    key: str,
    filename: str,
    digests: Mapping[str, str],
    checksum_map: Mapping[str, str],
) -> bool:
    return key not in digests and filename in checksum_map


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


def has_all_expected_digests(
    digests: Mapping[str, str], expected_assets: Mapping[str, str]
) -> bool:
    return len(digests) >= len(expected_assets)


def fill_missing_digests_from_checksums(
    digests: dict[str, str],
    *,
    expected_assets: Mapping[str, str],
    checksums_url: str,
    checksums_digest: str,
    download_prefix: str,
    label: str,
) -> None:
    if has_all_expected_digests(digests, expected_assets):
        return
    checksum_map = parse_checksums_text(
        fetch_text(
            checksums_url,
            allowed_prefixes=(download_prefix,),
            allow_redirect_hosts=True,
            bearer_prefix=None,
            expected_sha256=checksums_digest,
        )
    )
    for key, filename in expected_assets.items():
        if can_backfill_digest(
            key,
            filename,
            digests,
            checksum_map,
        ):
            digests[key] = validate_sha256(
                checksum_map[filename], label=f"{label} {filename}"
            )


def has_authenticated_checksums(
    checksums_url: str | None,
    checksums_digest: str | None,
) -> bool:
    return checksums_url is not None and checksums_digest is not None


def should_select_checksum_asset(
    *,
    current_url: str | None,
    current_digest: str | None,
    candidate_digest: str | None,
) -> bool:
    return current_digest is None and (
        candidate_digest is not None or current_url is None
    )


def is_unsafe_asset_name(name: str) -> bool:
    return (
        not name
        or "/" in name
        or "\\" in name
        or name in {".", ".."}
        or any(
            ch.isspace() or ord(ch) < ascii_space or ord(ch) == ascii_del for ch in name
        )
    )


def validate_release_asset_url(
    url: str,
    *,
    repo_slug: str,
    tag: str,
    name: str,
    label: str,
) -> str:
    if is_unsafe_asset_name(name):
        raise ValueError(f"{label} release contains unsafe asset name {name!r}")
    download_prefix = f"https://github.com/{repo_slug}/releases/download/"
    safe_url = validate_https_url(
        url,
        allowed_prefixes=(download_prefix,),
        allow_redirect_hosts=False,
    )
    expected_url = f"{download_prefix}{tag}/{name}"
    if safe_url != expected_url:
        raise ValueError(
            f"{label} asset {name!r} download URL mismatch: expected {expected_url!r}, got {safe_url!r}"
        )
    return safe_url


def is_checksum_asset_name(lower_name: str) -> bool:
    return "checksum" in lower_name or lower_name.endswith(".sha256")


def parse_github_release(
    payload: Mapping[str, object],
    *,
    expected_assets: Mapping[str, str],
    tag_prefix: str,
    label: str,
    repo_slug: str | None = None,
) -> tuple[str, dict[str, str], dict[str, str], str | None, str | None]:
    resolved_slug = repo_slug or github_repo_slugs.get(label)
    if resolved_slug is None:
        raise ValueError(f"unknown GitHub repo slug for {label!r}")
    raw_tag = payload.get("tag_name")
    match raw_tag:
        case str() if raw_tag.strip():
            tag = raw_tag.strip()
        case _:
            raise ValueError(f"{label} GitHub release missing tag_name")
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
    checksums_digest: str | None = None
    for item in assets_list:
        if not isinstance(item, Mapping):
            continue
        asset = cast(Mapping[str, object], item)
        match (asset.get("name"), asset.get("browser_download_url")):
            case (str() as name, str() as url):
                pass
            case _:
                continue
        lower_name = name.lower()
        if is_checksum_asset_name(lower_name):
            checked_csum_url = validate_release_asset_url(
                url,
                repo_slug=resolved_slug,
                tag=tag,
                name=name,
                label=label,
            )
            raw_csum_digest = asset.get("digest")
            match raw_csum_digest:
                case str() if raw_csum_digest.strip():
                    candidate_digest: str | None = validate_sha256(
                        raw_csum_digest, label=f"{label} {name}"
                    )
                case _:
                    candidate_digest = None
            if should_select_checksum_asset(
                current_url=checksums_url,
                current_digest=checksums_digest,
                candidate_digest=candidate_digest,
            ):
                checksums_url = checked_csum_url
                checksums_digest = candidate_digest
        key = by_filename.get(name)
        if key is None:
            continue
        download_urls[key] = validate_release_asset_url(
            url,
            repo_slug=resolved_slug,
            tag=tag,
            name=name,
            label=label,
        )
        raw_digest = asset.get("digest")
        match raw_digest:
            case str() if raw_digest.strip():
                digests[key] = validate_sha256(raw_digest, label=f"{label} {name}")
            case _:
                pass
    return version, digests, download_urls, checksums_url, checksums_digest


def fetch_github_agent_release(
    url: str,
    *,
    expected_assets: Mapping[str, str],
    tag_prefix: str,
    label: str,
    allow_tofu: bool = False,
    repo_slug: str | None = None,
) -> agent_release:
    resolved_slug = repo_slug or github_repo_slugs.get(label)
    if resolved_slug is None:
        raise ValueError(f"unknown GitHub repo slug for {label!r}")
    api_prefix = f"https://api.github.com/repos/{resolved_slug}/releases/"
    download_prefix = f"https://github.com/{resolved_slug}/releases/download/"
    payload = fetch_json_object(
        url,
        allowed_prefixes=(api_prefix,),
        allow_redirect_hosts=False,
        bearer_prefix=api_prefix,
    )
    version, digests, download_urls, checksums_url, checksums_digest = (
        parse_github_release(
            payload,
            expected_assets=expected_assets,
            tag_prefix=tag_prefix,
            label=label,
            repo_slug=resolved_slug,
        )
    )
    if has_authenticated_checksums(checksums_url, checksums_digest):
        assert checksums_url is not None
        assert checksums_digest is not None
        fill_missing_digests_from_checksums(
            digests,
            expected_assets=expected_assets,
            checksums_url=checksums_url,
            checksums_digest=checksums_digest,
            download_prefix=download_prefix,
            label=label,
        )
    for key, filename in expected_assets.items():
        if key in digests:
            continue
        asset_url = download_urls.get(key)
        if asset_url is None:
            raise ValueError(f"{label} release {version} missing asset {filename!r}")
        if not allow_tofu:
            raise ValueError(
                f"{label} release {version} asset {filename!r} has no upstream digest or authenticated checksum file; pass --allow-tofu to hash downloaded binary directly"
            )
        print(
            f"WARNING: --allow-tofu enabled; hashing {label} {version} {filename} directly",
            file=sys.stderr,
        )
        digests[key] = validate_sha256(
            fetch_sha256(
                asset_url,
                allowed_prefixes=(download_prefix,),
                allow_redirect_hosts=True,
            ),
            label=f"{label} {filename}",
        )
    return agent_release(
        version=version,
        digests=digests,
        download_urls=download_urls,
    )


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


def fetch_claude_release(*, allow_tofu: bool = False) -> agent_release:
    version = validate_version(
        fetch_text(
            claude_latest_url,
            allowed_prefixes=claude_url_prefixes,
            allow_redirect_hosts=False,
        ),
        label="claude-code",
    )
    manifest_url = claude_manifest_template.format(version=version)
    try:
        digests = parse_claude_manifest(
            fetch_json_object(
                manifest_url,
                allowed_prefixes=claude_url_prefixes,
                allow_redirect_hosts=False,
            )
        )
    except (urllib.error.URLError, ValueError, json.JSONDecodeError) as err:
        safe_err = sanitize_terminal_text(str(err))
        if not allow_tofu:
            raise ValueError(
                f"claude-code manifest fetch/validation failed ({safe_err}); pass --allow-tofu to hash downloaded binaries directly"
            ) from err
        print(
            f"WARNING: --allow-tofu enabled; hashing claude-code {version} binaries directly after manifest error: {safe_err}",
            file=sys.stderr,
        )
        digests = {
            plat: fetch_sha256(
                claude_binary_template.format(version=version, plat=plat),
                allowed_prefixes=claude_url_prefixes,
                allow_redirect_hosts=False,
            )
            for _, _, plat in claude_targets
        }
    return agent_release(version=version, digests=digests)


def fetch_latest_releases(
    *, allow_tofu: bool = False
) -> tuple[agent_release, agent_release, agent_release]:
    claude = fetch_claude_release(allow_tofu=allow_tofu)
    codex = fetch_github_agent_release(
        codex_release_url,
        expected_assets=dict(codex_targets),
        tag_prefix="rust-v",
        label="codex",
        allow_tofu=allow_tofu,
    )
    agy = fetch_github_agent_release(
        agy_release_url,
        expected_assets={target: filename for _, _, target, filename in agy_targets},
        tag_prefix="",
        label="antigravity-cli",
        allow_tofu=allow_tofu,
    )
    return claude, codex, agy


def apply_pinned_agent_bump(pinned: pinned_agent_file, opts: bump_options) -> int:
    current_source = pinned.text
    current_lock = extract_current_lock(current_source)
    claude, codex, agy = fetch_latest_releases(allow_tofu=opts.allow_tofu)
    allow_downgrade = opts.allow_downgrade
    allow_repin = opts.allow_repin
    check_lock_policy(
        current_lock,
        claude=claude,
        codex=codex,
        agy=agy,
        allow_downgrade=allow_downgrade,
        allow_repin=allow_repin,
    )
    summary = f"claude-code={claude.version} codex={codex.version} antigravity-cli={agy.version}"
    if opts.check_only:
        if not has_release_changes(
            current_lock,
            claude=claude,
            codex=codex,
            agy=agy,
        ):
            print(f"up to date ({summary})")
            return 0
        print(f"updates available ({summary})")
        return 1
    codex_full = populate_tarball_binary_digests(
        codex,
        current_rel=current_lock["codex"],
        member_for_key={
            arch: f"codex-{arch}-unknown-linux-musl" for arch, _ in codex_targets
        },
        label="codex",
    )
    agy_full = populate_tarball_binary_digests(
        agy,
        current_rel=current_lock["antigravity-cli"],
        member_for_key={target: "antigravity" for _, _, target, _ in agy_targets},
        label="antigravity-cli",
    )
    updated_source = update_agent_lock_source(
        current_source,
        claude=claude,
        codex=codex_full,
        agy=agy_full,
    )
    if updated_source == current_source:
        print(f"up to date ({summary})")
        return 0
    atomic_write_text(
        opts.agent_file,
        updated_source,
        pinned=pinned,
    )
    print(f"updated {opts.agent_file} ({summary})")
    return 0


def run_bump(opts: bump_options) -> int:
    try:
        pinned = open_pinned_agent_file(opts.agent_file)
        try:
            return apply_pinned_agent_bump(pinned, opts)
        finally:
            close_pinned_agent_file(pinned)
    except (
        OSError,
        ValueError,
        TypeError,
        TimeoutError,
        urllib.error.URLError,
        http.client.HTTPException,
        json.JSONDecodeError,
        KeyError,
        SyntaxError,
        UnicodeError,
        RuntimeError,
        tokenize.TokenError,
    ) as err:
        print(f"error: {sanitize_terminal_text(str(err))}", file=sys.stderr)
        return 2


def default_agent_file_path() -> Path:
    return Path(__file__).resolve().parents[1] / "ria" / "parse" / "agent_lock.py"


def parse_bump_args(argv: list[str] | None) -> bump_options:
    parser = argparse.ArgumentParser(
        description="Update pinned agent CLI versions and SHA-256 digests in ria/parse/agent_lock.py."
    )
    _ = parser.add_argument(
        "--check",
        action="store_true",
        help="Check for newer agent releases without modifying ria/parse/agent_lock.py (exit 0 up-to-date, 1 updates available, 2 error).",
    )
    _ = parser.add_argument(
        "--allow-tofu",
        action="store_true",
        help="Allow hashing binaries directly if upstream digests or manifests are missing.",
    )
    _ = parser.add_argument(
        "--allow-downgrade",
        action="store_true",
        help="Allow pinning a version lower than the currently locked version.",
    )
    _ = parser.add_argument(
        "--allow-repin",
        action="store_true",
        help="Allow replacing SHA-256 digests when the pinned version string did not change.",
    )
    _ = parser.add_argument(
        "--agent-file",
        type=Path,
        default=default_agent_file_path(),
        help="Path to ria/parse/agent_lock.py.",
    )
    ns = parser.parse_args(argv)
    return bump_options(
        agent_file=cast(Path, ns.agent_file),
        check_only=cast(bool, ns.check),
        allow_tofu=cast(bool, ns.allow_tofu),
        allow_downgrade=cast(bool, ns.allow_downgrade),
        allow_repin=cast(bool, ns.allow_repin),
    )


def main(argv: list[str] | None = None) -> int:
    opts = parse_bump_args(argv)
    return run_bump(opts)


if __name__ == "__main__":
    raise SystemExit(main())
