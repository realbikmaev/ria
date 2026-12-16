import gzip
import hashlib
import http.client
import tarfile
import tempfile
import time
from collections.abc import Mapping
from typing import IO, cast, final

from tool.bump_file import agent_release, stream_chunk_bytes
from tool.bump_http import (
    check_content_length,
    check_response_status,
    read_chunk_within_deadline,
    verify_complete_body,
)
from tool.bump_url import (
    allowed_initial_url_prefixes,
    build_request,
    build_strict_opener,
    github_repo_slugs,
    max_binary_bytes,
    max_binary_total_sec,
    request_timeout_sec,
)

max_tar_metadata_bytes = 1024 * 1024


def is_expected_tarball_member(member: tarfile.TarInfo, member_name: str) -> bool:
    return member.isfile() and member.name == member_name


def fetch_verified_tarball_member_sha256(
    url: str,
    *,
    expected_tarball_sha256: str,
    member_name: str,
    label: str,
    max_bytes: int = max_binary_bytes,
    total_timeout_sec: float = max_binary_total_sec,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = True,
) -> str:
    req = build_request(
        url,
        allowed_prefixes=allowed_prefixes,
        bearer_prefix=None,
    )
    deadline = time.monotonic() + total_timeout_sec
    opener = build_strict_opener(
        deadline=deadline,
        total_timeout_sec=total_timeout_sec,
        allowed_prefixes=allowed_prefixes,
        allow_redirect_hosts=allow_redirect_hosts,
        bearer_prefix=None,
    )
    tar_hasher = hashlib.sha256()
    total = 0
    open_timeout = min(request_timeout_sec, max(0.001, deadline - time.monotonic()))
    with tempfile.TemporaryFile() as tmp_tar:
        with cast(
            http.client.HTTPResponse,
            opener.open(req, timeout=open_timeout),
        ) as resp:
            check_response_status(resp, url=url)
            declared = check_content_length(
                resp,
                max_bytes=max_bytes,
                url=url,
            )
            while True:
                chunk = read_chunk_within_deadline(
                    resp,
                    deadline=deadline,
                    url=url,
                    total_timeout_sec=total_timeout_sec,
                )
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"download from {url} exceeded {max_bytes} bytes")
                tar_hasher.update(chunk)
                _ = tmp_tar.write(chunk)
            verify_complete_body(
                resp,
                total=total,
                declared=declared,
                url=url,
                require_non_empty=True,
            )
        actual_tar_sha = tar_hasher.hexdigest()
        if actual_tar_sha != expected_tarball_sha256:
            raise ValueError(
                f"{label} tarball sha256 mismatch: expected {expected_tarball_sha256}, got {actual_tar_sha}"
            )
        _ = tmp_tar.seek(0)
        with gzip.GzipFile(fileobj=tmp_tar, mode="rb") as gz_stream:
            limited = bounded_gzip_reader(
                gz_stream,
                limit=max_tar_metadata_bytes,
                label=label,
            )
            with tarfile.open(
                fileobj=cast(IO[bytes], cast(object, limited)),
                mode="r|",
            ) as archive:
                member = archive.next()
                if member is None:
                    raise ValueError(
                        f"{label} tarball must contain exactly 1 member, got 0"
                    )
                if not is_expected_tarball_member(member, member_name):
                    raise ValueError(
                        f"{label} tarball member mismatch: expected regular file {member_name!r}, got {member.name!r}"
                    )
                if member.size > max_bytes:
                    raise ValueError(
                        f"{label} extracted binary exceeds cap ({member.size} > {max_bytes})"
                    )
                limited.limit = (
                    limited.read_bytes + member.size + max_tar_metadata_bytes
                )
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(
                        f"{label} failed to read tarball member {member_name!r}"
                    )
                bin_hasher = hashlib.sha256()
                extracted_bytes = 0
                while chunk := extracted.read(stream_chunk_bytes):
                    extracted_bytes += len(chunk)
                    if extracted_bytes > max_bytes:
                        raise ValueError(
                            f"{label} extracted binary exceeded {max_bytes} bytes"
                        )
                    bin_hasher.update(chunk)
                if extracted_bytes != member.size:
                    raise ValueError(
                        f"{label} extracted binary size mismatch: expected {member.size}, got {extracted_bytes}"
                    )
                limited.limit = limited.read_bytes + max_tar_metadata_bytes
                extra_member = archive.next()
                if extra_member is not None:
                    raise ValueError(
                        f"{label} tarball must contain exactly 1 member, found extra member {extra_member.name!r}"
                    )
                return bin_hasher.hexdigest()


@final
class bounded_gzip_reader:
    __slots__ = ("label", "limit", "read_bytes", "stream")

    def __init__(
        self,
        stream: gzip.GzipFile,
        *,
        limit: int,
        label: str,
    ) -> None:
        self.stream: gzip.GzipFile = stream
        self.limit: int = limit
        self.label: str = label
        self.read_bytes: int = 0

    def read(self, size: int = -1) -> bytes:
        remaining = self.limit - self.read_bytes
        to_read = clamp_decompressed_read_size(size, remaining)
        chunk = self.stream.read(to_read)
        total = self.read_bytes + len(chunk)
        self.read_bytes = total
        limit = self.limit
        if total > limit:
            raise ValueError(
                f"{self.label} decompressed tarball exceeded cap ({limit} bytes)"
            )
        return chunk


def is_same_release_digests(rel: agent_release, current_rel: agent_release) -> bool:
    return rel.version == current_rel.version and rel.digests == current_rel.digests


def populate_tarball_binary_digests(
    rel: agent_release,
    *,
    current_rel: agent_release,
    member_for_key: Mapping[str, str],
    label: str,
) -> agent_release:
    if rel.binary_digests:
        return rel
    if is_same_release_digests(rel, current_rel):
        return agent_release(
            version=rel.version,
            digests=dict(rel.digests),
            binary_digests=dict(current_rel.binary_digests),
            download_urls=dict(rel.download_urls),
        )
    resolved_slug = github_repo_slugs.get(label)
    download_prefixes = (
        (f"https://github.com/{resolved_slug}/releases/download/",)
        if resolved_slug is not None
        else allowed_initial_url_prefixes
    )
    bin_digests: dict[str, str] = {}
    for key, member_name in member_for_key.items():
        asset_url = rel.download_urls.get(key)
        if asset_url is None:
            raise ValueError(
                f"{label} release {rel.version} missing download URL for {key!r}"
            )
        bin_digests[key] = fetch_verified_tarball_member_sha256(
            asset_url,
            expected_tarball_sha256=rel.digests[key],
            member_name=member_name,
            label=f"{label} {key}",
            allowed_prefixes=download_prefixes,
            allow_redirect_hosts=True,
        )
    return agent_release(
        version=rel.version,
        digests=dict(rel.digests),
        binary_digests=bin_digests,
        download_urls=dict(rel.download_urls),
    )


def clamp_decompressed_read_size(size: int, remaining: int) -> int:
    probe_limit = remaining + 1
    if size < 0:
        return probe_limit
    return min(size, probe_limit)
