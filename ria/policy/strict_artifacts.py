import os
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import cast

from ria.core.file_io import read_regular_text
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
)
from ria.parse.compose_yaml import parse_compose_manifest
from ria.parse.stage_rules import (
    sidecar_artifact_root,
    validate_sidecar_name,
    validate_stage_workdir,
)

strict_artifact_keys = frozenset({"source", "service"})

canonical_compose_filename = "docker-compose.yaml"


def paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def overlaps_optional_workdir(
    parsed: PurePosixPath,
    workdir: PurePosixPath | None,
) -> bool:
    return workdir is not None and paths_overlap(parsed, workdir)


def is_outside_service_root(
    parsed: PurePosixPath,
    service_root: PurePosixPath,
) -> bool:
    return parsed == service_root or not parsed.is_relative_to(service_root)


def is_outside_agent_workdir(
    parsed: PurePosixPath,
    agent_workdir: PurePosixPath | None,
) -> bool:
    return agent_workdir is not None and (
        parsed != agent_workdir and not parsed.is_relative_to(agent_workdir)
    )


def is_invalid_artifact_service(raw_service: object) -> bool:
    return (
        not isinstance(raw_service, str)
        or not raw_service
        or raw_service != raw_service.strip()
    )


def collect_unknown_artifact_keys(entry_map: Mapping[object, object]) -> list[str]:
    return [str(k) for k in entry_map if str(k) not in strict_artifact_keys]


def read_declared_env_compose_services(target_fd: int) -> set[str]:
    try:
        env_fd = open_dir_checked(
            "environment",
            label="environment",
            context="task bundle",
            dir_fd=target_fd,
        )
    except FileNotFoundError, ValueError, OSError:
        return set()
    try:
        try:
            _ = os.stat(
                canonical_compose_filename,
                dir_fd=env_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return set()
        text = read_regular_text(
            canonical_compose_filename,
            max_bytes=max_metadata_file_bytes,
            label=f"environment/{canonical_compose_filename}",
            context="compose",
            dir_fd=env_fd,
        )
        parsed = parse_compose_manifest(
            text, filename=f"environment/{canonical_compose_filename}"
        )
        services = parsed.get("services")
        if isinstance(services, Mapping):
            valid: set[str] = set()
            for name in cast(Mapping[object, object], services):
                if isinstance(name, str):
                    try:
                        valid.add(validate_sidecar_name(name))
                    except ValueError:
                        continue
            return valid
        return set()
    except ValueError, TypeError, OSError:
        return set()
    finally:
        os.close(env_fd)


def workdirs_overlap_strict(
    agent_workdir: PurePosixPath | None,
    verifier_workdir: PurePosixPath | None,
) -> bool:
    return (
        agent_workdir is not None
        and verifier_workdir is not None
        and (
            paths_overlap(agent_workdir, verifier_workdir)
            or paths_overlap(agent_workdir / "qa", verifier_workdir)
        )
    )


def check_strict_artifacts(
    task_toml: Mapping[str, object],
    *,
    target_fd: int,
    agent_workdir: PurePosixPath | None,
    verifier_workdir: PurePosixPath | None,
    violations: list[str],
) -> None:
    raw_artifacts = task_toml.get("artifacts")
    if raw_artifacts is None:
        return
    if not isinstance(raw_artifacts, list):
        violations.append("task.toml artifacts must be a list")
        return
    env_services = read_declared_env_compose_services(target_fd)
    seen_targets: list[PurePosixPath] = []
    for entry in cast(list[object], raw_artifacts):
        service = "main"
        match entry:
            case str():
                raw_source = entry
            case Mapping():
                entry_map = cast(Mapping[object, object], entry)
                unknown_keys = collect_unknown_artifact_keys(entry_map)
                if unknown_keys:
                    violations.append(
                        f"task.toml artifact mapping uses unsupported key(s): {', '.join(repr(k) for k in sorted(unknown_keys))}"
                    )
                    continue
                source_obj = entry_map.get("source")
                if not isinstance(source_obj, str):
                    violations.append(
                        "task.toml artifact mapping entry must specify string 'source'"
                    )
                    continue
                raw_source = source_obj
                raw_service = entry_map.get("service")
                if raw_service is not None:
                    if is_invalid_artifact_service(raw_service):
                        violations.append(
                            "task.toml artifact mapping 'service' must be an unpadded non-empty string"
                        )
                        continue
                    service = cast(str, raw_service)
                    if service != "main":
                        try:
                            service = validate_sidecar_name(service)
                        except ValueError as err:
                            violations.append(
                                f"task.toml artifact mapping 'service' invalid: {err}"
                            )
                            continue
            case _:
                violations.append(
                    "task.toml artifact entry must be a string or mapping"
                )
                continue

        try:
            clean_source = validate_stage_workdir(raw_source, allow_system=True)
        except ValueError as err:
            violations.append(f"task.toml artifact source invalid: {err}")
            continue
        parsed = PurePosixPath(clean_source)
        if service == "main":
            if is_outside_agent_workdir(parsed, agent_workdir):
                assert agent_workdir is not None
                violations.append(
                    f"task.toml artifact {raw_source!r} must stay under agent workdir {agent_workdir.as_posix()!r}"
                )
        else:
            if service not in env_services:
                violations.append(
                    f"task.toml sidecar artifact targets undeclared environment compose service {service!r}"
                )
            service_root = sidecar_artifact_root / service
            if is_outside_service_root(parsed, service_root):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} must stay strictly under {service_root.as_posix()!r}"
                )
            if overlaps_optional_workdir(parsed, agent_workdir):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} overlaps agent workdir"
                )
            if overlaps_optional_workdir(parsed, verifier_workdir):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} overlaps verifier workdir"
                )
        if overlaps_optional_workdir(parsed, verifier_workdir):
            violations.append(
                f"task.toml artifact {raw_source!r} overlaps verifier workdir"
            )
        if any(paths_overlap(parsed, prev) for prev in seen_targets):
            violations.append(
                f"task.toml artifact {raw_source!r} overlaps another declared artifact"
            )
        seen_targets.append(parsed)
