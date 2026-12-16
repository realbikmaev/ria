import os
import sys
from collections.abc import Mapping
from pathlib import Path

from ria.build.render_docker import (
    ensure_dockerfile_text_pinned,
    ensure_image_pinned,
    read_raw_dockerfile_checked,
    stage_image_steps,
)
from ria.core.file_io import write_regular_text_pinned
from ria.core.terminal import sanitize_terminal_text
from ria.core.toml_yaml import dump_yaml
from ria.core.trust import (
    file_mode,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
)
from ria.model.container import (
    image,
    sidecar,
)
from ria.parse.env_policy import sidecar_whole_env_var_re


def has_positive_gpus(gpus: int | None) -> bool:
    return gpus is not None and gpus > 0


def collect_sidecar_host_env_vars(env: Mapping[str, str]) -> list[str]:
    refs: list[str] = []
    for env_key, env_val in env.items():
        matched = sidecar_whole_env_var_re.fullmatch(env_val)
        if matched is not None:
            refs.append(f"{env_key}=${{{matched.group(1)}}}")
    return refs


def ensure_sidecar_host_env_allowed(
    name: str,
    env: Mapping[str, str],
    *,
    dangerously_allow_sidecar_host_env: bool,
) -> None:
    host_refs = collect_sidecar_host_env_vars(env)
    if not host_refs:
        return
    safe_name = sanitize_terminal_text(name)
    refs_str = ", ".join(repr(sanitize_terminal_text(item)) for item in host_refs)
    if dangerously_allow_sidecar_host_env:
        print(
            f"WARNING: --dangerously-allow-sidecar-host-env enabled for sidecar {safe_name!r}; generated docker-compose.yaml will expand ambient host env var(s) {refs_str} under direct Harbor runs",
            file=sys.stderr,
        )
        return
    raise ValueError(
        f"sidecar {safe_name!r} env interpolates host env var(s) {refs_str} into portable docker-compose.yaml; use literal values, escape '$' as '$$', or pass --dangerously-allow-sidecar-host-env"
    )


def is_disallowed_raw_sidecar(
    img: image,
    *,
    dangerously_allow_raw_dockerfile: bool,
) -> bool:
    return img.dockerfile is not None and not dangerously_allow_raw_dockerfile


def is_buildable_sidecar_image(img: image) -> bool:
    return img.dockerfile is not None or bool(img.steps)


def build_sidecar_service_entry(
    name: str,
    sc: sidecar,
    *,
    stage_dir: Path,
    stage_fd: int | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
    dangerously_allow_sidecar_host_env: bool = False,
) -> dict[str, object]:
    label = f"sidecar {name!r} image"
    service: dict[str, object] = {}
    if is_buildable_sidecar_image(sc.image):
        if is_disallowed_raw_sidecar(
            sc.image,
            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
        ):
            raise ValueError(
                f"{label} uses raw Dockerfile {sc.image.dockerfile}; use image.from_base(...) or pass --dangerously-allow-raw-dockerfile"
            )
        ensure_image_pinned(
            sc.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        sidecar_ctx = stage_dir / "sidecar" / name
        owned_stage_fd = -1
        try:
            if stage_fd is None:
                owned_stage_fd, _ = open_dir_no_symlinks(
                    stage_dir,
                    context="sidecar context",
                    allow_create=True,
                )
                base_fd = owned_stage_fd
            else:
                base_fd = stage_fd
            sc_root_fd = open_or_create_dir_checked(
                "sidecar",
                label=str(stage_dir / "sidecar"),
                context="sidecar context",
                dir_fd=base_fd,
            )
            try:
                sc_ctx_fd = open_or_create_dir_checked(
                    name,
                    label=str(sidecar_ctx),
                    context="sidecar context",
                    dir_fd=sc_root_fd,
                )
                try:
                    sc_dockerfile = sc.image.dockerfile
                    if sc_dockerfile is not None:
                        raw_text = read_raw_dockerfile_checked(sc_dockerfile).rstrip()
                        rendered = raw_text + "\n"
                    else:
                        assert sc.image.base is not None
                        df_lines = [
                            f"FROM {sc.image.base}",
                            *stage_image_steps(
                                sc.image,
                                sidecar_ctx,
                                context_fd=sc_ctx_fd,
                            ),
                        ]
                        rendered = "\n".join(df_lines) + "\n"
                    ensure_dockerfile_text_pinned(
                        rendered,
                        label=label,
                        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    )
                    write_regular_text_pinned(
                        sc_ctx_fd,
                        "Dockerfile",
                        rendered,
                        mode=file_mode,
                        overwrite=False,
                        label=str(sidecar_ctx / "Dockerfile"),
                        context="Dockerfile",
                    )
                finally:
                    os.close(sc_ctx_fd)
            finally:
                os.close(sc_root_fd)
        finally:
            if owned_stage_fd >= 0:
                os.close(owned_stage_fd)
        service["build"] = {"context": f"sidecar/{name}", "dockerfile": "Dockerfile"}
    else:
        ensure_image_pinned(
            sc.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        assert sc.image.base is not None
        service["image"] = sc.image.base

    if sc.env:
        ensure_sidecar_host_env_allowed(
            name,
            sc.env,
            dangerously_allow_sidecar_host_env=dangerously_allow_sidecar_host_env,
        )
        service["environment"] = dict(sc.env)
    if sc.command:
        service["command"] = [token.replace("$", "$$") for token in sc.command]
    resources: dict[str, object] = {}
    limits: dict[str, object] = {}
    sc_cpus = sc.cpus
    if sc_cpus is not None:
        limits["cpus"] = str(sc_cpus)
    sc_mem = sc.memory_mb
    if sc_mem is not None:
        limits["memory"] = f"{sc_mem}M"
    if limits:
        resources["limits"] = limits
    if has_positive_gpus(sc.gpus):
        resources["reservations"] = {
            "devices": [
                {
                    "driver": "nvidia",
                    "count": sc.gpus,
                    "capabilities": ["gpu"],
                }
            ]
        }
    if resources:
        service["deploy"] = {"resources": resources}
    return service


def is_missing_buildable_stage_dir(stage_dir: Path | None, img: image) -> bool:
    return stage_dir is None and is_buildable_sidecar_image(img)


def render_compose(
    sidecars: Mapping[str, sidecar],
    *,
    stage_dir: Path | None = None,
    stage_fd: int | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
    dangerously_allow_sidecar_host_env: bool = False,
) -> str:
    services: dict[str, object] = {}
    for name, sc in sidecars.items():
        if is_missing_buildable_stage_dir(stage_dir, sc.image):
            raise ValueError(
                f"buildable sidecar {name!r} requires stage_dir to write Dockerfile context"
            )
        services[name] = build_sidecar_service_entry(
            name,
            sc,
            stage_dir=stage_dir if stage_dir is not None else Path("."),
            stage_fd=stage_fd,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
            dangerously_allow_sidecar_host_env=dangerously_allow_sidecar_host_env,
        )
    return dump_yaml({"services": services})
