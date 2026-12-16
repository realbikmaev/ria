import json
import os
import shlex
import stat
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import cast

from ria.build.runtime_bundle import stage_ria_bundle
from ria.build.source_stage import (
    copy_venv_files,
    env_secret_tree_filter,
    task_source,
)
from ria.core.dotenv import is_env_secret_filename
from ria.core.file_io import (
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.tree_io import (
    copy_dir_fd_to_fd_checked,
    copy_regular_file,
)
from ria.core.trust import (
    file_mode,
    max_metadata_file_bytes,
    open_dir_checked,
    open_dir_no_symlinks,
    open_or_create_dir_checked,
)
from ria.model.container import (
    container,
    image,
)
from ria.parse.agent_lock import (
    render_agent_fetch_stage,
    render_agent_post_user_layers,
    render_agent_runtime_layers,
)
from ria.parse.dockerfile_check import (
    dockerfile_raw_context_access_text,
    dockerfile_remote_add_sources_text,
    dockerfile_unpinned_refs_text,
    ensure_no_disallowed_directives,
    ensure_no_remote_add_sources,
    ensure_refs_pinned,
)
from ria.parse.dockerfile_lex import (
    parse_dockerfile,
    parsed_dockerfile,
)
from ria.policy.bundle import (
    render_venv_sync_run,
    source_copy_limits,
    uv_image,
)
from ria.policy.loader import is_invalid_leaf_path


def is_overlapping_copy_source(ctx_resolved: Path, canonical_src: Path) -> bool:
    return ctx_resolved == canonical_src or ctx_resolved.is_relative_to(canonical_src)


def is_skipped_extra_workdir(workdir: str | None) -> bool:
    return workdir is None or workdir == "/"


def render_extra_verifier_workdir_layer(workdir: str | None) -> list[str]:
    if is_skipped_extra_workdir(workdir):
        return []
    assert workdir is not None
    quoted = shlex.quote(workdir)
    return [
        f"RUN if [ ! -d {quoted} ]; then mkdir -p {quoted} && chmod 0700 {quoted}; fi"
    ]


def render_group_nonzero_check(group_name: str) -> str:
    if group_name.isdigit():
        return f"test {int(group_name)} -ne 0"
    quoted_group = shlex.quote(group_name)
    return f'test "$(getent group {quoted_group} | cut -d: -f3)" -ne 0'


def is_root_user_token(user_name: str) -> bool:
    return user_name == "root" or (user_name.isdigit() and int(user_name) == 0)


def is_root_user_value(user: str | int) -> bool:
    return user == "root" or user == 0


def render_non_root_user_layer(user: str | int) -> list[str]:
    if is_root_user_value(user):
        return []
    if isinstance(user, int):
        quoted_uid = shlex.quote(str(user))
        checks = [
            f'ria_user="$(getent passwd {quoted_uid} | cut -d: -f1)"',
            'test -n "$ria_user"',
            'test "$(id -u "$ria_user")" -ge 1000',
            'test "$(id -u "$ria_user")" -ne 65534',
            'test "$(id -g "$ria_user")" -ne 0',
            'case " $(id -G "$ria_user") " in *" 0 "*) exit 1 ;; esac',
        ]
        return ["RUN " + " && ".join(checks)]
    user_name, sep, group_name = user.partition(":")
    if is_root_user_token(user_name):
        return []
    if user_name.isdigit():
        quoted_uid = shlex.quote(str(int(user_name)))
        checks = [
            f'ria_user="$(getent passwd {quoted_uid} | cut -d: -f1)"',
            'test -n "$ria_user"',
            'test "$(id -u "$ria_user")" -ge 1000',
            'test "$(id -u "$ria_user")" -ne 65534',
            'test "$(id -g "$ria_user")" -ne 0',
            'case " $(id -G "$ria_user") " in *" 0 "*) exit 1 ;; esac',
        ]
        if sep and group_name:
            checks.append(render_group_nonzero_check(group_name))
        return ["RUN " + " && ".join(checks)]
    quoted = shlex.quote(user_name)
    create_user = " ".join(
        [
            'ria_sh="/bin/sh";',
            'if [ -x /bin/bash ]; then ria_sh="/bin/bash"; fi;',
            "if command -v useradd >/dev/null 2>&1; then",
            f'(getent group {quoted} >/dev/null 2>&1 && useradd -m -N -s "$ria_sh" {quoted} || useradd -m -s "$ria_sh" {quoted});',
            "elif command -v adduser >/dev/null 2>&1; then",
            f'(getent group {quoted} >/dev/null 2>&1 && adduser -D -G {quoted} -s "$ria_sh" {quoted} || adduser -D -s "$ria_sh" {quoted});',
            "else echo 'no useradd or adduser available' >&2; exit 1; fi",
        ]
    )
    checks = [
        f"(id -u {quoted} >/dev/null 2>&1 || ({create_user}))",
        f'test "$(id -u {quoted})" -ge 1000',
        f'test "$(id -u {quoted})" -ne 65534',
        f'test "$(id -g {quoted})" -ne 0',
        f'case " $(id -G {quoted}) " in *" 0 "*) exit 1 ;; esac',
    ]
    if sep and group_name:
        checks.append(render_group_nonzero_check(group_name))
    return ["RUN " + " && ".join(checks)]


def render_alpine_bash_layer() -> str:
    return "RUN if [ ! -x /bin/bash ] && command -v apk >/dev/null 2>&1; then apk add --no-cache bash; fi"


def render_venv_layers(
    box: container,
    context_dir: Path,
    *,
    context_fd: int | None = None,
) -> list[str]:
    lines = ["COPY ria/runtime/ /ria/runtime/"]
    venv_path = box.venv
    if venv_path is not None:
        if context_fd is not None:
            venv_dst_fd = open_or_create_dir_checked(
                "venv",
                label=str(context_dir / "venv"),
                context="venv",
                dir_fd=context_fd,
            )
            try:
                copy_venv_files(
                    venv_path,
                    context_dir / "venv",
                    dst_fd=venv_dst_fd,
                )
            finally:
                os.close(venv_dst_fd)
        else:
            copy_venv_files(venv_path, context_dir / "venv")
        lines.append("COPY venv/pyproject.toml venv/uv.lock /opt/venv-src/")
        lines.append(
            f"RUN {render_venv_sync_run('/opt/venv', project_dir='/opt/venv-src')} && rm -rf /ria/runtime /opt/venv-src"
        )
        lines.append('ENV PATH="/opt/venv/bin:${PATH}"')
    else:
        lines.append(f"RUN {render_venv_sync_run('/opt/ria')} && rm -rf /ria/runtime")
        lines.append('ENV PATH="/opt/ria/bin:${PATH}"')
    return lines


def has_unclosed_raw_dockerfile(parsed_raw: object) -> bool:
    parsed = cast(parsed_dockerfile, parsed_raw)
    return parsed.trailing_continuation or any(
        entry.heredoc_unclosed for entry in parsed.entries
    )


def stage_image_steps(
    img: image,
    context_dir: Path,
    *,
    context_fd: int | None = None,
) -> list[str]:
    lines: list[str] = []
    copy_index = 0
    owned_ctx_fd = -1
    files_fd = -1
    try:
        for step in img.steps:
            match step.kind:
                case "apt":
                    pkgs = " ".join(shlex.quote(pkg) for pkg in step.args)
                    lines.append(
                        f"RUN apt-get update && apt-get install -y --no-install-recommends -- {pkgs} && rm -rf /var/lib/apt/lists/*"
                    )
                case "env":
                    key, value = step.args
                    lines.append(f"ENV {key}={json.dumps(value)}")
                case "run":
                    lines.append(f"RUN {step.args[0]}")
                case "copy":
                    src_raw, dst = step.args
                    src_path = Path(src_raw)
                    if is_invalid_leaf_path(src_path):
                        raise ValueError(f"invalid image.copy source path: {src_path}")
                    try:
                        src_parent_fd, canonical_parent = open_dir_no_symlinks(
                            src_path.parent,
                            context="image.copy",
                            allow_create=False,
                            require_trusted_ancestors=True,
                            require_trusted_target=True,
                        )
                    except FileNotFoundError as err:
                        raise FileNotFoundError(
                            f"image.copy source not found: {src_path}"
                        ) from err
                    try:
                        canonical_src = canonical_parent / src_path.name
                        try:
                            src_st = os.stat(
                                src_path.name,
                                dir_fd=src_parent_fd,
                                follow_symlinks=False,
                            )
                        except FileNotFoundError as err:
                            raise FileNotFoundError(
                                f"image.copy source not found: {src_path}"
                            ) from err
                        if stat.S_ISLNK(src_st.st_mode):
                            raise ValueError(
                                f"symlink refused in image.copy: {src_path}"
                            )
                        if any(
                            is_env_secret_filename(part)
                            for part in (*src_path.parts, *canonical_src.parts)
                        ):
                            raise ValueError(
                                f"secret dotenv file refused in image.copy: {src_path}"
                            )
                        if files_fd < 0:
                            if context_fd is None:
                                owned_ctx_fd, _ = open_dir_no_symlinks(
                                    context_dir,
                                    context="image.copy",
                                    allow_create=True,
                                )
                                ctx_fd = owned_ctx_fd
                            else:
                                ctx_fd = context_fd
                            files_fd = open_or_create_dir_checked(
                                "files",
                                label=str(context_dir / "files"),
                                context="image.copy",
                                dir_fd=ctx_fd,
                            )
                        rel_name = f"{copy_index}_{src_path.name}"
                        copy_index += 1
                        if stat.S_ISDIR(src_st.st_mode):
                            ctx_resolved = context_dir.resolve()
                            if is_overlapping_copy_source(ctx_resolved, canonical_src):
                                raise ValueError(
                                    f"image.copy source overlaps build output directory: {canonical_src}"
                                )
                            src_child_fd = open_dir_checked(
                                src_path.name,
                                label=str(canonical_src),
                                context="image.copy",
                                dir_fd=src_parent_fd,
                            )
                            try:
                                dst_child_fd = open_or_create_dir_checked(
                                    rel_name,
                                    label=str(context_dir / "files" / rel_name),
                                    context="image.copy",
                                    dir_fd=files_fd,
                                )
                                try:
                                    copy_dir_fd_to_fd_checked(
                                        src_child_fd,
                                        dst_child_fd,
                                        limits=source_copy_limits,
                                        context="image.copy",
                                        tree_filter=env_secret_tree_filter(),
                                        preserve_exec=True,
                                        require_trusted=True,
                                    )
                                finally:
                                    os.close(dst_child_fd)
                            finally:
                                os.close(src_child_fd)
                        else:
                            _ = copy_regular_file(
                                src_path.name,
                                rel_name,
                                remaining_bytes=source_copy_limits.max_bytes,
                                label=str(canonical_src),
                                context="image.copy",
                                preserve_exec=True,
                                dir_fd=src_parent_fd,
                                dst_dir_fd=files_fd,
                                require_trusted=True,
                            )
                    finally:
                        os.close(src_parent_fd)
                    copy_args = json.dumps([f"files/{rel_name}", dst])
                    lines.append(f"COPY {copy_args}")
    finally:
        if files_fd >= 0:
            os.close(files_fd)
        if owned_ctx_fd >= 0:
            os.close(owned_ctx_fd)
    return lines


def read_raw_dockerfile_checked(path: Path) -> str:
    if is_invalid_leaf_path(path):
        raise ValueError(f"invalid Dockerfile path: {path}")
    parent_fd, canonical_parent = open_dir_no_symlinks(
        path.parent,
        context="Dockerfile",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    try:
        return read_regular_text(
            path.name,
            max_bytes=max_metadata_file_bytes,
            label=str(canonical_parent / path.name),
            context="Dockerfile",
            dir_fd=parent_fd,
            require_trusted=True,
        )
    finally:
        os.close(parent_fd)


def prepare_context_and_dockerfile(
    box: container,
    *,
    context_dir: Path,
    context_fd: int | None = None,
    task_id: str,
    config_json: str,
    source: task_source,
    user: str | int,
    workdir: str,
    extra_verifier_workdir: str | None = None,
    include_tests: bool,
    label: str = "base image",
    excluded_solve_rel: PurePosixPath | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_raw_dockerfile: bool = False,
) -> None:
    owned_ctx_fd = -1
    try:
        if context_fd is None:
            owned_ctx_fd, _ = open_dir_no_symlinks(
                context_dir,
                context="stage context",
                allow_create=True,
            )
            ctx_fd = owned_ctx_fd
        else:
            ctx_fd = context_fd
        raw_dockerfile = box.image.dockerfile
        if raw_dockerfile is not None:
            if not dangerously_allow_raw_dockerfile:
                raise ValueError(
                    f"{label} uses raw Dockerfile {raw_dockerfile}; use image.from_base(...) or pass --dangerously-allow-raw-dockerfile"
                )
            ensure_image_pinned(
                box.image,
                label=label,
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )
            raw_text = read_raw_dockerfile_checked(raw_dockerfile).rstrip()
            parsed_raw = parse_dockerfile(raw_text)
            if has_unclosed_raw_dockerfile(parsed_raw):
                raise ValueError(
                    f"{label} raw Dockerfile {raw_dockerfile} cannot end with an active line continuation or unclosed heredoc"
                )
            context_reads = dockerfile_raw_context_access_text(raw_text)
            if context_reads:
                details = ", ".join(context_reads)
                raise ValueError(
                    f"{label} raw Dockerfile {raw_dockerfile} cannot read build context ({details}); stage files via multi-stage COPY --from= or heredoc COPY <<EOF instead"
                )
            stage_ria_bundle(
                context_dir,
                context_fd=ctx_fd,
                task_id=task_id,
                config_json=config_json,
                source=source,
                excluded_solve_rel=excluded_solve_rel,
            )
            tail = [
                "USER root",
                f"COPY --from={uv_image} /uv /usr/local/bin/uv",
                *render_venv_layers(
                    box,
                    context_dir,
                    context_fd=ctx_fd,
                ),
                render_alpine_bash_layer(),
                *render_non_root_user_layer(user),
                f"RUN mkdir -p {shlex.quote(workdir)}",
                *render_extra_verifier_workdir_layer(extra_verifier_workdir),
                f"WORKDIR {workdir}",
            ]
            if include_tests:
                tail.extend(
                    ["COPY test.sh /tests/test.sh", "RUN chmod 0700 /tests/test.sh"]
                )
            tail.extend(
                [
                    "COPY ria/src/ /ria/src/",
                    "RUN chmod -R 0700 /ria",
                    f"COPY ria/{task_id}.json /ria/{task_id}.json",
                    f"RUN chmod 0600 /ria/{task_id}.json",
                ]
            )
            rendered = raw_text + "\n" + "\n".join(tail) + "\n"
            ensure_dockerfile_text_pinned(
                rendered,
                label=label,
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )
            write_regular_text_pinned(
                ctx_fd,
                "Dockerfile",
                rendered,
                mode=file_mode,
                overwrite=False,
                label=str(context_dir / "Dockerfile"),
                context="Dockerfile",
            )
            return

        ensure_image_pinned(
            box.image,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        assert box.image.base is not None
        stage_ria_bundle(
            context_dir,
            context_fd=ctx_fd,
            task_id=task_id,
            config_json=config_json,
            source=source,
            excluded_solve_rel=excluded_solve_rel,
        )

        lines = [
            *render_agent_fetch_stage(box.image.base, box.image.agents),
            f"FROM {box.image.base}",
            f"COPY --from={uv_image} /uv /usr/local/bin/uv",
            *render_agent_runtime_layers(box.image.agents),
            *stage_image_steps(
                box.image,
                context_dir,
                context_fd=ctx_fd,
            ),
            *render_venv_layers(
                box,
                context_dir,
                context_fd=ctx_fd,
            ),
            render_alpine_bash_layer(),
            *render_non_root_user_layer(user),
            *render_agent_post_user_layers(box.image.agents, user),
            f"RUN mkdir -p {shlex.quote(workdir)}",
            *render_extra_verifier_workdir_layer(extra_verifier_workdir),
            f"WORKDIR {workdir}",
        ]
        if include_tests:
            lines.extend(
                ["COPY test.sh /tests/test.sh", "RUN chmod 0700 /tests/test.sh"]
            )
        lines.extend(
            [
                "COPY ria/src/ /ria/src/",
                "RUN chmod -R 0700 /ria",
                f"COPY ria/{task_id}.json /ria/{task_id}.json",
                f"RUN chmod 0600 /ria/{task_id}.json",
            ]
        )
        rendered = "\n".join(lines) + "\n"
        ensure_dockerfile_text_pinned(
            rendered,
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        write_regular_text_pinned(
            ctx_fd,
            "Dockerfile",
            rendered,
            mode=file_mode,
            overwrite=False,
            label=str(context_dir / "Dockerfile"),
            context="Dockerfile",
        )
    finally:
        if owned_ctx_fd >= 0:
            os.close(owned_ctx_fd)


def ensure_image_pinned(
    img: image,
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    base = img.base
    if base is not None:
        ensure_refs_pinned(
            img.unpinned_refs(),
            label=label,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
        return

    assert img.dockerfile is not None
    raw_text = read_raw_dockerfile_checked(img.dockerfile)
    ensure_dockerfile_text_pinned(
        raw_text,
        label=f"{label} {img.dockerfile}",
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )


def ensure_dockerfile_text_pinned(
    text: str,
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool = False,
) -> None:
    ensure_no_disallowed_directives(
        text,
        label=label,
    )
    ensure_no_remote_add_sources(
        dockerfile_remote_add_sources_text(text),
        label=label,
    )
    ensure_refs_pinned(
        dockerfile_unpinned_refs_text(text),
        label=label,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )
