import json
import shlex
from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import cast

from pydantic import BaseModel

from ria.core.json_toml import validate_task_id
from ria.core.tree_io import tree_limits
from ria.model.container import container
from ria.model.harbor import harbor
from ria.model.task import task
from ria.parse.env_policy import (
    dangerous_env_names,
    dangerous_env_prefixes,
)
from ria.parse.stage_rules import sidecar_artifact_root

uv_image = "ghcr.io/astral-sh/uv@sha256:cf4eedcaa81655197f625739489effcbe71b61ceb1506f332c3facae5deceded"

uv_sync_flags = "--frozen --no-install-project --no-dev"

uv_python_install_dir = "/opt/uv-python"

harbor_schema_version = "1.4"

allowed_ria_bins = frozenset({"/opt/ria/bin/ria", "/opt/venv/bin/ria"})

qa_notes_rel_path = Path("environment") / "ria" / "qa_notes.txt"

source_copy_limits = tree_limits(
    max_depth=32,
    max_files=10_000,
    max_dirs=2_000,
    max_bytes=256 * 1024 * 1024,
)


def ria_bin_path(box: container) -> str:
    return "/opt/venv/bin/ria" if box.venv is not None else "/opt/ria/bin/ria"


def is_harbor_override_key(
    key: str,
    task_fields: set[str] | frozenset[str],
    harbor_fields: frozenset[str],
) -> bool:
    return "." in key or (key not in task_fields and key in harbor_fields)


def parse_override_value(raw: str) -> object:
    try:
        return cast(object, json.loads(raw))
    except json.JSONDecodeError:
        return raw


def is_single_path_part(parts: Sequence[str]) -> bool:
    return len(parts) == 1


def has_model_field(model_type: type[BaseModel], field_name: str) -> bool:
    return field_name in model_type.model_fields


def replace_model_path[m: BaseModel](
    model: m,
    parts: Sequence[str],
    value: object,
) -> m:
    field_name = parts[0]
    model_type = type(model)
    if not has_model_field(model_type, field_name):
        raise ValueError(
            f"unknown override field {field_name!r} on {model_type.__name__}"
        )
    data: dict[str, object] = {
        name: cast(object, getattr(model, name)) for name in model_type.model_fields
    }
    if is_single_path_part(parts):
        data[field_name] = value
    else:
        current = data[field_name]
        if not isinstance(current, BaseModel):
            raise ValueError(
                f"cannot descend through non-model field {field_name!r} on {model_type.__name__}"
            )
        data[field_name] = replace_model_path(
            current,
            parts[1:],
            value,
        )
    return model_type.model_validate(data)


def has_empty_path_parts(parts: Sequence[str]) -> bool:
    return not parts or any(not part for part in parts)


def render_verifier_test_sh(
    *,
    ria_bin: str,
    task_spec: str,
    task_id: str,
    agent_workdir: str,
    verifier_workdir: str,
) -> str:
    safe_id = validate_task_id(task_id)
    quoted = shlex.quote(task_spec)
    config_arg = shlex.quote(f"/ria/{safe_id}.json")
    quoted_agent_wd = shlex.quote(agent_workdir)
    quoted_verifier_wd = shlex.quote(
        verifier_workdir if verifier_workdir != "/" else agent_workdir
    )
    quoted_sidecar_root = shlex.quote(sidecar_artifact_root.as_posix())
    scrub_tokens = " ".join(
        [
            *(f'"${{!{prefix}@}}"' for prefix in dangerous_env_prefixes),
            *sorted(dangerous_env_names),
        ]
    )
    return f"""#!/bin/bash -p
set -euo pipefail
builtin cd /
while IFS= read -r ria_fn; do
  builtin unset -f "$ria_fn" 2>/dev/null || true
done < <(compgen -A function)
for var in {scrub_tokens}; do
  builtin unset "$var" 2>/dev/null || true
done
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1
ria_blocked_agent={quoted_agent_wd}
ria_blocked_verifier={quoted_verifier_wd}
ria_blocked_sidecar={quoted_sidecar_root}
ria_blocked_agent_real="$(cd -P -- "$ria_blocked_agent" 2>/dev/null && pwd -P || printf '%s' "$ria_blocked_agent")"
ria_blocked_verifier_real="$(cd -P -- "$ria_blocked_verifier" 2>/dev/null && pwd -P || printf '%s' "$ria_blocked_verifier")"
ria_blocked_sidecar_real="$(cd -P -- "$ria_blocked_sidecar" 2>/dev/null && pwd -P || printf '%s' "$ria_blocked_sidecar")"
ria_stat=""
if [[ -x /usr/bin/stat ]]; then
  ria_stat=/usr/bin/stat
elif [[ -x /bin/stat ]]; then
  ria_stat=/bin/stat
fi
ria_stat_fmt="-c"
ria_stat_spec="%u %a"
if [[ -n "$ria_stat" ]] && ! "$ria_stat" -c "%u %a" / >/dev/null 2>&1; then
  ria_stat_fmt="-f"
  ria_stat_spec="%u %Lp"
fi
ria_clean_path=""
while IFS= read -r -d ':' ria_dir; do
  [[ "$ria_dir" == /* ]] || continue
  [[ "$ria_dir" == "$ria_blocked_agent" || "$ria_dir" == "$ria_blocked_agent/"* ]] && continue
  [[ "$ria_dir" == "$ria_blocked_verifier" || "$ria_dir" == "$ria_blocked_verifier/"* ]] && continue
  [[ "$ria_dir" == "$ria_blocked_sidecar" || "$ria_dir" == "$ria_blocked_sidecar/"* ]] && continue
  ria_resolved="$(cd -P -- "$ria_dir" 2>/dev/null && pwd -P)" || continue
  [[ "$ria_resolved" == "$ria_blocked_agent" || "$ria_resolved" == "$ria_blocked_agent/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_agent_real" || "$ria_resolved" == "$ria_blocked_agent_real/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_verifier" || "$ria_resolved" == "$ria_blocked_verifier/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_verifier_real" || "$ria_resolved" == "$ria_blocked_verifier_real/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_sidecar" || "$ria_resolved" == "$ria_blocked_sidecar/"* ]] && continue
  [[ "$ria_resolved" == "$ria_blocked_sidecar_real" || "$ria_resolved" == "$ria_blocked_sidecar_real/"* ]] && continue
  if [[ -n "$ria_stat" ]]; then
    ria_meta="$("$ria_stat" "$ria_stat_fmt" "$ria_stat_spec" "$ria_resolved" 2>/dev/null)" || continue
    ria_uid="${{ria_meta%% *}}"
    ria_perm="${{ria_meta##* }}"
    (( (8#${{ria_perm}} & 18) == 0 )) || continue
    if [[ "$ria_uid" != "0" && "$ria_uid" != "$EUID" ]]; then
      continue
    fi
  else
    case "$ria_resolved" in
      /opt/venv/bin|/opt/ria/bin|/usr/local/sbin|/usr/local/bin|/usr/sbin|/usr/bin|/sbin|/bin) ;;
      *) continue ;;
    esac
  fi
  ria_clean_path="${{ria_clean_path:+${{ria_clean_path}}:}}${{ria_resolved}}"
done <<< "${{PATH:-}}:"
export PATH="${{ria_clean_path:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}}"
{ria_bin} setup --phase verifier --task {quoted} --config {config_arg}
{ria_bin} grade --task {quoted} --config {config_arg}
"""


def render_agent_setup_command(
    *,
    ria_bin: str,
    task_spec: str,
    task_id: str,
) -> str:
    safe_id = validate_task_id(task_id)
    config_arg = shlex.quote(f"/ria/{safe_id}.json")
    return f"{ria_bin} setup --phase agent --task {shlex.quote(task_spec)} --config {config_arg}"


def render_venv_sync_run(
    venv_dir: str,
    *,
    project_dir: str | None = None,
    runtime_dir: str = "/ria/runtime",
) -> str:
    quoted_venv = shlex.quote(venv_dir)
    quoted_rt = shlex.quote(runtime_dir)
    quoted_py = shlex.quote(uv_python_install_dir)
    py_env = f"UV_PYTHON_INSTALL_DIR={quoted_py}"
    install_script = shlex.quote(PurePosixPath(runtime_dir, "install.py").as_posix())
    if project_dir is not None:
        quoted_proj = shlex.quote(project_dir)
        setup_step = f"{py_env} UV_PROJECT_ENVIRONMENT={quoted_venv} uv sync --project {quoted_proj} {uv_sync_flags}"
    else:
        setup_step = f"{py_env} uv venv {quoted_venv}"
    return " && ".join(
        [
            f"mkdir -p {quoted_py}",
            f"chmod 0755 {quoted_py}",
            setup_step,
            f"{py_env} UV_PROJECT_ENVIRONMENT={quoted_venv} uv sync --project {quoted_rt} --inexact {uv_sync_flags}",
            f"chmod -R a+rX,go-w {quoted_py}",
            f"{venv_dir}/bin/python {install_script}",
        ]
    )


def render_test_sh(
    item: task,
    spec: harbor,
    *,
    task_spec: str,
) -> str:
    assert spec.agent.workdir is not None
    assert spec.verifier.workdir is not None
    return render_verifier_test_sh(
        ria_bin=ria_bin_path(spec.verifier.container),
        task_spec=task_spec,
        task_id=item.id,
        agent_workdir=spec.agent.workdir,
        verifier_workdir=spec.verifier.workdir,
    )


def parse_set_args(
    items: Sequence[str],
    *,
    task_cls: type[task] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    knobs: dict[str, object] = {}
    harbor_overrides: dict[str, object] = {}
    task_fields = task_cls.field_names() if task_cls is not None else frozenset[str]()
    harbor_fields = frozenset(harbor.model_fields)
    for entry in items:
        if "=" not in entry:
            raise ValueError(f"--set expects key=value, got {entry!r}")
        key, raw_value = entry.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--set key must be non-empty, got {entry!r}")
        value = parse_override_value(raw_value)
        if is_harbor_override_key(
            key,
            task_fields,
            harbor_fields,
        ):
            harbor_overrides[key] = value
        else:
            knobs[key] = value
    return knobs, harbor_overrides


def apply_harbor_overrides(spec: harbor, overrides: Mapping[str, object]) -> harbor:
    updated = spec
    for path, value in overrides.items():
        parts = path.split(".")
        if has_empty_path_parts(parts):
            raise ValueError(f"invalid override path: {path!r}")
        updated = replace_model_path(
            updated,
            parts,
            value,
        )
    return updated
