import json
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class agent_name(StrEnum):
    claude_code = "claude-code"
    codex = "codex"
    antigravity_cli = "antigravity-cli"
    terminus_2 = "terminus-2"


base_agent_apt_packages = ("ca-certificates", "coreutils")


agent_stage_name = "ria_agents"


agent_stage_bin_dir = "/ria-agents"


runtime_bin_dir = "/usr/local/bin"


@dataclass(frozen=True, slots=True)
class agent_spec:
    name: agent_name
    builder: str
    version: str | None
    binary: str | None
    runtime_apt: tuple[str, ...]


claude_code_version = "2.1.332"
claude_code_sha256: dict[tuple[str, str], tuple[str, str]] = {
    ("x86_64", "glibc"): (
        "linux-x64",
        "a2df1f41bb00250992926420d0063f89b127cb81abdd284dbefb80c50ff1d026",
    ),
    ("aarch64", "glibc"): (
        "linux-arm64",
        "50c305fcb8912851ce774429131d94ed6f84edbe3d8d0ed7a59dade5d893acc0",
    ),
    ("x86_64", "musl"): (
        "linux-x64-musl",
        "81f466623d672aed9504ad29b8bb2f240b24f3cc05c255054649250720a1900f",
    ),
    ("aarch64", "musl"): (
        "linux-arm64-musl",
        "122dd3751257a9e769d8c08b19d16e45f3e86c43a09e18d7182fc01c81143246",
    ),
}

codex_version = "0.172.0"
codex_sha256: dict[str, str] = {
    "x86_64": "a2342a8f7f68f088be30620ccfe9cb84162c93a6b56177855961cda3ed6be392",
    "aarch64": "0b99526c185a4425fe96a2214fb7b6a6a7f7c1471883b7afbebe97e15e83e79e",
}
codex_binary_sha256: dict[str, str] = {
    "x86_64": "ad83b94c093f0cdd8176a6bc8005a461bdf23a759863e157d40f562b8a9d664d",
    "aarch64": "28c24ad7fb3bf29c95cd66a12e72d2219f06170efefae8b02002ceb50e2866b9",
}

antigravity_version = "1.5.24"
antigravity_sha256: dict[tuple[str, str], tuple[str, str]] = {
    ("x86_64", "glibc"): (
        "x64",
        "65bbc9ed7e880eece4a7ff8a81c16fd7f469010384080708a531cf3f1fe1520e",
    ),
    ("aarch64", "glibc"): (
        "arm64",
        "f52384af98841b81c8ed47748301688a3df011e47da67c5f0592c525a64f2a36",
    ),
    ("x86_64", "musl"): (
        "x64_musl",
        "bf82fad6046865369f35deefa88ab495a9dcce15ece18aa6052524a3413f1c82",
    ),
    ("aarch64", "musl"): (
        "arm64_musl",
        "8e7544c22c1d2f48dddc4ea8a29d5ee6372d034fd65fe598c7e22960e398cd40",
    ),
}
antigravity_binary_sha256: dict[tuple[str, str], str] = {
    (
        "x86_64",
        "glibc",
    ): "4ac9bb6eb4814e0e9ecaa24b0b053214274cf17913e0395b288ed787f7fb29b9",
    (
        "aarch64",
        "glibc",
    ): "0c313e59b08766591c8a4d08d5559a138091df92d129950c51e3bdfd55464701",
    (
        "x86_64",
        "musl",
    ): "dde9c640b0b77fc5baa6bed4c66adb8a36fb8ddd6553b94614c72f04e2922b67",
    (
        "aarch64",
        "musl",
    ): "45e92688302e5faa4048505b5b41d09f6fd8501df5249fbe4c45785cd98e42c9",
}


agent_lock: dict[agent_name, agent_spec] = {
    agent_name.claude_code: agent_spec(
        name=agent_name.claude_code,
        builder="claude_code",
        version=claude_code_version,
        binary="claude",
        runtime_apt=("procps",),
    ),
    agent_name.codex: agent_spec(
        name=agent_name.codex,
        builder="codex",
        version=codex_version,
        binary="codex",
        runtime_apt=("ripgrep",),
    ),
    agent_name.antigravity_cli: agent_spec(
        name=agent_name.antigravity_cli,
        builder="antigravity",
        version=antigravity_version,
        binary="agy",
        runtime_apt=("findutils",),
    ),
    agent_name.terminus_2: agent_spec(
        name=agent_name.terminus_2,
        builder="terminus_2",
        version=None,
        binary=None,
        runtime_apt=("tmux",),
    ),
}


detect_arch_libc_sh = 'arch="$(uname -m)"; if [ -e /lib/ld-musl-x86_64.so.1 ] || [ -e /lib/ld-musl-aarch64.so.1 ] || (ldd --version 2>&1 || true) | grep -qi musl; then libc=musl; else libc=glibc; fi'


def render_antigravity_fetch_run() -> str:
    cases = " ".join(
        f'{arch}:{libc}) target="{target}"; sha="{sha}"; bin_sha="{antigravity_binary_sha256[(arch, libc)]}" ;;'
        for (arch, libc), (target, sha) in antigravity_sha256.items()
    )
    url = f"https://github.com/google-antigravity/antigravity-cli/releases/download/{antigravity_version}/agy_cli_linux_${{target}}.tar.gz"
    steps = [
        "set -eu",
        detect_arch_libc_sh,
        f'case "${{arch}}:${{libc}}" in {cases} *) echo "unsupported target: ${{arch}}:${{libc}}" >&2; exit 1 ;; esac',
        f'curl -fsSL "{url}" -o /tmp/agy.tar.gz',
        "printf '%s  %s\\n' \"$sha\" /tmp/agy.tar.gz | sha256sum -c -",
        "tar -xzf /tmp/agy.tar.gz -C /tmp antigravity",
        "printf '%s  %s\\n' \"$bin_sha\" /tmp/antigravity | sha256sum -c -",
        f"install -m 0755 /tmp/antigravity {agent_stage_bin_dir}/agy",
        "rm -f /tmp/agy.tar.gz /tmp/antigravity",
    ]
    return "RUN " + "; ".join(steps)


def render_codex_fetch_run() -> str:
    cases = " ".join(
        f'{arch}) sha="{sha}"; bin_sha="{codex_binary_sha256[arch]}" ;;'
        for arch, sha in codex_sha256.items()
    )
    member = "codex-${arch}-unknown-linux-musl"
    url = f"https://github.com/openai/codex/releases/download/rust-v{codex_version}/{member}.tar.gz"
    steps = [
        "set -eu",
        'arch="$(uname -m)"',
        f'case "$arch" in {cases} *) echo "unsupported arch: $arch" >&2; exit 1 ;; esac',
        f'curl -fsSL "{url}" -o /tmp/codex.tar.gz',
        "printf '%s  %s\\n' \"$sha\" /tmp/codex.tar.gz | sha256sum -c -",
        f'tar -xzf /tmp/codex.tar.gz -C /tmp "{member}"',
        f'printf \'%s  %s\\n\' "$bin_sha" "/tmp/{member}" | sha256sum -c -',
        f'install -m 0755 "/tmp/{member}" {agent_stage_bin_dir}/codex',
        f'rm -f /tmp/codex.tar.gz "/tmp/{member}"',
    ]
    return "RUN " + "; ".join(steps)


def render_claude_code_fetch_run() -> str:
    cases = " ".join(
        f'{arch}:{libc}) plat="{plat}"; sha="{sha}" ;;'
        for (arch, libc), (plat, sha) in claude_code_sha256.items()
    )
    url = f"https://downloads.claude.ai/claude-code-releases/{claude_code_version}/${{plat}}/claude"
    steps = [
        "set -eu",
        detect_arch_libc_sh,
        f'case "${{arch}}:${{libc}}" in {cases} *) echo "unsupported target: ${{arch}}:${{libc}}" >&2; exit 1 ;; esac',
        f'curl -fsSL "{url}" -o /tmp/claude',
        "printf '%s  %s\\n' \"$sha\" /tmp/claude | sha256sum -c -",
        f"install -m 0755 /tmp/claude {agent_stage_bin_dir}/claude",
        "rm -f /tmp/claude",
    ]
    return "RUN " + "; ".join(steps)


def strip_digest_ref_tag(ref: str) -> str:
    if "@sha256:" not in ref:
        return ref
    name, digest = ref.split("@", 1)
    slash_idx = name.rfind("/")
    colon_idx = name.rfind(":")
    if colon_idx > slash_idx:
        name = name[:colon_idx]
    return f"{name}@{digest}"


def has_native_agent_binaries(agents: Sequence[agent_name]) -> bool:
    return any(agent_lock[name].binary is not None for name in agents)


def render_agent_binary_attestation_script(
    name: agent_name,
    *,
    agent_user: str,
    hc_ria_bin: str,
) -> str:
    spec = agent_lock[name]
    if spec.binary is None:
        raise ValueError(f"agent {name!r} has no native binary to attest")
    bin_name = spec.binary
    bin_path = f"{runtime_bin_dir}/{bin_name}"
    quoted_user = shlex.quote(agent_user)
    quoted_hb = shlex.quote(hc_ria_bin)

    match name:
        case agent_name.claude_code:
            sha_cases = " ".join(
                f'{arch}:{libc}) sha="{sha}" ;;'
                for (arch, libc), (_, sha) in claude_code_sha256.items()
            )
            sha_switch = f'case "${{arch}}:${{libc}}" in {sha_cases} *) echo "unsupported target: ${{arch}}:${{libc}}" >&2; exit 1 ;; esac'
            hook_check = """test ! -e "$ria_home/.local/bin/claude"
test ! -L "$ria_home/.local/bin/claude\""""
        case agent_name.codex:
            sha_cases = " ".join(
                f'{arch}) sha="{sha}" ;;' for arch, sha in codex_binary_sha256.items()
            )
            sha_switch = f'case "$arch" in {sha_cases} *) echo "unsupported arch: $arch" >&2; exit 1 ;; esac'
            hook_check = """test ! -e "$ria_home/.local/bin/codex"
test ! -L "$ria_home/.local/bin/codex"
test ! -e "$ria_home/.nvm/nvm.sh"
test ! -L "$ria_home/.nvm/nvm.sh\""""
        case agent_name.antigravity_cli:
            sha_cases = " ".join(
                f'{arch}:{libc}) sha="{sha}" ;;'
                for (arch, libc), sha in antigravity_binary_sha256.items()
            )
            sha_switch = f'case "${{arch}}:${{libc}}" in {sha_cases} *) echo "unsupported target: ${{arch}}:${{libc}}" >&2; exit 1 ;; esac'
            hook_check = f"""test -d "$ria_home/.local"
test ! -L "$ria_home/.local"
test -d "$ria_home/.local/bin"
test ! -L "$ria_home/.local/bin"
test -L "$ria_home/.local/bin/agy"
test "$(readlink "$ria_home/.local/bin/agy")" = "{bin_path}\""""
        case agent_name.terminus_2:
            raise ValueError("terminus-2 has no native binary to attest")

    return f"""set -eu
orig_path="${{PATH:-}}"
PATH=/usr/sbin:/usr/bin:/sbin:/bin
export PATH
check_root_dir() {{
  d="$1"
  test -d "$d"
  test ! -L "$d"
  st="$(stat -c '%u %a' "$d")"
  du="${{st%% *}}"
  dm="${{st#* }}"
  test "$du" -eq 0
  test $((0$dm & 022)) -eq 0
}}
check_root_path_dir() {{
  d="$1"
  if [ -L "$d" ]; then
    test "$(stat -c '%u' "$d")" -eq 0
  fi
  test -d "$d"
  st="$(stat -L -c '%u %a' "$d")"
  du="${{st%% *}}"
  dm="${{st#* }}"
  test "$du" -eq 0
  test $((0$dm & 022)) -eq 0
}}
check_root_file() {{
  f="$1"
  test -f "$f"
  test ! -L "$f"
  st="$(stat -c '%u %g %a %h' "$f")"
  set -- $st
  test "$1" -eq 0
  test "$2" -eq 0
  test "$3" = "755"
  test "$4" -eq 1
}}
check_root_dir /
check_root_dir /usr
check_root_dir /usr/local
check_root_dir /usr/local/bin
check_root_file {shlex.quote(bin_path)}
check_root_file {quoted_hb}
hb_anc="{hc_ria_bin.rsplit("/", 1)[0]}"
while [ "$hb_anc" != "/" ] && [ -n "$hb_anc" ]; do
  check_root_dir "$hb_anc"
  hb_anc="${{hb_anc%/*}}"
  [ -n "$hb_anc" ] || hb_anc="/"
done
{detect_arch_libc_sh}
{sha_switch}
printf '%s  %s\\n' "$sha" {shlex.quote(bin_path)} | sha256sum -c -
ria_pw="$(getent passwd {quoted_user} 2>/dev/null || awk -F: -v u={quoted_user} '$1==u{{print;exit}}' /etc/passwd)"
test -n "$ria_pw"
ria_uid="$(printf '%s' "$ria_pw" | cut -d: -f3)"
ria_gid="$(printf '%s' "$ria_pw" | cut -d: -f4)"
ria_home="$(printf '%s' "$ria_pw" | cut -d: -f6)"
test "$ria_uid" -ge 1000
test "$ria_uid" -ne 65534
test "$ria_gid" -ne 0
case " $(id -G {quoted_user}) " in *" 0 "*) exit 1 ;; esac
case "$ria_home" in /*) ;; *) exit 1 ;; esac
test "$ria_home" != "/"
test "$ria_home" != "/nonexistent"
test -d "$ria_home"
test ! -L "$ria_home"
{hook_check}
test -n "$orig_path"
case ":$orig_path:" in *::*) exit 1 ;; esac
seen_bin=0
old_ifs="$IFS"
IFS=":"
set -f
for seg in $orig_path; do
  case "$seg" in /*) ;; *) exit 1 ;; esac
  if [ "$seg" = "/usr/local/bin" ]; then
    seen_bin=1
    continue
  fi
  test ! -e "$seg/{bin_name}"
  test ! -L "$seg/{bin_name}"
  anc="$seg"
  while [ "$anc" != "/" ] && [ ! -e "$anc" ] && [ ! -L "$anc" ]; do
    anc="${{anc%/*}}"
    [ -n "$anc" ] || anc="/"
  done
  check_root_path_dir "$anc"
  walk="$anc"
  while [ "$walk" != "/" ] && [ -n "$walk" ]; do
    check_root_path_dir "$walk"
    walk="${{walk%/*}}"
    [ -n "$walk" ] || walk="/"
  done
done
set +f
IFS="$old_ifs"
test "$seen_bin" -eq 1
PATH="$orig_path"
export PATH
test "$(command -v {bin_name})" = {shlex.quote(bin_path)}"""


def is_missing_agent_version(spec: agent_spec, sep: str) -> bool:
    return spec.version is not None and not sep


def has_forbidden_agent_version(spec: agent_spec, sep: str) -> bool:
    return spec.version is None and bool(sep)


def is_invalid_baked_agent_entry(
    name: str,
    sep: str,
    version: str,
    valid_names: set[str],
) -> bool:
    return not name or (bool(sep) and not version) or name not in valid_names


def render_agent_runtime_layers(agents: Sequence[agent_name]) -> list[str]:
    if not agents:
        return []
    pkgs: list[str] = list(base_agent_apt_packages)
    for name in agents:
        for pkg in agent_lock[name].runtime_apt:
            if pkg not in pkgs:
                pkgs.append(pkg)
    quoted_pkgs = " ".join(shlex.quote(pkg) for pkg in pkgs)
    lines = [
        f"RUN if command -v apt-get >/dev/null 2>&1; then apt-get update && apt-get install -y --no-install-recommends -- {quoted_pkgs} && rm -rf /var/lib/apt/lists/*; elif command -v apk >/dev/null 2>&1; then apk add --no-cache -- {quoted_pkgs}; else echo 'unsupported package manager' >&2; exit 1; fi"
    ]
    for name in agents:
        binary = agent_lock[name].binary
        if binary is not None:
            lines.append(
                f"COPY --from={agent_stage_name} {agent_stage_bin_dir}/{binary} {runtime_bin_dir}/{binary}"
            )
    if "antigravity-cli" in agents:
        lines.append('ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"')
    return lines


def render_agent_post_user_layers(
    agents: Sequence[agent_name], user: str | int
) -> list[str]:
    if "antigravity-cli" not in agents:
        return []
    user_token = str(user).partition(":")[0]
    quoted = shlex.quote(user_token)
    steps = [
        "set -eu",
        f'ria_pw="$(getent passwd {quoted})"',
        'ria_uid="$(printf \'%s\' "$ria_pw" | cut -d: -f3)"',
        'ria_gid="$(printf \'%s\' "$ria_pw" | cut -d: -f4)"',
        'ria_home="$(printf \'%s\' "$ria_pw" | cut -d: -f6)"',
        'test -n "$ria_uid"',
        'test -n "$ria_gid"',
        'test -n "$ria_home"',
        'test "$ria_home" != "/"',
        'test "$ria_home" != "/nonexistent"',
        'test -d "$ria_home"',
        'mkdir -p "$ria_home/.local/bin"',
        f'ln -sf {runtime_bin_dir}/agy "$ria_home/.local/bin/agy"',
        'chown -h "$ria_uid:$ria_gid" "$ria_home/.local" "$ria_home/.local/bin" "$ria_home/.local/bin/agy"',
    ]
    return ["RUN " + "; ".join(steps)]


def render_agent_fetch_stage(base_ref: str, agents: Sequence[agent_name]) -> list[str]:
    if not has_native_agent_binaries(agents):
        return []
    tagless = strip_digest_ref_tag(base_ref)
    setup_fetch = "; ".join(
        [
            "set -eu",
            f"mkdir -p {agent_stage_bin_dir}",
            "if command -v apt-get >/dev/null 2>&1; then apt-get update; apt-get install -y --no-install-recommends curl ca-certificates; rm -rf /var/lib/apt/lists/*; elif command -v apk >/dev/null 2>&1; then apk add --no-cache curl ca-certificates; else echo 'unsupported package manager' >&2; exit 1; fi",
        ]
    )
    lines = [
        f"FROM {tagless} AS {agent_stage_name}",
        f"RUN {setup_fetch}",
    ]
    for name in agents:
        match name:
            case agent_name.claude_code:
                lines.append(render_claude_code_fetch_run())
            case agent_name.codex:
                lines.append(render_codex_fetch_run())
            case agent_name.antigravity_cli:
                lines.append(render_antigravity_fetch_run())
            case agent_name.terminus_2:
                pass
    return lines


def render_agent_attestation_dockerfile_layers(
    name: agent_name,
    *,
    agent_user: str,
    hc_ria_bin: str,
) -> list[str]:
    script = render_agent_binary_attestation_script(
        name,
        agent_user=agent_user,
        hc_ria_bin=hc_ria_bin,
    )
    return [
        "USER root",
        f"RUN {json.dumps(['/bin/sh', '-ec', script])}",
    ]


def parse_baked_agent_specs(entries: Sequence[str]) -> dict[str, str | None]:
    baked: dict[str, str | None] = {}
    valid_names = {item.value for item in agent_name}
    for entry in entries:
        cleaned = entry.strip()
        if not cleaned:
            raise ValueError("empty entry in metadata.ria.agents")
        name, sep, version = cleaned.partition("@")
        if is_invalid_baked_agent_entry(
            name,
            sep,
            version,
            valid_names,
        ):
            raise ValueError(f"invalid metadata.ria.agents entry: {entry!r}")
        if name in baked:
            raise ValueError(f"duplicate agent in metadata.ria.agents: {name!r}")
        spec = agent_lock[agent_name(name)]
        if has_forbidden_agent_version(spec, sep):
            raise ValueError(
                f"agent {name!r} in metadata.ria.agents cannot declare a version: {entry!r}"
            )
        if is_missing_agent_version(spec, sep):
            raise ValueError(
                f"agent {name!r} in metadata.ria.agents must pin a version: {entry!r}"
            )
        baked[name] = version if sep else None
    return baked


def format_baked_agent_spec(name: agent_name) -> str:
    spec = agent_lock[name]
    if spec.version is None:
        return spec.name
    return f"{spec.name}@{spec.version}"
