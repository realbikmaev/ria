import ipaddress
import re
import socket
from collections.abc import Sequence

restricted_ipv4_networks: tuple[ipaddress.IPv4Network, ...] = tuple(
    ipaddress.IPv4Network(cidr)
    for cidr in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
    )
)

restricted_ipv6_networks: tuple[ipaddress.IPv6Network, ...] = tuple(
    ipaddress.IPv6Network(cidr)
    for cidr in (
        "::/128",
        "::1/128",
        "::ffff:0:0/96",
        "::ffff:0:0:0/96",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "100::/64",
        "2001::/23",
        "2001:db8::/32",
        "2002::/16",
        "3ffe::/16",
        "3fff::/20",
        "5f00::/16",
        "fc00::/7",
        "fe80::/10",
        "fec0::/10",
        "ff00::/8",
    )
)

blocked_allowlist_hosts = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.goog",
        "metadata.google.internal",
        "host.docker.internal",
        "gateway.docker.internal",
        "host.containers.internal",
        "nip.io",
        "sslip.io",
        "xip.io",
        "localtest.me",
        "lvh.me",
        "vcap.me",
    }
)

blocked_allowlist_suffixes = (
    ".localhost",
    ".localhost.localdomain",
    ".localdomain",
    ".local",
    ".internal",
    ".metadata.goog",
    ".home.arpa",
    ".arpa",
    ".svc",
    ".nip.io",
    ".sslip.io",
    ".xip.io",
    ".localtest.me",
    ".lvh.me",
    ".vcap.me",
)

wildcard_prefix_len = 2

hostname_label_re = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")

tld_label_re = re.compile(r"(?:[a-z]{2,63}|xn--[a-z0-9-]{1,59})")

allowed_dns_families = frozenset({socket.AF_INET, socket.AF_INET6})

min_hostname_labels = 2

max_hostname_length = 253

invalid_hostname_chars = frozenset({"/", ":", "@", "?", "#"})

ascii_del = 127

ascii_space = 32


def has_too_few_labels(labels: list[str]) -> bool:
    return len(labels) < min_hostname_labels


def is_invalid_wildcard_domain(check_domain: str) -> bool:
    return "*" in check_domain or len(check_domain) > max_hostname_length


def is_blocked_allowlist_hostname(lowered: str) -> bool:
    return lowered in blocked_allowlist_hosts or lowered.endswith(
        blocked_allowlist_suffixes
    )


def has_invalid_hostname_chars(lowered: str) -> bool:
    return not lowered or any(ch in invalid_hostname_chars for ch in lowered)


def is_in_restricted_ipv4_network(addr: ipaddress.IPv4Address) -> bool:
    return any(addr in bad for bad in restricted_ipv4_networks)


def is_in_restricted_ipv6_network(addr: ipaddress.IPv6Address) -> bool:
    return any(addr in bad for bad in restricted_ipv6_networks)


def has_mapped_restricted_ipv4(addr: ipaddress.IPv6Address) -> bool:
    return addr.ipv4_mapped is not None and is_restricted_ip_address(addr.ipv4_mapped)


def is_restricted_ip_address(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.is_site_local:
            return True
        if has_mapped_restricted_ipv4(addr):
            return True
        if is_in_restricted_ipv6_network(addr):
            return True
    elif is_in_restricted_ipv4_network(addr):
        return True
    return (
        addr.is_unspecified
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_private
        or addr.is_multicast
        or addr.is_reserved
        or not addr.is_global
    )


def is_restricted_ip_network(
    net: ipaddress.IPv4Network | ipaddress.IPv6Network,
) -> bool:
    if isinstance(net, ipaddress.IPv6Network):
        if net.is_site_local:
            return True
        if any(net.overlaps(bad) for bad in restricted_ipv6_networks):
            return True
    elif any(net.overlaps(bad) for bad in restricted_ipv4_networks):
        return True
    return (
        net.prefixlen == 0
        or net.is_unspecified
        or net.is_loopback
        or net.is_link_local
        or net.is_private
        or net.is_multicast
        or net.is_reserved
        or not net.is_global
    )


def is_restricted_ip_or_network(raw: str) -> bool | None:
    if "%" in raw:
        return True
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        try:
            net = ipaddress.ip_network(raw, strict=True)
        except ValueError:
            return None
        return is_restricted_ip_network(net)
    return is_restricted_ip_address(addr)


def is_invalid_raw_host(host: str) -> bool:
    return (
        not host
        or host != host.strip()
        or has_control_chars(host)
        or any(ch.isspace() for ch in host)
        or host.startswith("-")
    )


def validate_allowed_host(host: str) -> str:
    if is_invalid_raw_host(host):
        raise ValueError(f"invalid allowed host: {host!r}")
    ip_check = is_restricted_ip_or_network(host)
    if ip_check is True:
        raise ValueError(
            f"allowed host cannot target non-global/private/metadata IP or CIDR: {host!r}"
        )
    if ip_check is False:
        return host

    lowered = host.lower()
    if lowered.endswith(".."):
        raise ValueError(f"invalid allowed hostname: {host!r}")
    lowered = lowered.rstrip(".")
    if has_invalid_hostname_chars(lowered):
        raise ValueError(f"invalid allowed hostname: {host!r}")
    if is_blocked_allowlist_hostname(lowered):
        raise ValueError(
            f"allowed host cannot target local or metadata hostname: {host!r}"
        )

    is_wildcard = lowered.startswith("*.")
    check_domain = lowered[wildcard_prefix_len:] if is_wildcard else lowered
    if is_invalid_wildcard_domain(check_domain):
        raise ValueError(f"invalid wildcard host pattern: {host!r}")
    labels = check_domain.split(".")
    if has_too_few_labels(labels):
        raise ValueError(
            f"allowed host must specify at least a domain and TLD: {host!r}"
        )
    if not all(hostname_label_re.fullmatch(label) for label in labels):
        raise ValueError(f"invalid allowed hostname: {host!r}")
    if not tld_label_re.fullmatch(labels[-1]):
        raise ValueError(f"invalid allowed hostname TLD: {host!r}")
    for label in labels:
        if label.startswith("xn--"):
            try:
                decoded = label.encode("ascii").decode("idna")
            except UnicodeError as err:
                raise ValueError(
                    f"invalid punycode allowed hostname: {host!r}"
                ) from err
            if not decoded:
                raise ValueError(f"invalid punycode allowed hostname: {host!r}")
    return host


def is_unsupported_address_family(family: int) -> bool:
    return family not in allowed_dns_families


def resolve_public_dns_host(
    hostname: str,
    *,
    label: str,
    allow_nxdomain: bool = False,
) -> None:
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as err:
        if allow_nxdomain:
            return
        raise ValueError(
            f"{label} host {hostname!r} failed DNS resolution: {err}"
        ) from err
    except OSError as err:
        raise ValueError(
            f"{label} host {hostname!r} failed DNS resolution: {err}"
        ) from err
    if not infos:
        if allow_nxdomain:
            return
        raise ValueError(f"{label} host {hostname!r} resolved to no IP addresses")
    for family, _, _, _, sockaddr in infos:
        if is_unsupported_address_family(family):
            raise ValueError(
                f"{label} host {hostname!r} resolved to unsupported address family {family}"
            )
        raw_ip = str(sockaddr[0])
        if "%" in raw_ip:
            raise ValueError(
                f"{label} host {hostname!r} resolved to scoped address {raw_ip!r}"
            )
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError as err:
            raise ValueError(
                f"{label} host {hostname!r} resolved to invalid IP {raw_ip!r}"
            ) from err
        if is_restricted_ip_address(addr):
            raise ValueError(
                f"{label} host {hostname!r} resolved to non-global IP {raw_ip!r}"
            )


def is_ip_or_network_literal(raw_host: str) -> bool:
    return is_restricted_ip_or_network(raw_host) is not None


def has_control_chars(value: str) -> bool:
    return any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in value)


def validate_allowed_hosts(hosts: Sequence[str]) -> list[str]:
    return [validate_allowed_host(host) for host in hosts]


wildcard_probe_prefix = "ria-dns-probe"


def resolve_allowed_hosts_dns(hosts: Sequence[str], *, label: str) -> None:
    for raw_host in hosts:
        if is_ip_or_network_literal(raw_host):
            continue
        lowered = raw_host.lower().rstrip(".")
        if lowered.startswith("*."):
            domain = lowered[wildcard_prefix_len:]
            resolve_public_dns_host(
                domain,
                label=label,
                allow_nxdomain=True,
            )
            resolve_public_dns_host(
                f"{wildcard_probe_prefix}.{domain}",
                label=label,
                allow_nxdomain=True,
            )
        else:
            resolve_public_dns_host(
                lowered,
                label=label,
                allow_nxdomain=False,
            )
