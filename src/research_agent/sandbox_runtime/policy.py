"""URL allowlist policy. Stdlib only: it runs on the host (pre-check) and inside the container."""

import ipaddress
import re
import socket
from dataclasses import dataclass
from typing import Callable, Iterable
from urllib.parse import urlsplit

ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS = {80, 443}
BLOCKED_NAMES = {"localhost", "metadata", "metadata.google.internal"}
BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home.arpa")
_NUMERICISH = re.compile(r"[0-9a-fx.]+", re.IGNORECASE)
_ILLEGAL = re.compile(r"[\s\\\x00-\x1f\x7f]")

Resolver = Callable[[str], list[str]]


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str = ""


def _block(reason: str) -> Decision:
    return Decision(False, reason)


def default_resolver(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    return sorted({info[4][0] for info in infos})


def parse_domains(csv: str) -> tuple[str, ...]:
    domains = (d.strip().lower().lstrip("*.").lstrip(".") for d in csv.split(","))
    return tuple(d for d in domains if d)


def ip_is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        if ip.ipv4_mapped:
            return ip_is_public(str(ip.ipv4_mapped))
        if ip.sixtofour:
            return ip_is_public(str(ip.sixtofour))
        if ip.teredo or ip in ipaddress.ip_network("64:ff9b::/96"):
            return False
    return ip.is_global and not ip.is_multicast


def check_url(
    url: str, allowed_domains: Iterable[str] = (), resolver: Resolver = default_resolver
) -> Decision:
    """Allow only public http(s) URLs on ports 80/443, optionally restricted to given domains."""
    url = url.strip()
    if _ILLEGAL.search(url):
        return _block("illegal characters in url")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return _block("unparseable url or port")
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        return _block(f"scheme not allowed: {scheme or 'none'}")
    if "@" in parts.netloc:
        return _block("credentials in url")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        return _block("missing host")
    if port is not None and port not in ALLOWED_PORTS:
        return _block(f"port not allowed: {port}")

    domains = tuple(allowed_domains)
    if domains and not any(host == d or host.endswith("." + d) for d in domains):
        return _block("domain not on allowlist")
    if host in BLOCKED_NAMES or host.endswith(BLOCKED_SUFFIXES):
        return _block("internal hostname")

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        return Decision(True) if ip_is_public(str(literal)) else _block("non-public address")

    if _NUMERICISH.fullmatch(host):
        try:
            socket.inet_aton(host)  # decimal / hex / octal / short forms of an IPv4 address
        except OSError:
            pass
        else:
            return _block("non-canonical numeric host")

    try:
        addresses = resolver(host)
    except (OSError, UnicodeError):
        return _block("dns resolution failed")
    if not addresses:
        return _block("dns resolution failed")
    for address in addresses:
        if not ip_is_public(address):
            return _block(f"resolves to non-public address {address}")
    return Decision(True)
