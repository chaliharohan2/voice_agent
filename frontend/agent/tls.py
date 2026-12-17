"""Self-signed TLS certificate for serving the web UI on the local network.

Browsers only allow microphone access on secure pages (https:// or
http://localhost). A self-signed certificate is enough for a LAN demo: the
browser shows a warning once, and after accepting it the microphone works.
"""

from __future__ import annotations

import ipaddress
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psutil
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


def local_addresses() -> list[str]:
    """IPv4 addresses of this machine (loopback first)."""
    found = ["127.0.0.1"]
    for name, addrs in psutil.net_if_addrs().items():
        if name.startswith(("docker", "br-", "veth")):
            continue
        for addr in addrs:
            if addr.family == socket.AF_INET and addr.address not in found:
                found.append(addr.address)
    return found


def ensure_certificate(cert_dir: Path) -> tuple[Path, Path]:
    """Return (cert, key) paths, creating a certificate valid for this host if needed."""
    cert_path, key_path = cert_dir / "cert.pem", cert_dir / "key.pem"
    addresses = local_addresses()
    if cert_path.exists() and key_path.exists():
        try:
            cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
            san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            covered = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
            if set(addresses) <= covered and cert.not_valid_after_utc > datetime.now(timezone.utc) + timedelta(days=1):
                return cert_path, key_path
        except Exception:
            pass  # unreadable or outdated: regenerate below

    cert_dir.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    hostname = socket.gethostname()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Voice agent (self-signed)")])
    alt_names: list[x509.GeneralName] = [x509.DNSName("localhost"), x509.DNSName(hostname)]
    alt_names += [x509.IPAddress(ipaddress.ip_address(a)) for a in addresses]
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    key_path.chmod(0o600)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path
