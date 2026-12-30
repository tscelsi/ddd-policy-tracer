"""Short content hashes for stable identifiers."""

import hashlib


def short_hash(*values: str) -> str:
    """Hash the values in order, keeping the boundaries between them significant."""
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode()
        digest.update(f"{len(encoded)}:".encode())
        digest.update(encoded)
    return digest.hexdigest()[:20]
