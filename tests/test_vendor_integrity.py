#!/usr/bin/env python3
"""Guard: vendored pLUTo tree is byte-identical to the pinned snapshot."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUTO = ROOT / "third_party" / "pluto"


def test_vendor_integrity():
    bad = []
    for line in (PLUTO / "MANIFEST.sha256").read_text().splitlines():
        digest, rel = line.split(None, 1)
        p = PLUTO / rel.strip()
        if not p.exists():
            bad.append(f"missing: {rel}")
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != digest:
            bad.append(f"MODIFIED: {rel}")
    assert not bad, "vendored pLUTo tree was edited:\n" + "\n".join(bad)
    print("vendor integrity: all manifest entries verified")


if __name__ == "__main__":
    test_vendor_integrity()
