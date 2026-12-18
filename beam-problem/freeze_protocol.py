"""Record the SHA-256 of protocol.md (once, before any code or run) and verify it later.

Usage: python freeze_protocol.py write | verify
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL, RECORD = HERE / "protocol.md", HERE / "protocol.sha256"


def digest():
    return hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()


def verify():
    return RECORD.exists() and RECORD.read_text(encoding="utf-8").split()[0] == digest()


def require():
    if not verify():
        raise SystemExit("protocol.md is not frozen or has changed since it was frozen")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        if RECORD.exists():
            raise SystemExit("already frozen; a change after freezing is a deviation to be logged in deviations.md")
        RECORD.write_text(f"{digest()}  protocol.md\n", encoding="utf-8")
        print("frozen", digest())
    elif sys.argv[1:] == ["verify"]:
        print("matches" if verify() else "DIFFERS")
        sys.exit(0 if verify() else 1)
    else:
        sys.exit(__doc__)
