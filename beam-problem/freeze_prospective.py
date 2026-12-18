"""Record the SHA-256 of static_rule.md and protocol_prospective.md (once, before any fresh reference exists) and verify them.

Usage: python freeze_prospective.py write | verify
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("static_rule.md", "protocol_prospective.md")
RECORD = HERE / "prospective.sha256"


def digests():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES}


def verify():
    if not RECORD.exists():
        return False
    saved = dict(line.split()[::-1] for line in RECORD.read_text(encoding="utf-8").splitlines() if line.strip())
    return saved == digests()


def require():
    if not verify():
        raise SystemExit("static_rule.md / protocol_prospective.md are not frozen or have changed since freezing")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        if RECORD.exists():
            raise SystemExit("already frozen; a change is a deviation to be logged in deviations.md")
        fresh = list((HERE / "results").glob("prospective*"))
        if fresh:
            raise SystemExit(f"prospective results already exist: {fresh}")
        RECORD.write_text("".join(f"{d}  {f}\n" for f, d in digests().items()), encoding="utf-8")
        print("frozen", digests())
    elif sys.argv[1:] == ["verify"]:
        print("matches" if verify() else "DIFFERS")
        sys.exit(0 if verify() else 1)
    else:
        sys.exit(__doc__)
