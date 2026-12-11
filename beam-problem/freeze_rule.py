"""Record the SHA-256 of rule.md (once, before any evaluation release is integrated) and verify it.

Usage: python freeze_rule.py write | verify
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULE, RECORD = HERE / "rule.md", HERE / "rule.sha256"


def digest():
    return hashlib.sha256(RULE.read_bytes()).hexdigest()


def verify():
    return RECORD.exists() and RECORD.read_text(encoding="utf-8").split()[0] == digest()


def require():
    if not verify():
        raise SystemExit("rule.md is not frozen or has changed since it was frozen")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        if RECORD.exists():
            raise SystemExit("already frozen; a change is a deviation to be logged in deviations.md")
        evaluation = list((HERE / "results").glob("stage3*"))
        if evaluation:
            raise SystemExit(f"evaluation results already exist: {evaluation}")
        RECORD.write_text(f"{digest()}  rule.md\n", encoding="utf-8")
        print("frozen", digest())
    elif sys.argv[1:] == ["verify"]:
        print("matches" if verify() else "DIFFERS")
        sys.exit(0 if verify() else 1)
    else:
        sys.exit(__doc__)
