"""Freeze protocol_panel3.md and the implementation (protocol_panel3 Section 9): SHA-256 of every listed file, written once, before the
fresh3 start states, any fresh3 reference or any post-freeze model build. The shared panel modules stay frozen by panel2.sha256, which
require() also verifies.

    python freeze_panel3.py write    -> ../panel3.sha256 (refuses if it exists)
    python freeze_panel3.py verify   -> "matches" or the changed files
"""
import hashlib
import sys
from pathlib import Path

import freeze_panel2

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "panel3.sha256"
FILES = ["protocol_panel3.md", "panel2.sha256"] + [f"panel/{n}" for n in (
    "panel3_set.py", "rule_v3.py", "panel3_ref.py", "panel3_score.py", "freeze_panel3.py")] + [
    "results/panel/preflight3.json", "results/panel/models3_smoke/L_R19_model.npz", "results/panel/models3_smoke/L_R19_model.json",
    "results/panel/models2/v2B_model.npz", "results/panel/models2/v2B_model.json"]


def digests():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def changed():
    if not RECORD.exists():
        return ["(no record)"]
    rec = dict(line.split("  ", 1)[::-1] for line in RECORD.read_text().splitlines() if line.strip())
    now = digests()
    return [f for f in FILES if rec.get(f) != now[f]] + [f for f in rec if f not in now]


def require():
    freeze_panel2.require()
    bad = changed()
    if bad:
        raise SystemExit(f"panel3 freeze not verified: {bad[:5]}")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        if RECORD.exists():
            raise SystemExit("already frozen; a change is a deviation to be logged in deviations3.md")
        freeze_panel2.require()
        RECORD.write_text("".join(f"{h}  {f}\n" for f, h in digests().items()))
        print(f"written: {len(FILES)} files")
    elif sys.argv[1:] == ["verify"]:
        bad = changed()
        print("matches" if not bad else f"changed: {bad}")
