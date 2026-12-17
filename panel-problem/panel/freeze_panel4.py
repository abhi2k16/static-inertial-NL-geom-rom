"""Freeze protocol_panel4.md and the Set IV implementation: SHA-256 of every listed file, written once, before the fresh4 start states, any
fresh4 model, prediction or reference. Everything frozen by panel3.sha256 (and, through it, panel2.sha256) is verified by require().

    python freeze_panel4.py status   -> which listed files exist (no hashing record is written)
    python freeze_panel4.py write    -> ../panel4.sha256 (refuses if it exists or a listed file is missing)
    python freeze_panel4.py verify   -> "matches" or the changed files

The frozen protocol is protocol_panel4.md: the author copies protocol_panel4_draft.md to it (removing the DRAFT status line) at approval.
"""
import hashlib
import sys
from pathlib import Path

import freeze_panel3

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "panel4.sha256"
FILES = ["protocol_panel4.md", "panel3.sha256"] + [f"panel/{n}" for n in ("panel4_run.py", "panel4_select.py", "freeze_panel4.py")] + [
    "results/panel/panel4_draft/selection.json", "results/panel/panel4_draft/preflight.json",
    "results/panel/models2/v2B_model.npz", "results/panel/models2/v2B_model.json"]


def missing():
    return [f for f in FILES if not (ROOT / f).exists()]


def digests():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def changed():
    if not RECORD.exists():
        return ["(no record)"]
    rec = dict(line.split("  ", 1)[::-1] for line in RECORD.read_text().splitlines() if line.strip())
    gone = missing()
    if gone:
        return gone
    now = digests()
    return [f for f in FILES if rec.get(f) != now[f]] + [f for f in rec if f not in now]


def require():
    freeze_panel3.require()
    bad = changed()
    if bad:
        raise SystemExit(f"panel4 freeze not verified: {bad[:5]}")


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["status"]:
        print("missing:", missing() or "none", "| record:", RECORD.exists())
    elif cmd == ["write"]:
        if RECORD.exists():
            raise SystemExit("already frozen; a change is a deviation to be logged in deviations4.md")
        if missing():
            raise SystemExit(f"cannot freeze, missing: {missing()}")
        freeze_panel3.require()
        RECORD.write_text("".join(f"{h}  {f}\n" for f, h in digests().items()))
        print(f"written: {len(FILES)} files")
    elif cmd == ["verify"]:
        bad = changed()
        print("matches" if not bad else f"changed: {bad}")
