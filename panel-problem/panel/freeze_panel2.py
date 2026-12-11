"""Freeze protocol_panel2.md and the implementation (protocol_panel2.md Section 8): SHA-256 of every listed file, written once, before
the fresh2 start states, any fresh2 reference or any post-freeze model build.

    python freeze_panel2.py write    -> ../panel2.sha256 (refuses if it exists)
    python freeze_panel2.py verify   -> "matches" or the changed files
require() is called by every script that creates post-freeze results; it stops unless panel2.sha256 exists and matches.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "panel2.sha256"
FILES = ["protocol_panel2.md", "rom.py"] + [f"panel/{n}" for n in (
    "marguerre.py", "panel_fast.py", "check_transient.py", "check_batch.py", "qualify_mesh.py", "startstate_check.py", "preflight.py",
    "rule_panel.py", "condensed_rom.py", "panel_cases.py", "panel_references.py", "panel_r4_gate.py", "panel_arms.py", "panel_score.py",
    "panel2_set.py", "rule_v2.py", "panel2_score.py", "panel2_run.py", "freeze_panel2.py")] + [
    "results/panel/preflight2.json", "results/panel/models2_smoke/v2B_model.npz", "results/panel/models2_smoke/v2B_model.json",
    "results/panel/models2_smoke/v2A_model.npz", "results/panel/models2_smoke/v2A_model.json"]


def digests():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def changed():
    if not RECORD.exists():
        return ["(no record)"]
    rec = dict(line.split("  ", 1)[::-1] for line in RECORD.read_text().splitlines() if line.strip())
    now = digests()
    return [f for f in FILES if rec.get(f) != now[f]] + [f for f in rec if f not in now]


def require():
    bad = changed()
    if bad:
        raise SystemExit(f"panel2 freeze not verified: {bad[:5]}")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        if RECORD.exists():
            raise SystemExit("already frozen; a change is a deviation to be logged in deviations.md")
        RECORD.write_text("".join(f"{h}  {f}\n" for f, h in digests().items()))
        print(f"written: {len(FILES)} files")
    elif sys.argv[1:] == ["verify"]:
        bad = changed()
        print("matches" if not bad else f"changed: {bad}")
