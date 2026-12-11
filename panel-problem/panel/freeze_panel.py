"""Freeze protocol_panel.md and the implementation (protocol_panel.md Section 9): SHA-256 of every listed file, written once, before any
fresh reference or prediction exists; and verification.

    python freeze_panel.py write    -> static-inertia-trajectory-allocation/panel.sha256 (refuses if it exists or if fresh results exist)
    python freeze_panel.py verify   -> "matches" or the list of changed / missing files

Post-freeze scripts that create fresh results call require() first.
"""
import hashlib
import sys
from pathlib import Path

PANEL = Path(__file__).resolve().parent
STUDY = PANEL.parent
RES = STUDY / "results" / "panel"
RECORD = STUDY / "panel.sha256"
FILES = ["protocol_panel.md", "rom.py"] + [f"panel/{n}" for n in (
    "marguerre.py", "panel_fast.py", "check_transient.py", "check_batch.py", "qualify_mesh.py", "startstate_check.py", "preflight.py",
    "rule_panel.py", "condensed_rom.py", "panel_cases.py", "panel_references.py", "panel_arms.py", "panel_r4_gate.py", "panel_score.py",
    "freeze_panel.py")] + [f"results/panel/{n}" for n in (
    "preflight.json", "rule_dev/states.npz", "rule_dev/states.json", "models_dev/armA_model.npz", "models_dev/armA_model.json",
    "models_smoke/armB_model.npz", "models_smoke/armB_model.json")]


def digests():
    missing = [f for f in FILES if not (STUDY / f).exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    return {f: hashlib.sha256((STUDY / f).read_bytes()).hexdigest() for f in FILES}


def changed():
    if not RECORD.exists():
        return ["(not frozen)"]
    saved = dict(line.split("  ", 1)[::-1] for line in RECORD.read_text(encoding="utf-8").splitlines() if line.strip())
    now = {f: hashlib.sha256((STUDY / f).read_bytes()).hexdigest() if (STUDY / f).exists() else None for f in saved}
    return [f for f in saved if now[f] != saved[f]] + [f for f in FILES if f not in saved]


def require():
    bad = changed()
    if bad:
        raise SystemExit(f"panel freeze violated or absent: {bad}")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        if RECORD.exists():
            raise SystemExit("already frozen; a change is a deviation to be logged in deviations.md")
        fresh = [p for p in (RES / "fresh", RES / "models") if p.exists() and any(p.iterdir())]
        if fresh:
            raise SystemExit(f"fresh results already exist: {fresh}")
        d = digests()
        RECORD.write_text("".join(f"{h}  {f}\n" for f, h in d.items()), encoding="utf-8")
        print(f"frozen {len(d)} files")
    elif sys.argv[1:] == ["verify"]:
        bad = changed()
        print("matches" if not bad else f"DIFFERS: {bad}")
