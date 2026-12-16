"""Prospective freeze of the matched seven-dual study (protocol_matched7_draft.md, Draft 2, section 4, stage M4).

Signs off, by SHA-256 and with a timestamp, the draft (decision rules), the case list, the shared model, the calibration outputs, the D report and
references, the solver and scoring code, the environment and the FE engine revision. Written once, before any G prediction or reference exists;
local freezing is not public registration. The development lock, its M3 addendum and the earlier beam freezes must verify.

Usage: python freeze_matched7_prosp.py write | verify
"""
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("protocol_matched7_draft.md", "matched7_cases.json", "check_matched7_cases.py", "matched7_model.py", "matched7_run.py", "matched7_m2.py",
         "matched7_m3.py", "matched7_ref.py", "matched7_g.py", "freeze_matched7_dev.py", "freeze_matched7_m3.py", "freeze_matched7_prosp.py",
         "matched7_dev.sha256", "matched7_dev_lock.json", "matched7_m3.sha256", "results/matched7/logs/run_g.sh", "results/matched7/logs/launch_g.ps1", "flatbeam.py", "rom.py", "stage1.py", "stage3.py", "stage3_m2.py",
         "stage3_m2_duals.py", "robustness_duals.py", "prospective.py", "prospective_arms.py", "static_rule.md",
         *[f"results/matched7/A7_seed{s}.npz" for s in range(1, 6)], "results/matched7/m0_record.json", "results/matched7/m1_record.json",
         "results/matched7/m2_record.json", "results/matched7/m3_record.json",
         *[f"results/matched7/reference/{c}_k{k}.npz" for c in ("D71", "D72", "D73", "D74") for k in (3, 4)])
RECORD, LOCK = HERE / "matched7_prosp.sha256", HERE / "matched7_prosp_lock.json"


def digests():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES}


def prior_locks():
    import freeze_matched7_dev
    import freeze_matched7_m3
    return freeze_matched7_dev.verify() and freeze_matched7_m3.verify()


def verify():
    if not RECORD.exists() or not LOCK.exists():
        return False
    saved = dict(line.split()[::-1] for line in RECORD.read_text(encoding="utf-8").splitlines() if line.strip())
    return saved == digests() and prior_locks()


def require():
    if not verify():
        raise SystemExit("the matched7 prospective freeze is missing, or a frozen file or an earlier lock has changed")


def summary():
    info = json.loads(LOCK.read_text(encoding="utf-8"))
    return {"written": info["written"], "draft_sha256": info["files"]["protocol_matched7_draft.md"], "n_files": len(info["files"])}


def write():
    if RECORD.exists() or LOCK.exists():
        raise SystemExit("already frozen; a change is a deviation to be logged in deviations.md")
    g = HERE / "results" / "matched7" / "G"
    if g.exists() and any(g.iterdir()):
        raise SystemExit("G results exist: the freeze must precede them")
    import fea_engine
    import numpy
    import scipy
    root = Path(fea_engine.__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()
    info = {"written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "purpose": "prospective freeze before any G prediction or reference (stage M4)",
            "files": digests(), "prior_locks_verified": prior_locks(),
            "decision_history": ["development lock written before M2", "M2: P4 gate passed for seeds 1-5",
                                 "M3: transfer gate not triggered on either grid; A7 passes all four D starts with S 0.07-0.19 (headroom), C7 passes all four, "
                                 "worse than A7 on D73 (S 0.094 -> 0.638) and D74; the decision to proceed to G was taken after these results, "
                                 "without changing the correction, the cases or any rule"],
            "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__, "platform": platform.platform()},
            "fea_engine": {"path": str(root), "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}}
    RECORD.write_text("".join(f"{d}  {f}\n" for f, d in info["files"].items()), encoding="utf-8")
    LOCK.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("frozen", len(info["files"]), "files; prior locks verified:", info["prior_locks_verified"], "; fea_engine", info["fea_engine"]["commit"][:7],
          "clean" if not info["fea_engine"]["uncommitted_changes"] else "DIRTY")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        write()
    elif sys.argv[1:] == ["verify"]:
        print("matches" if verify() else "DIFFERS")
        sys.exit(0 if verify() else 1)
    else:
        sys.exit(__doc__)
