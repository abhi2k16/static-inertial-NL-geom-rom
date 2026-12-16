"""Development lock of the matched seven-dual study (protocol_matched7_draft.md, Draft 2, section 4). Not the prospective freeze.

Records the SHA-256 of the draft, the case list, the checker, the study's code and the code it imports, the serialized A7 seeds and the M0/M1
records, plus the settings and the environment, once, before any FE decay response is used (stage M2). The earlier beam freezes must also verify.

Usage: python freeze_matched7_dev.py write | verify
"""
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("protocol_matched7_draft.md", "matched7_cases.json", "check_matched7_cases.py", "matched7_model.py", "matched7_run.py",
         "matched7_m2.py", "freeze_matched7_dev.py", "flatbeam.py", "rom.py", "stage1.py", "stage3.py", "stage3_m2.py", "stage3_m2_duals.py",
         "robustness_duals.py", "prospective.py", "prospective_arms.py", "static_rule.md",
         *[f"results/matched7/A7_seed{s}.npz" for s in range(1, 6)], "results/matched7/m0_record.json", "results/matched7/m1_record.json")
RECORD, LOCK = HERE / "matched7_dev.sha256", HERE / "matched7_dev_lock.json"


def digests():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES}


def earlier_freezes():
    import freeze_prospective
    import freeze_protocol
    import freeze_rule
    return all(m.verify() for m in (freeze_protocol, freeze_rule, freeze_prospective))


def verify():
    if not RECORD.exists() or not LOCK.exists():
        return False
    saved = dict(line.split()[::-1] for line in RECORD.read_text(encoding="utf-8").splitlines() if line.strip())
    return saved == digests() and earlier_freezes()


def require():
    if not verify():
        raise SystemExit("matched7 development lock is missing, or a locked file or an earlier beam freeze has changed")


def lock_summary():
    info = json.loads(LOCK.read_text(encoding="utf-8"))
    return {"written": info["written"], "draft_sha256": info["files"]["protocol_matched7_draft.md"], "n_files": len(info["files"])}


def write():
    if RECORD.exists() or LOCK.exists():
        raise SystemExit("already locked; a change is a deviation to be logged in deviations.md")
    for stage in ("m2_record.json", "d_record.json"):
        if (HERE / "results" / "matched7" / stage).exists():
            raise SystemExit(f"{stage} exists: the lock must precede it")
    import fea_engine
    import numpy
    import scipy
    import matched7_model as X
    import stage3_m2 as M
    root = Path(fea_engine.__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()
    info = {"written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "purpose": "development lock before stage M2 (P4 calibration and gate)",
            "files": digests(), "earlier_beam_freezes_verified": earlier_freezes(),
            "settings": {"authority_limit": X.LIMIT, "jacobian_step": X.STEP, "ridge_on_b": X.RIDGE_B, "seeds": list(M.SEEDS),
                         "p4_reproduction_tolerance": 1e-8, "primary_seed": 1},
            "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__, "platform": platform.platform()},
            "fea_engine": {"path": str(root), "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}}
    RECORD.write_text("".join(f"{d}  {f}\n" for f, d in info["files"].items()), encoding="utf-8")
    LOCK.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("locked", len(info["files"]), "files; fea_engine", info["fea_engine"]["commit"][:7], "earlier freezes verified:", info["earlier_beam_freezes_verified"])


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        write()
    elif sys.argv[1:] == ["verify"]:
        print("matches" if verify() else "DIFFERS")
        sys.exit(0 if verify() else 1)
    else:
        sys.exit(__doc__)
