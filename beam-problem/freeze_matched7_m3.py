"""Addendum to the matched seven-dual development lock for stage M3 (D71-D74). Written once, before any D reference or prediction exists.

Records the SHA-256 of the M3 scripts and of the interpretation choices the protocol leaves open:
  * the transfer gate and the headroom label use the finer reference grid (k = 4); k = 3 is reported as a sensitivity and a differing decision is
    flagged as resolution-sensitive;
  * scores follow section 7 (own-peak error; energy-scaled error for weak modes, weak flags from each reference grid; S = max normalized error;
    pass if S < 1; failed runs score infinity), with the total starting level (strain plus kinetic, in E0) as L;
  * the FE step refinement of each D start is reported (k = 3 scored as a prediction of k = 4, below one tenth of tolerance) and is not a gate.
Usage: python freeze_matched7_m3.py write | verify
"""
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("matched7_ref.py", "matched7_m3.py", "freeze_matched7_m3.py", "results/matched7/logs/run_refs.sh", "results/matched7/logs/launch_refs.ps1")
RECORD = HERE / "matched7_m3.sha256"
NOTES = ["transfer gate and headroom label on the finer grid k = 4; k = 3 as sensitivity",
         "section 7 scoring with grid-specific weak flags and total starting level as L",
         "FE step refinement of each D start reported, not a gate"]


def digests():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES}


def verify():
    import freeze_matched7_dev
    if not RECORD.exists() or not freeze_matched7_dev.verify():
        return False
    saved = json.loads(RECORD.read_text(encoding="utf-8"))
    return saved["files"] == digests()


def require():
    if not verify():
        raise SystemExit("the M3 addendum is missing or a file changed")


def summary():
    return {k: v for k, v in json.loads(RECORD.read_text(encoding="utf-8")).items() if k != "files"}


def write():
    if RECORD.exists():
        raise SystemExit("already written")
    if list((HERE / "results" / "matched7" / "reference").glob("*.npz")) or (HERE / "results" / "matched7" / "m3_record.json").exists():
        raise SystemExit("D references or the M3 record exist: the addendum must precede them")
    RECORD.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "notes": NOTES, "files": digests()}, indent=1), encoding="utf-8")
    print("written", len(FILES), "files")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        write()
    elif sys.argv[1:] == ["verify"]:
        print("matches" if verify() else "DIFFERS")
        sys.exit(0 if verify() else 1)
    else:
        sys.exit(__doc__)
