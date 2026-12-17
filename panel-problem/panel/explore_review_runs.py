"""Exploratory nonlinear comparisons requested in review (17 Dec 2026, after all sets were scored; frozen files only read).

    python explore_review_runs.py all [workers]     builds, then predictions (existing files are skipped)
    python explore_review_runs.py score             -> results/panel/explore_fresh3/review/score.json

Fixed before running:
1. Effect of strain weighting at equal dimension (64 coordinates, 200 candidate modes, same condensation, start and integration):
   F64  the 64 lowest modes (one common model);
   P64  modes 1-40 + the 24 of modes 41-200 with the largest static participation |phi'p| / omega^2 * |phi| (one model per region; mode lists
        from screen_mesh/participation_comparison.json).
   Compared with the scored strain-weighted models V (common) and L (per region).
   Regions: R33, R37 (strips with misses), R35 (strip, L passed and V missed), R45 (control). Both directions: 8 cases.
2. Missing cell of the pool-dimension comparison: L96_200 for R37 (96 coordinates ranked within 200 modes), cases R37 and R38.
Scoring: the k = 6 references and the error of the protocol.
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import explore_fresh3_runs as e
import rule_v3 as v
from panel_score import own

OUT = v.ct.OUT / "explore_fresh3" / "review"
REG = ("R33", "R35", "R37", "R45")
BUILDS = ["L96_200_R37", "F64"] + [f"P64_{r}" for r in REG]
pair = lambda r: (r, f"R{int(r[1:]) + 1}")
PREDS = [("L96_200_R37", c) for c in pair("R37")] + [(("F64" if t == "F64" else f"P64_{r}"), c) for r in REG for t in ("F64", "P64") for c in pair(r)]


def build(tag):
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    c0 = time.process_time()
    p = v.rp.Panel()
    g = v.rv.strain_gradient(p, v.rv.strain_mask(p))
    lam, phi = v.rv.eigsh(p.K, k=200, M=p.M, sigma=0., which="LM", v0=np.random.default_rng(31).normal(size=len(g)))
    phi = phi[:, np.argsort(lam)]
    if tag == "F64":
        modes = np.arange(64)
    elif tag.startswith("P64"):
        part = json.loads((v.ct.OUT / "explore_fresh3" / "screen_mesh" / "participation_comparison.json").read_text())["regions"][tag[4:]]
        modes = np.r_[np.arange(40), np.array(part["smpf"]["additional_modes"]) - 1]
    else:
        a = v.own_amplitudes(p, dict(g=g, phi=phi), v.footprints()["R37"])
        modes = np.r_[np.arange(40), v.aware_rank(a)[:56]]
    assert len(set(modes.tolist())) == len(modes) == (96 if tag.startswith("L96") else 64)
    v.build_model(p, dict(phi=phi), modes, tag, OUT / "models", {"exploratory": True}, c0)


def predict(tag, case):
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    arrays, rec = e.run(OUT / "models" / f"{tag}_model.npz", case)
    stem = OUT / "pred" / f"pred_{tag}_{case}"
    np.savez(stem.with_suffix(".npz"), **arrays)
    stem.with_suffix(".json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def all_(workers="3"):
    def job(a):
        done = OUT / ("models" if a[0] == "build" else "pred") / (f"{a[1]}_model.json" if a[0] == "build" else f"pred_{a[1]}_{a[2]}.json")
        if not done.exists():
            r = subprocess.run([sys.executable, __file__, *a], capture_output=True, text=True)
            print(time.strftime("%H:%M"), *a, "rc", r.returncode, r.stderr[-300:] if r.returncode else "", flush=True)
    with ThreadPoolExecutor(int(workers)) as ex:
        list(ex.map(job, [("build", b) for b in BUILDS]))
        list(ex.map(job, [("predict", *q) for q in PREDS]))


def score():
    s3 = json.loads((v.ct.OUT / "fresh3" / "score.json").read_text())["rows"]
    out = {}
    for tag, c in PREDS:
        d = np.load(OUT / "pred" / f"pred_{tag}_{c}.npz")
        ref = np.load(e.D / "reference" / f"ref_{c}_k6.npz")["strain"]
        out[f"{tag.split('_R')[0]} {c}"] = own(d["strain"][:, 1], ref[:, 1]) if str(d["status"]) == "ok" else None
    res = {"exploratory": True, "reference_k": 6, "error_pct": out, "scored": {a: {c: s3[a][c]["error_pct"] for r in REG for c in pair(r)} for a in ("V", "L")},
           "offline_cpu_s": {b: json.loads((OUT / "models" / f"{b}_model.json").read_text())["cpu_s"]["offline_total"] for b in BUILDS}}
    (OUT / "score.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"build": build, "predict": predict, "all": all_, "score": score}[sys.argv[1]](*sys.argv[2:])
