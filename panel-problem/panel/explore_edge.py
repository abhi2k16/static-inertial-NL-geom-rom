"""EXPLORATORY (13 Dec 2026, after the second panel protocol was scored; R1-R32 are development data). Edge-strip study, step D1.

    python explore_edge.py metric   -> results/panel/explore_edge/metric_own.json

Does the frozen rule v2's linear metric "see" the difficulty of the R19/R20 footprint? For every footprint of R1-R32 (the release's own
load, sign irrelevant for this linear quantity) compute the missed strain signal of the rule's ranked basis,
    m(size) = 100 sqrt(sum_{omitted i} A_i^2) / sqrt(sum_{i<=200} A_i^2),   A_i = (g . phi_i)(phi_i' M u),   u = K^-1 p(footprint),
exactly as rule_v2.select computes it for library cells (same modes, gradient, ranking; no floor, since a footprint is not compared with the
library median). Sizes 40-96. Reported next to the 1/6-cell library statistics of the rule and, for R17-R32, the scored model B errors.
Reads rule_v2.select (frozen, read-only use), the start-state files (footprints) and the second protocol's score; writes nothing else.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import check_transient as ct
import rule_panel as rp
import rule_v2 as rv
from panel_fast import factor
from startstate_check import load_of

OUT = ct.OUT / "explore_edge"
SIZES = list(range(40, 97, 8))


def footprints():
    rows = {}
    for which in ("fresh", "fresh2"):
        cases = json.loads((ct.OUT / which / "startstates.json").read_text())["cases"]
        for c, v in cases.items():
            rows[c] = [tuple(b) for b in v["boxes"]]
    return rows


def metric():
    OUT.mkdir(parents=True, exist_ok=True)
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    phi, g, rank = sel["phi"], sel["g"], sel["rank"]
    fps = footprints()
    names = list(fps)
    P = np.column_stack([load_of(p.s, fps[c])[p.f] for c in names])
    U = factor(p.K).solve(P)
    A = (g @ phi)[:, None] * (phi.T @ np.asarray(p.M @ U))           # modes x footprints
    total = np.sqrt((A ** 2).sum(axis=0))
    own = {}
    for size in SIZES:
        keep = np.r_[np.arange(rv.N_BASE), rank[:size - rv.N_BASE]]
        miss = np.setdiff1d(np.arange(rv.N_MODES), keep)
        m = 100 * np.sqrt((A[miss] ** 2).sum(axis=0)) / total
        own[size] = {c: float(v) for c, v in zip(names, m)}
    score = json.loads((ct.OUT / "fresh2" / "score.json").read_text())["models"]["B"]["releases"]
    lib = {r["size"]: {k: r[k] for k in ("p90", "median", "max")} for r in sel["table"] if r["size"] in SIZES}
    rec = {"exploratory": True, "definition": __doc__.split("\n\n")[1], "sizes": SIZES, "own_metric_pct": own,
           "library_1_6_cells": lib, "rule_sizes": sel["size"], "model_B_error_pct_R17_R32": {c: score[c]["error_pct"] for c in score},
           "cpu_s": time.process_time() - c0}
    (OUT / "metric_own.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("sizes", sel["size"], "library 1/6 cells at 64:", lib.get(64))
    print("release  " + "  ".join(f"m@{s}" for s in SIZES) + "   B error (R17-R32)")
    for c in names:
        e = score.get(c, {}).get("error_pct")
        print(f"{c:5s} " + "  ".join(f"{own[s][c]:5.2f}" for s in SIZES) + (f"   {e:.3f}" if e is not None else ""))
    print(f"CPU {rec['cpu_s']:.1f} s")


if __name__ == "__main__":
    {"metric": metric}[sys.argv[1]]()
