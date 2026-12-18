"""Paired scores of the matched seven-dual study for every sampling seed and both reference grids (post hoc, read-only).

    python matched7_sensitivity.py [output.csv]

Reads the sealed G predictions (results/matched7/G/pred) and the stored k=3 and k=4 references, verifies the seal, and scores each
static (A7) and calibrated (C7) prediction with the study's own metric (matched7_g.metrics). Writes one row per grid, release and seed:
k, seed, release, S_static, S_calibrated, gain_static_minus_calibrated. Runs no model and no FE simulation and changes no frozen file.
Default output: results/matched7/G/sensitivity.csv. A failed prediction scores infinity.
"""
import csv
import sys

import numpy as np

import flatbeam as F
import matched7_g as G


def main(out):
    K = G.Kind("G")
    G.verify_seal(K)
    beam = F.FlatBeam()
    lam = beam.lam
    primary = 4
    rows = []
    for k in (4, 3):
        for n in K.names:
            ref = np.load(K.ref / f"{n}_k{k}.npz")["q"][:, G.COLS]
            lev = G.level(K.cases[n])
            for s in K.seeds:
                S = {}
                for arm in G.ARMS:
                    q, status, _ = G.load_pred(K, arm, s, n)
                    S[arm] = G.metrics(q[:, :3], ref, lam, lev)["S"] if q is not None else float("inf")
                rows.append((k, s, n, S["A7"], S["C7"], S["A7"] - S["C7"]))
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["k", "seed", "release", "S_static", "S_calibrated", "gain_static_minus_calibrated"])
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(G.OUTM / "G" / "sensitivity.csv"))
