"""Exploratory ablation (not part of the frozen matched study): calibrated model with theta_5 set to zero, and with only theta_5 kept.

    python ablation_theta5.py run [workers<=5]     predictions on G03, G09-G12, seeds 1-5, three variants, no refitting
    python ablation_theta5.py score                scores against the stored k=4 and k=3 references; writes results/matched7/ablation_theta5/score.json

Variants: full (theta as fitted, reproduces the scored C7), no5 (theta_5 = 0, theta_1 and theta_3 as fitted), only5 (theta_1 = theta_3 = 0).
Nothing is refitted. Uses the stored A7 models, theta from m2_record.json and the stored G references; changes no frozen file.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F
import check_matched7_cases as CC
import matched7_g as G
import matched7_model as X
import stage3_m2 as M

OUT = X.OUT / "ablation_theta5"
RELEASES = ("G03", "G09", "G10", "G11", "G12")
VARIANTS = {"full": (1, 1, 1), "no5": (1, 1, 0), "only5": (0, 0, 1)}


def task(seed):
    beam = F.FlatBeam()
    op = M.Operators(beam)
    a7 = X.load_a7(seed, op)
    theta0 = np.array(json.loads((X.OUT / "m2_record.json").read_text())["seeds"][str(seed)]["theta"])
    K = G.Kind("G")
    OUT.mkdir(parents=True, exist_ok=True)
    for var, mask in VARIANTS.items():
        model = X.make_c7(a7, theta0 * np.array(mask), beam.lam, op)
        for n in RELEASES:
            path = OUT / f"{var}_s{seed}_{n}.npz"
            if path.exists():
                continue
            out = X.run(model, beam, CC.case(K.cases[n]), F.WINDOW)
            if out["status"] == "ok":
                np.savez(path, q=out["q"], status=out["status"], cpu_s=out["cpu_s"])
            else:
                np.savez(path, status=out["status"], cpu_s=out["cpu_s"])
            print(path.name, out["status"], flush=True)


def score():
    beam = F.FlatBeam()
    K = G.Kind("G")
    lam = beam.lam
    ref = {k: {n: np.load(K.ref / f"{n}_k{k}.npz")["q"][:, G.COLS] for n in RELEASES} for k in (4, 3)}
    lev = {n: G.level(K.cases[n]) for n in RELEASES}
    rec = {}
    for k in (4, 3):
        rec[str(k)] = {}
        for var in VARIANTS:
            rec[str(k)][var] = {}
            for n in RELEASES:
                S, m5 = [], []
                for s in G.SEEDS:
                    d = np.load(OUT / f"{var}_s{s}_{n}.npz")
                    if "q" not in d.files:
                        S.append(float("inf")); m5.append(float("inf")); continue
                    r = G.metrics(d["q"][:, :3], ref[k][n], lam, lev[n])
                    S.append(r["S"]); m5.append(r["own_peak_pct"][2])
                rec[str(k)][var][n] = {"S_by_seed": S, "mode5_own_peak_pct_by_seed": m5}
    A7 = {}
    sc = json.loads((X.OUT / "G" / "score.json").read_text())
    for n in RELEASES:
        A7[n] = sc["per_start"][n]["scores"]["4"]["A7"]["S"]
    rec["static_seed1_S_k4"] = A7
    with (OUT / "score.json").open("w") as f:
        json.dump(rec, f, indent=1)
    print("k=4, seed-1 / median-over-seeds S")
    for n in RELEASES:
        print(n, f"static {A7[n]:.3f}", *[f"{v} {rec['4'][v][n]['S_by_seed'][0]:.3f}/{np.median(rec['4'][v][n]['S_by_seed']):.3f}" for v in VARIANTS])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        with Pool(min(5, int(sys.argv[2]) if len(sys.argv) > 2 else 5)) as p:
            p.map(task, G.SEEDS)
    else:
        score()
