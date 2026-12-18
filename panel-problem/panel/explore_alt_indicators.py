"""Exploratory (post hoc, linear and static plus saved start states; no nonlinear simulation): four formulations of the indicator for the two
prespecified 64-coordinate bases of Set III. Run from panel/ with one BLAS thread.   python explore_alt_indicators.py
-> results/panel/explore_fresh3/review/alt_indicators.json

For candidate modes 1..N, retained set S, omitted set O (all with the 48 x 48 mesh, the modes and strain gradient of explore_review_static):
  euclid   m = 100 sqrt(sum_O A_i^2 / sum_N A_i^2),  A_i = g'phi_i * phi_i'p / omega_i^2        (the indicator of the paper)
  window   m_T = 100 sqrt(A_O' G A_O / A' G A), G_ij = (sinc((w_i - w_j)T) + sinc((w_i + w_j)T)) / 2, T = 20 ms   (finite-window mean square)
  peak     m_peak = m * RMS(s_lin) / max|s_lin|, s_lin(t) = sum_N A_i cos(w_i t) on the 20 ms output grid            (peak-scaled)
  equil    the same norm with A_i replaced by g'phi_i * phi_i'M d0, d0 the stored nonlinear start state of each direction (directional)
Checks: window against the sampled mean square on the output grid; Spearman of each indicator against the larger error of the pair over the
eight regions (equil: larger indicator of the pair); region-level false and missed warnings at 1%; CPU time of each formulation.
"""
import json
import time

import numpy as np
from scipy.stats import spearmanr

import explore_review_static as es
import explore_strip_mesh as m
from panel3_set import PAIRS48

OUT = es.OUT
T = 0.02


def main():
    s, asm, lam, phi, G = es.modes(400)
    f, w = asm.free, np.sqrt(lam)
    v, _ = es.bases()
    sc = es.J("fresh3/score.json")["rows"]
    starts = np.load(es.ROOT / "fresh3" / "startstates.npz")
    t = m.t
    C = np.cos(np.outer(t, w))
    wi, wj = w[:, None], w[None, :]
    Gm = 0.5 * (np.sinc((wi - wj) * T / np.pi) + np.sinc((wi + wj) * T / np.pi))
    out = {"T_s": T, "regions": {}, "cpu_s": {k: 0.0 for k in ("euclid", "window", "peak", "equil")}}
    for first, bx, _, group in PAIRS48:
        r = f"R{first}"
        p = m.load_of(s, [tuple(x / 48 for x in b) for b in bx])[f]
        A = G * (phi.T @ p) / lam
        L = np.array(es.J(f"models3/L_{r}_model.json")["modes_used"]) - 1
        rec = {"group": group, "err": {a: max(sc[a][r]["error_pct"], sc[a][f"R{first + 1}"]["error_pct"]) for a in ("V", "L")}}
        for arm, keep in (("V", v), ("L", L)):
            k = np.zeros(400, bool); k[keep] = True; AO = np.where(k, 0.0, A)
            e = {}
            for N in (200, 400):
                c = time.perf_counter(); e[f"euclid{N}"] = float(100 * np.sqrt((AO[:N]**2).sum() / (A[:N]**2).sum())); out["cpu_s"]["euclid"] += time.perf_counter() - c
                c = time.perf_counter()
                a, ao, g = A[:N], AO[:N], Gm[:N, :N]
                e[f"window{N}"] = float(100 * np.sqrt(max(ao @ g @ ao, 0) / (a @ g @ a))); out["cpu_s"]["window"] += time.perf_counter() - c
                c = time.perf_counter()
                full, om = C[:, :N] @ a, C[:, :N] @ ao
                e[f"peak{N}"] = e[f"euclid{N}"] * float(np.sqrt(np.mean(full**2)) / np.abs(full).max()); out["cpu_s"]["peak"] += time.perf_counter() - c
                e[f"window_check{N}"] = float(100 * np.sqrt(np.mean(om**2) / np.mean(full**2)))
                e[f"mean_square_analytic{N}"] = float(a @ g @ a); e[f"mean_square_sampled{N}"] = float(np.mean(full**2))
            rec[arm] = e
        d = {}
        for arm, keep in (("V", v), ("L", L)):
            k = np.zeros(400, bool); k[keep] = True
            for N in (200, 400):
                vals = []
                for name in (r, f"R{first + 1}"):
                    c = time.perf_counter()
                    At = G * (phi.T @ asm.M @ np.asarray(starts[name])[f])
                    vals.append(float(100 * np.sqrt((At[:N][~k[:N]]**2).sum() / (At[:N]**2).sum()))); out["cpu_s"]["equil"] += time.perf_counter() - c
                d[f"{arm}{N}"] = vals
        rec["equil"] = d
        out["regions"][r] = rec
        print(r, {a: round(rec[a]["euclid400"], 3) for a in "VL"}, {a: round(rec[a]["window400"], 3) for a in "VL"}, {a: round(rec[a]["peak400"], 3) for a in "VL"}, {a: [round(x, 2) for x in d[a + "400"]] for a in "VL"}, flush=True)
    res = {}
    names = list(out["regions"])
    for arm in ("V", "L"):
        err = [out["regions"][r]["err"][arm] for r in names]
        for N in (200, 400):
            for kind in ("euclid", "window", "peak"):
                x = [out["regions"][r][arm][f"{kind}{N}"] for r in names]
                res[f"{kind} {arm} N{N}"] = {"spearman": float(spearmanr(x, err)[0]), "false_missed": [int(sum(xi > 1 and ei < 1 for xi, ei in zip(x, err))), int(sum(xi <= 1 and ei >= 1 for xi, ei in zip(x, err)))]}
            x = [max(out["regions"][r]["equil"][f"{arm}{N}"]) for r in names]
            res[f"equil {arm} N{N}"] = {"spearman": float(spearmanr(x, err)[0]), "false_missed": [int(sum(xi > 1 and ei < 1 for xi, ei in zip(x, err))), int(sum(xi <= 1 and ei >= 1 for xi, ei in zip(x, err)))]}
    out["summary"] = res
    out["window_vs_sampled_max_rel_diff"] = max(abs(rg[a][f"mean_square_analytic{N}"] / rg[a][f"mean_square_sampled{N}"] - 1) for rg in out["regions"].values() for a in "VL" for N in (200, 400))
    out["window_vs_sampled_rms_share_max_diff_pct_points"] = max(abs(rg[a][f"window{N}"] - rg[a][f"window_check{N}"]) for rg in out["regions"].values() for a in "VL" for N in (200, 400))
    (OUT / "alt_indicators.json").write_text(json.dumps(out, indent=1))
    for k, x in res.items():
        print(k, round(x["spearman"], 4), x["false_missed"])
    print("cpu_s", {k: round(v, 3) for k, v in out["cpu_s"].items()}, "window vs sampled", out["window_vs_sampled_max_rel_diff"], out["window_vs_sampled_rms_share_max_diff_pct_points"])


if __name__ == "__main__":
    main()
