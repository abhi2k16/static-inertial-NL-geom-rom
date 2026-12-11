"""EXPLORATORY (development for a revised static rule; R1-R16 are development data now): step 3.

3a  python explore_rule.py metric  -> results/panel/explore/rule/metric.json
    Library-only stopping metric for the strain-ranked mode enrichment. For a start shape u (library: linear static response to a cell
    load; development releases: transverse part of the preload with the in-plane field linearly slaved) and FE mode i (mass-normalized),
    the linear strain signal is sum_i s_i c_i cos(w_i t), s_i = g . phi_i, c_i = phi_i' M u. A basis keeping modes S misses
    e(t) = sum_{i not in S} s_i c_i cos(w_i t). Metrics (modes 1-200; content above mode 200 is not counted):
      rms   = sqrt(sum_missing (s c)^2) / D       (long-window RMS of the missed signal relative to the RMS of the full signal; the 1/2 cancels)
      rel0  = |sum_missing s c| / D_peak          (missed strain at release)
    D = sqrt(sum_all (s c)^2), with the weak rule of the protocol: D := max(D, 0.1 x median_l D) over the library.
    Retained: modes 1-40 always, then modes 41-200 in the library strain-participation order (explore_enrich candidates 'ranked').
"""
import json
import sys

import numpy as np

import check_transient as ct
import panel_cases as pc
import rule_panel as rp
import condensed_rom as cr

ENR = ct.OUT / "explore" / "enrich"
OUT = ct.OUT / "explore" / "rule"
KS = list(range(0, 41, 4)) + [48, 56, 64, 80, 100, 120, 160]


def metric():
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(ENR / "prepare.npz")
    cand = np.load(ENR / "candidates.npz")
    phi, g, U_lib = d["phi"], d["g"], d["U_lib"]
    rank = cand["rank"]
    p = rp.Panel()
    M = p.M
    # development releases: consistent linear start (transverse part of the preload, in-plane linearly slaved), as explore_linear
    comp = p.f % 5
    ia, it = np.where(comp < 2)[0], np.where(comp >= 2)[0]
    from scipy.sparse.linalg import splu
    Kaa = splu(p.K[ia][:, ia].tocsc())
    states, _ = pc.load("fresh")
    U_R = np.column_stack([states[f"R{i}"][p.f] for i in range(1, 17)])
    U_R[ia] = -Kaa.solve(np.asarray(p.K[ia][:, it] @ U_R[it]))
    s = g @ phi                                                     # (200,)

    def contributions(U):
        return s[:, None] * (phi.T @ np.asarray(M @ U))             # (200, n_shapes)

    A_lib, A_R = contributions(U_lib), contributions(U_R)
    D_lib = np.sqrt((A_lib ** 2).sum(axis=0))
    floor = 0.1 * np.median(D_lib)
    rows = []
    for k in KS:
        keep = np.r_[np.arange(40), rank[:k]]
        miss = np.setdiff1d(np.arange(200), keep)

        def m(A, D):
            return (100 * np.sqrt((A[miss] ** 2).sum(axis=0)) / D, 100 * np.abs(A[miss].sum(axis=0)) / D)

        rl, r0l = m(A_lib, np.maximum(D_lib, floor))
        rR, r0R = m(A_R, np.sqrt((A_R ** 2).sum(axis=0)))
        rows.append({"k": k, "size": 40 + k,
                     "lib_rms_max": float(rl.max()), "lib_rms_p95": float(np.percentile(rl, 95)), "lib_rms_median": float(np.median(rl)),
                     "lib_rel0_max": float(r0l.max()), "lib_rel0_p95": float(np.percentile(r0l, 95)),
                     "dev_rms": rR.tolist(), "dev_rms_max": float(rR.max())})
    (OUT / "metric.json").write_text(json.dumps({"exploratory": True, "rows": rows}, indent=1), encoding="utf-8")
    print(f"{'size':>4} | library: rms max  p95  median | rel0 max  p95 | dev releases rms max | R4 R11 R12 R13 R14 (rms)")
    for r in rows:
        dv = r["dev_rms"]
        print(f"{r['size']:4d} | {r['lib_rms_max']:13.2f} {r['lib_rms_p95']:5.2f} {r['lib_rms_median']:6.2f} | {r['lib_rel0_max']:8.2f} "
              f"{r['lib_rel0_p95']:5.2f} | {r['dev_rms_max']:19.2f} | " + " ".join(f"{dv[i]:5.2f}" for i in (3, 10, 11, 12, 13)))


if __name__ == "__main__":
    {"metric": metric}[sys.argv[1]]()
