"""EXPLORATORY (post-scoring): step 2c, nonlinear confirmation of the enriched condensed bases chosen by the linear screening.

No force fit: the exactly condensed restoring force T' f_t(a*(T eta), T eta) is evaluated directly from the FE model at every right-hand
side call (Arm B's cubic fit reproduces it to 2e-8, so this tests the basis, not the fit). Everything else as the frozen Arm B
predictions: M_red = I + Z' M_aa Z, eta0 = T' M_tt t0, zero velocity, rule_panel.simulate (DOP853, rtol 1e-10, runaway guard on the 10
lowest reduced modes, evaluation cap), strain from the exactly condensed field at every output step. Score: own-peak RMS of the patch
e_yy against the k = 4 reference (as panel_score).

    python explore_nonlinear.py <variant> <case>     variant: M40 | ranked8 | ranked16
      -> results/panel/explore/nonlinear/<variant>_<case>.json (+ .npz)
"""
import json
import sys
import time

import numpy as np
from scipy.linalg import eigh

import check_transient as ct
import condensed_rom as cr
import explore_enrich as ee
import panel_arms as pa
import panel_cases as pc
import rule_panel as rp

OUT = ct.OUT / "explore" / "nonlinear"
EXTRA = {"M40": 0, "ranked8": 8, "ranked16": 16}


def run(variant, case):
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{variant}_{case}"
    C = ee.Cond()
    p = C.p
    cand = np.load(ee.OUT / "candidates.npz")
    T = ee.orthonormal(C, np.hstack([C.T40, cand["ranked"][:, :EXTRA[variant]]]))
    B = np.zeros((len(p.f), T.shape[1])); B[C.cm.it] = T
    cm = cr.Condensed(p, B)
    M_red = np.eye(cm.T.shape[1]) + cm.M_inplane
    Minv = np.linalg.inv(M_red)
    lam_all, V = eigh(cm.K_red, M_red)
    lam, P10 = lam_all[:rp.M_RET], V[:, :rp.M_RET].T @ M_red

    def guard(x, v):
        xi, vi = P10 @ x, P10 @ v
        return 0.5 * (vi @ vi + lam @ xi**2)

    states, _ = pc.load("fresh")
    u0 = states[case]
    q0 = cm.T.T @ (cm.Mtt @ u0[p.f][cm.it])
    mask = np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])
    c = time.process_time()
    res = rp.simulate(lambda x, v: -(Minv @ cm.force(x)), q0, np.zeros_like(q0), lam, 20e-3, guard=guard)
    rec = {"exploratory": True, "variant": variant, "case": case, "size": int(cm.T.shape[1]),
           "max_hz": float(np.sqrt(lam_all.max()) / 2 / np.pi), "status": res["status"], "evaluations": res["evaluations"]}
    if res["status"] == "ok":
        eps, center, q6 = pa.outputs(p, np.array([cm.field(e) for e in res["q"]]), mask)
        ref = np.load(ct.OUT / "fresh" / "reference" / f"ref_{case}_k4.npz")
        e, er = eps[:, 1], ref["strain"][:, 1]
        pk = np.abs(er).max()
        rec.update(error_pct=float(100 * np.sqrt(np.mean((e - er) ** 2)) / pk), release_pct=float(100 * (e[0] - er[0]) / pk))
        np.savez(stem.with_suffix(".npz"), t=res["t"], strain=eps, center=center, q=q6)
    rec["cpu_s"] = time.process_time() - c
    stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
