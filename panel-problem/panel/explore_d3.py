"""EXPLORATORY step D3 of the third panel study (study3_draft.md; 13 Dec 2026; R17-R32 are development data). Nonlinear test of
H-lib (clamped-edge strip library), H-aware (load-aware ranking) and H-warn (own-load metric as a per-release predictor), all at 64
coordinates, against the existing k = 5 references of the second protocol.

    python explore_d3.py build frozen          pipeline check: frozen rule v2 ranking; coefficients must match models2/v2B
    python explore_d3.py build strips          ranking from the library plus 64 clamped-edge strips (explore_edge.strip_boxes)
    python explore_d3.py build aware R19       ranking from the footprint of R19 (= R20) alone; footprints R17 R19 ... R31
    python explore_d3.py predict <name> <case> [<case> ...]
    python explore_d3.py score

Construction identical to rule_v2.build except the mode ranking: modes 1-40, then the first 24 of the ranking; condensed basis, exact cubic by
enforced displacements, held-out check <= 1e-9; prediction as rule_v2.predict (same start-state projection, integrator, guard, outputs).
Outputs in results/panel/explore_edge/d3/ (models/, pred/, score.json). Reads the frozen code and files only; writes nothing else.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

import check_transient as ct
import condensed_rom as cr
import explore_edge as ee
import panel_arms as pa
import panel_cases as pc
import rule_panel as rp
import rule_v2 as rv
from panel_fast import factor
from startstate_check import load_of

SIZE = 64
D3 = ct.OUT / "explore_edge" / "d3"
FOOT = ["R17", "R19", "R21", "R23", "R25", "R27", "R29", "R31"]          # R(n+1) shares the footprint of R(n)


def ranking_for(name, foot, p, sel):
    if name == "frozen":
        return sel["rank"]
    if name == "strips":
        return ee.ranking(p, sel["phi"], sel["g"], rv.library_boxes() + ee.strip_boxes())
    boxes = ee.footprints()[foot]
    u = factor(p.K).solve(load_of(p.s, boxes)[p.f])
    a = (sel["g"] @ sel["phi"]) * (sel["phi"].T @ np.asarray(p.M @ u))
    return rv.N_BASE + np.argsort(-np.abs(a[rv.N_BASE:]), kind="stable")


def build(name, foot=None):
    tag = name if foot is None else f"{name}_{foot}"
    out = D3 / "models"
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{tag}.npz").exists():
        raise SystemExit(f"{tag} exists")
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    rank = ranking_for(name, foot, p, sel)
    modes_used = np.r_[np.arange(rv.N_BASE), rank[:SIZE - rv.N_BASE]]
    cm = cr.Condensed(p, sel["phi"][:, modes_used])
    n = cm.T.shape[1]
    if n != SIZE:
        raise SystemExit(f"{tag}: {SIZE - n} basis vectors dropped")
    c1 = time.process_time()
    coef = rv.cubic(cm, n)
    cubic_s = time.process_time() - c1
    err = rv.heldout(cm, rv.Poly(coef), n)
    if err > rv.HELDOUT_TOL:
        raise SystemExit(f"{tag}: held-out error {err:.2e}")
    rec = {"exploratory": True, "model": tag, "size": SIZE, "modes_used": (modes_used + 1).tolist(), "heldout_rel_max": err,
           "cpu_s": {"cubic": cubic_s, "total": time.process_time() - c0}}
    if name == "frozen":
        ref = np.load(ct.OUT / "models2" / "v2B_model.npz")
        same_modes = json.loads((ct.OUT / "models2" / "v2B_model.json").read_text())["modes_used"] == rec["modes_used"]
        rel = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))
        rec["check_vs_models2_v2B"] = {"same_modes": same_modes, "T": rel(cm.T, ref["T"]), "B": rel(coef["B"], ref["B"]), "C": rel(coef["C"], ref["C"])}
    np.savez(out / f"{tag}.npz", basis=sel["phi"][:, modes_used], T=cm.T, M_red=np.eye(n) + cm.M_inplane, K_red=cm.K_red, **coef)
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "modes_used"}), flush=True)


def predict(tag, cases):
    out = D3 / "pred"
    out.mkdir(parents=True, exist_ok=True)
    p = rp.Panel()
    mask = rv.strain_mask(p)
    states, meta = pc.load("fresh2")
    d = np.load(D3 / "models" / f"{tag}.npz")
    cm = cr.Condensed(p, d["basis"])
    if np.abs(cm.T - d["T"]).max() > 1e-10:
        raise SystemExit(f"{tag}: basis reconstruction differs from the saved model")
    poly, M_red = rv.Poly(d), d["M_red"]
    Minv = np.linalg.inv(M_red)
    lam_all, V = eigh(d["K_red"], M_red)
    lam, P10 = lam_all[:rp.M_RET], V[:, :rp.M_RET].T @ M_red

    def guard10(x, v):
        xi, vi = P10 @ x, P10 @ v
        return 0.5 * (vi @ vi + lam @ xi**2)

    for case in cases:
        stem = out / f"{tag}_{case}"
        if stem.with_suffix(".npz").exists():
            raise SystemExit(f"{stem}.npz exists")
        q0 = cm.T.T @ (cm.Mtt @ states[case][p.f][cm.it])
        c = time.process_time()
        res = rp.simulate(lambda x, v: -(Minv @ poly(x)), q0, np.zeros_like(q0), lam, 20e-3, guard=guard10)
        rec = {"model": tag, "case": case, "status": res["status"], "evaluations": res["evaluations"]}
        arrays = {"status": np.array(res["status"])}
        if res["status"] == "ok":
            eps, center, q6 = pa.outputs(p, np.array([cm.field(e) for e in res["q"]]), mask)
            arrays.update(t=res["t"], strain=eps, center=center, q=q6)
        rec["cpu_s"] = time.process_time() - c
        np.savez(stem.with_suffix(".npz"), **arrays)
        stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps(rec), flush=True)


def score():
    own = lambda x, r: float(100 * np.sqrt(np.mean((x - r) ** 2)) / np.abs(r).max())
    names = [f"R{i}" for i in range(17, 33)]
    foot_of = {c: FOOT[(int(c[1:]) - 17) // 2] for c in names}
    refs = {c: np.load(ct.OUT / "fresh2" / "reference" / f"ref_{c}_k5.npz") for c in names}
    files = {"frozen": lambda c: ct.OUT / "fresh2" / "pred" / f"pred_v2B_{c}.npz",
             "strips": lambda c: D3 / "pred" / f"strips_{c}.npz",
             "aware": lambda c: D3 / "pred" / f"aware_{foot_of[c]}_{c}.npz"}
    m_frozen = json.loads((ct.OUT / "explore_edge" / "metric_own.json").read_text())["own_metric_pct"]["64"]
    m_strips = json.loads((ct.OUT / "explore_edge" / "library_strips.json").read_text())["own_metric_pct"]["with_strips"]["64"]
    m_aware = {c: v["m_at_64"] for c, v in json.loads((ct.OUT / "explore_edge" / "variants.json").read_text())["load_aware"].items()}
    metric = {"frozen": m_frozen, "strips": m_strips, "aware": m_aware}
    strip_cases = ["R19", "R20", "R27", "R28"]
    out = {"exploratory": True, "reference_k": 5, "strip_cases": strip_cases, "variants": {}}
    from scipy.stats import spearmanr
    for v, f in files.items():
        err = {}
        for c in names:
            z = np.load(f(c))
            err[c] = own(z["strain"][:, 1], refs[c]["strain"][:, 1]) if str(z["status"]) == "ok" else None
        ok = [c for c in names if err[c] is not None]
        out["variants"][v] = {"error_pct": err, "own_metric_pct": {c: metric[v][c] for c in names},
                              "k_below_1pct": sum(err[c] is not None and err[c] < 1 for c in names),
                              "strip_cases_below_1pct": sum(err[c] is not None and err[c] < 1 for c in strip_cases),
                              "worst": max(err[c] for c in ok) if ok else None, "median": float(np.median([err[c] for c in ok])),
                              "spearman_metric_vs_error": float(spearmanr([metric[v][c] for c in ok], [err[c] for c in ok]).statistic)}
    (D3 / "score.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("release   " + "   ".join(f"{v:>15s}" for v in files) + "    (error %, own metric % at 64)")
    for c in names:
        print(f"{c:5s}" + "".join(f"   {out['variants'][v]['error_pct'][c]:7.3f} ({metric[v][c]:4.2f})" for v in files))
    for v in files:
        r = out["variants"][v]
        print(f"{v:7s}: {r['k_below_1pct']}/16 below 1% | strip cases {r['strip_cases_below_1pct']}/4 | worst {r['worst']:.3f} | median "
              f"{r['median']:.3f} | Spearman(metric, error) {r['spearman_metric_vs_error']:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == "predict":
        predict(sys.argv[2], sys.argv[3:])
    else:
        score()
