"""Exploratory, post hoc (16 Dec 2026, after the R33-R48 score): does the candidate pool or the basis size remove the misses R34, R37, R38?

    python explore_fresh3_runs.py build <tag> <R33|R37>      -> results/panel/explore_fresh3/models/<tag>_<foot>_model.npz (+ .json)
    python explore_fresh3_runs.py predict <tag> <case>       -> results/panel/explore_fresh3/pred/pred_<tag>_<case>.npz (+ .json)
    python explore_fresh3_runs.py check                      frozen L model of R33 through this predict code; must equal the sealed prediction
    python explore_fresh3_runs.py score                      -> results/panel/explore_fresh3/runs_score.json

Tags: L<size>_<pool>: modes 1-40 + the (size - 40) modes of 41..pool with the largest |A_i| for the footprint (rule_v3.aware_rank); build,
held-out check and integration are rule_v3's. Planned: L96_400 (both footprints), L96_200 (R33), L64_400 (R37). Not a test of any
rule: the releases have been scored before. Frozen files are only read; the 13/16 result is unaffected.
"""
import json
import sys
import time

import numpy as np
from scipy.linalg import eigh

import condensed_rom as cr
import panel_arms as pa
import panel_cases as pc
import rule_v3 as v
from panel_score import own

OUT = v.ct.OUT / "explore_fresh3"
D = pc.set_dir("fresh3")
PLAN = {"L96_400": ("R33", "R37"), "L96_200": ("R33",), "L64_400": ("R37",)}


def build(tag, foot):
    size, pool = (int(x) for x in tag[1:].split("_"))
    if (OUT / "models" / f"{tag}_{foot}_model.json").exists():
        raise SystemExit("exists")
    c0 = time.process_time()
    p = v.rp.Panel()
    g = v.rv.strain_gradient(p, v.rv.strain_mask(p))
    lam, phi = v.rv.eigsh(p.K, k=pool, M=p.M, sigma=0., which="LM", v0=np.random.default_rng(31).normal(size=len(g)))
    phi = phi[:, np.argsort(lam)]
    boxes = v.footprints()[foot]
    a = v.own_amplitudes(p, dict(g=g, phi=phi), boxes)
    modes = np.r_[np.arange(40), v.aware_rank(a)[:size - 40]]
    v.build_model(p, dict(phi=phi), modes, f"{tag}_{foot}", OUT / "models",
                  {"exploratory": True, "footprint": foot, "pool": pool, "own_metric_pct": v.missed_pct(a, modes)}, c0)


def run(model, case):
    """rule_v3.predict for one saved model and case."""
    p = v.rp.Panel()
    mask = v.rv.strain_mask(p)
    states, _ = pc.load("fresh3")
    d = np.load(model)
    cm = cr.Condensed(p, d["basis"])
    if np.abs(cm.T - d["T"]).max() > 1e-10:
        raise SystemExit("basis reconstruction differs from the saved model")
    M_red = d["M_red"]
    lam_all, V = eigh(d["K_red"], M_red)
    poly, Minv, lam, P10 = v.rv.Poly(d), np.linalg.inv(M_red), lam_all[:v.rp.M_RET], V[:, :v.rp.M_RET].T @ M_red

    def guard10(x, w):
        xi, vi = P10 @ x, P10 @ w
        return 0.5 * (vi @ vi + lam @ xi**2)

    q0 = cm.T.T @ (cm.Mtt @ states[case][p.f][cm.it])
    c = time.process_time()
    res = v.rp.simulate(lambda x, w: -(Minv @ poly(x)), q0, np.zeros_like(q0), lam, 20e-3, guard=guard10)
    arrays = {"status": np.array(res["status"])}
    if res["status"] == "ok":
        eps, center, q6 = pa.outputs(p, np.array([cm.field(e) for e in res["q"]]), mask)
        arrays.update(t=res["t"], strain=eps, center=center, q=q6)
    return arrays, {"model": model.name, "case": case, "status": res["status"], "evaluations": res["evaluations"],
                    "cpu_s": time.process_time() - c}


def predict(tag, case):
    stem = OUT / "pred" / f"pred_{tag}_{case}"
    if stem.with_suffix(".json").exists():
        raise SystemExit("exists")
    arrays, rec = run(OUT / "models" / f"{tag}_{v.foot_of(case)}_model.npz", case)
    np.savez(stem.with_suffix(".npz"), **arrays)
    stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


def check():
    arrays, rec = run(v.MODELS3 / "L_R33_model.npz", "R33")
    s = np.load(D / "pred" / "pred_L_R33.npz")["strain"]
    print(json.dumps({**rec, "max_rel_diff_vs_sealed": float(np.abs(arrays["strain"] - s).max() / np.abs(s).max())}), flush=True)


def score():
    out = {}
    for tag, feet in PLAN.items():
        for foot in feet:
            for case in (foot, f"R{int(foot[1:]) + 1}"):
                d = np.load(OUT / "pred" / f"pred_{tag}_{case}.npz")
                ref = np.load(D / "reference" / f"ref_{case}_k6.npz")["strain"]
                if str(d["status"]) != "ok":
                    out[f"{tag} {case}"] = {"status": str(d["status"])}
                    continue
                e = d["strain"][:, 1] - ref[:, 1]
                peak = np.abs(ref[:, 1]).max()
                win = [(0, 321), (320, 641), (640, 961), (960, 1281)]
                out[f"{tag} {case}"] = {"status": "ok", "e_yy_pct": own(d["strain"][:, 1], ref[:, 1]), "e_xx_pct": own(d["strain"][:, 0], ref[:, 0]),
                                        "g_xy_pct": own(d["strain"][:, 2], ref[:, 2]), "t0_pct": float(100 * e[0] / peak),
                                        "windows_pct": [float(100 * np.sqrt(np.mean(e[a:b] ** 2)) / peak) for a, b in win]}
                print(tag, case, json.dumps(out[f"{tag} {case}"]), flush=True)
    (OUT / "runs_score.json").write_text(json.dumps({"exploratory": True, "reference_k": 6, "rows": out}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "predict": predict, "check": check, "score": score}[sys.argv[1]](*sys.argv[2:])
