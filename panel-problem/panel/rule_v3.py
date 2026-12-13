"""Arms of the third panel protocol (protocol_panel3_draft.md Sections 2-3): load-aware rule L, universal comparator V96, frozen V;
own-load metrics and the routes of strategy C. Static and linear FE operations only; never reads a transient reference.

    python rule_v3.py smoke                  pre-freeze: L on the R19 footprint (fresh2) -> results/panel/models3_smoke/L_R19_model.*;
                                             must reproduce the D3 model explore_edge/d3/models/aware_R19 (same modes, coefficients <= 1e-6)
    python rule_v3.py build L <R33|R35|...>  -> results/panel/models3/L_<foot>_model.npz (+ .json)
    python rule_v3.py build V96              -> results/panel/models3/V96_model.npz (+ .json)
    python rule_v3.py metrics                -> results/panel/models3/metrics.json (V and L own-load metrics, C routes, screening CPU)
    python rule_v3.py predict <L|V|V96> <case> [<case> ...]   -> results/panel/fresh3/pred/pred_<tag>_<case>.npz (+ .json)

L: rule v2 steps 1-2 (rule_v2.select, unchanged), then u = K^-1 p for the unit-resultant footprint load, A_i = (g . phi_i)(phi_i' M u),
modes 41-200 ranked by |A_i| (stable, descending), modes 1-40 + first 24 ranked; rule v2 steps 6-8 (condensed basis, exact cubic, held-out
check <= 1e-9, prediction). V96: rule v2 ranking, modes 1-40 + first 56 ranked (first 24 must equal V's). V: models2/v2B_model (hash
verified against fresh2/manifest.json). Metric m = 100 sqrt(sum_{i not in S} A_i^2 / sum_{i<=200} A_i^2). C route: L if m_V > 1.0, else V.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

import check_transient as ct
import condensed_rom as cr
import panel_arms as pa
import panel_cases as pc
import rule_panel as rp
import rule_v2 as rv
from panel_fast import factor
from panel3_score import route_of, THRESHOLD_PCT
from startstate_check import load_of

SIZE_L, SIZE_V96 = 64, 96
MODELS3 = ct.OUT / "models3"
SMOKE = ct.OUT / "models3_smoke"
V_MODEL = ct.OUT / "models2" / "v2B_model"
SET = "fresh3"


def require():
    import freeze_panel3
    freeze_panel3.require()


def foot_of(case):
    n = int(case[1:])
    return case if n % 2 else f"R{n - 1}"


def footprints(which=SET):
    cases = json.loads((ct.OUT / which / "startstates.json").read_text())["cases"]
    return {c: [tuple(b) for b in v["boxes"]] for c, v in cases.items() if c == foot_of(c)}


def own_amplitudes(p, sel, boxes):
    u = factor(p.K).solve(load_of(p.s, boxes)[p.f])
    return (sel["g"] @ sel["phi"]) * (sel["phi"].T @ np.asarray(p.M @ u))


def aware_rank(a):
    return rv.N_BASE + np.argsort(-np.abs(a[rv.N_BASE:]), kind="stable")


def missed_pct(a, keep0):
    keep = np.zeros(len(a), bool)
    keep[np.asarray(keep0)] = True
    den = float((a ** 2).sum())
    if not np.isfinite(den) or den <= 0:
        raise SystemExit("own-load metric: vanishing or nonfinite denominator")
    m = float(100 * np.sqrt((a[~keep] ** 2).sum() / den))
    if not np.isfinite(m):
        raise SystemExit("own-load metric: nonfinite")
    return m


def build_model(p, sel, modes_used, tag, out_dir, extra, c0):
    """Rule v2 steps 6-7 for a given mode set; writes <tag>_model.npz/.json; a dropped vector or failed check -> no model (status)."""
    rec = {"model": tag, "size": int(len(modes_used)), "modes_used": (np.asarray(modes_used) + 1).tolist(), **extra,
           "cpu_s": {"selection_and_ranking": time.process_time() - c0}}
    c = time.process_time()
    cm = cr.Condensed(p, sel["phi"][:, modes_used])
    n = cm.T.shape[1]
    rec["cpu_s"]["basis"] = time.process_time() - c
    if n != len(modes_used):
        rec["status"] = f"no model: {len(modes_used) - n} basis vectors dropped"
    else:
        c = time.process_time()
        coef = rv.cubic(cm, n)
        rec["cpu_s"]["cubic"] = time.process_time() - c
        c = time.process_time()
        err = rv.heldout(cm, rv.Poly(coef), n)
        rec["cpu_s"]["validation"] = time.process_time() - c
        rec["heldout_rel_max"] = err
        if err > rv.HELDOUT_TOL:
            rec["status"] = f"no model: held-out error {err:.2e}"
        else:
            rec["status"] = "ok"
            rec["terms"] = int(coef["B"].shape[1] + coef["C"].shape[1])
            M_red = np.eye(n) + cm.M_inplane
            rec["max_reduced_hz"] = float(np.sqrt(eigh(cm.K_red, M_red, eigvals_only=True).max()) / 2 / np.pi)
            np.savez(out_dir / f"{tag}_model.npz", basis=sel["phi"][:, modes_used], T=cm.T, M_red=M_red, K_red=cm.K_red, **coef)
    rec["cpu_s"]["offline_total"] = time.process_time() - c0
    (out_dir / f"{tag}_model.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "modes_used"}), flush=True)
    return rec


def build_L(foot, which=SET, out_dir=MODELS3):
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"L_{foot}"
    if (out_dir / f"{tag}_model.json").exists():
        raise SystemExit(f"{tag} exists")
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    boxes = footprints(which)[foot]
    a = own_amplitudes(p, sel, boxes)
    modes_used = np.r_[np.arange(rv.N_BASE), aware_rank(a)[:SIZE_L - rv.N_BASE]]
    return build_model(p, sel, modes_used, tag, out_dir, {"footprint": foot, "set": which, "boxes": boxes,
                       "own_metric_pct": missed_pct(a, modes_used)}, c0)


def v_modes_used():
    return np.array(json.loads(V_MODEL.with_suffix(".json").read_text())["modes_used"]) - 1


def build_V96():
    require()
    MODELS3.mkdir(parents=True, exist_ok=True)
    if (MODELS3 / "V96_model.json").exists():
        raise SystemExit("V96 exists")
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    rank = sel["rank"]
    v = v_modes_used()
    if not np.array_equal(np.r_[np.arange(rv.N_BASE), rank[:SIZE_L - rv.N_BASE]], v):
        raise SystemExit("V96: first 40 + 24 ranked modes differ from V")
    modes_used = np.r_[np.arange(rv.N_BASE), rank[:SIZE_V96 - rv.N_BASE]]
    build_model(p, sel, modes_used, "V96", MODELS3, {"first_64_match_V": True}, c0)


def smoke():
    SMOKE.mkdir(parents=True, exist_ok=True)
    rec = build_L("R19", which="fresh2", out_dir=SMOKE)
    d3 = ct.OUT / "explore_edge" / "d3" / "models"
    ref_json = json.loads((d3 / "aware_R19.json").read_text())
    same_modes = ref_json["modes_used"] == rec["modes_used"]
    a, b = np.load(SMOKE / "L_R19_model.npz"), np.load(d3 / "aware_R19.npz")
    rel = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))
    chk = {"same_modes": same_modes, **{k: rel(a[k], b[k]) for k in ("T", "M_red", "K_red", "A", "B", "C")}}
    chk["pass"] = bool(same_modes and rec["status"] == "ok" and all(chk[k] <= 1e-6 for k in ("T", "M_red", "K_red", "A", "B", "C")))
    (SMOKE / "smoke_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print("smoke check", json.dumps(chk), flush=True)
    if not chk["pass"]:
        raise SystemExit("smoke check failed")


def metrics():
    """Own-load metrics at 64 under V's and L's sets for every footprint; C routes (written before predictions). Screening CPU is
    timed separately: setup needed to screen with the saved V model (panel, modes, gradient) and per-footprint solves."""
    require()
    target = MODELS3 / "metrics.json"
    if target.exists():
        raise SystemExit("metrics exist")
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    setup_cpu = time.process_time() - c0
    v = v_modes_used()
    if not np.array_equal(np.r_[np.arange(rv.N_BASE), sel["rank"][:SIZE_L - rv.N_BASE]], v):
        raise SystemExit("rule_v2.select does not reproduce V's modes")
    out = {"threshold_pct": THRESHOLD_PCT, "screening_cpu_s": {"setup": setup_cpu, "per_footprint": {}}, "footprints": {}}
    for foot, boxes in footprints().items():
        c = time.process_time()
        a = own_amplitudes(p, sel, boxes)
        m_v = missed_pct(a, v)
        out["screening_cpu_s"]["per_footprint"][foot] = time.process_time() - c
        lm = MODELS3 / f"L_{foot}_model.json"
        m_l = json.loads(lm.read_text())["own_metric_pct"] if lm.exists() else missed_pct(a, np.r_[np.arange(rv.N_BASE), aware_rank(a)[:SIZE_L - rv.N_BASE]])
        out["footprints"][foot] = {"m_V_pct": m_v, "m_L_pct": m_l, "route": route_of(m_v)}
        print(foot, json.dumps(out["footprints"][foot]), flush=True)
    out["screening_cpu_s"]["total"] = setup_cpu + sum(out["screening_cpu_s"]["per_footprint"].values())
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")


def verify_v():
    man = json.loads((ct.OUT / "fresh2" / "manifest.json").read_text())["files"]
    for ext in ("npz", "json"):
        f = V_MODEL.with_suffix(f".{ext}")
        rec = [h for k, h in man.items() if Path(k).name == f.name and Path(k).parent.name == "models2"]
        if len(rec) != 1 or hashlib.sha256(f.read_bytes()).hexdigest() != rec[0]:
            raise SystemExit(f"V model {f.name} does not match fresh2/manifest.json")


def predict(tag, cases):
    require()
    p = rp.Panel()
    mask = rv.strain_mask(p)
    states, meta = pc.load(SET)
    out = pc.set_dir(SET) / "pred"
    out.mkdir(parents=True, exist_ok=True)
    if tag == "V":
        verify_v()
    loaded = {}
    for case in cases:
        if case not in meta["cases"]:
            raise SystemExit(f"{case} not in the fresh3 start states")
        stem = out / f"pred_{tag}_{case}"
        if stem.with_suffix(".json").exists():
            raise SystemExit(f"{stem}.json exists")
        path = {"V": V_MODEL, "V96": MODELS3 / "V96_model", "L": MODELS3 / f"L_{foot_of(case)}_model"}[tag]
        rec = {"model": path.name, "case": case}
        if not path.with_suffix(".npz").exists():
            rec.update(status="no model", cpu_s=0.0)
            np.savez(stem.with_suffix(".npz"), status=np.array("no model"))
            stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
            print(json.dumps(rec), flush=True)
            continue
        if path not in loaded:
            d = np.load(path.with_suffix(".npz"))
            cm = cr.Condensed(p, d["basis"])
            if np.abs(cm.T - d["T"]).max() > 1e-10:
                raise SystemExit(f"{path.name}: basis reconstruction differs from the saved model")
            M_red = d["M_red"]
            lam_all, V = eigh(d["K_red"], M_red)
            loaded[path] = (cm, rv.Poly(d), np.linalg.inv(M_red), lam_all[:rp.M_RET], V[:, :rp.M_RET].T @ M_red)
        cm, poly, Minv, lam, P10 = loaded[path]

        def guard10(x, v):
            xi, vi = P10 @ x, P10 @ v
            return 0.5 * (vi @ vi + lam @ xi**2)

        q0 = cm.T.T @ (cm.Mtt @ states[case][p.f][cm.it])
        c = time.process_time()
        res = rp.simulate(lambda x, v: -(Minv @ poly(x)), q0, np.zeros_like(q0), lam, 20e-3, guard=guard10)
        rec.update(status=res["status"], evaluations=res["evaluations"])
        arrays = {"status": np.array(res["status"])}
        if res["status"] == "ok":
            eps, center, q6 = pa.outputs(p, np.array([cm.field(e) for e in res["q"]]), mask)
            arrays.update(t=res["t"], strain=eps, center=center, q=q6)
        rec["cpu_s"] = time.process_time() - c
        np.savez(stem.with_suffix(".npz"), **arrays)
        stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "smoke":
        smoke()
    elif cmd == "build" and sys.argv[2] == "L":
        require()
        build_L(sys.argv[3])
    elif cmd == "build" and sys.argv[2] == "V96":
        build_V96()
    elif cmd == "metrics":
        metrics()
    elif cmd == "predict":
        predict(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(__doc__)
