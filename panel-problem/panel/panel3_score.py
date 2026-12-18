"""Manifest and scoring for the third panel protocol (protocol_panel3.md Sections 5, 7 and 7.1). L decides; V, C, V96 are reported.

    python panel3_score.py manifest   SHA-256 of every prediction and its record, all models, metrics/routes and the start states
                                      -> results/panel/fresh3/manifest.json (written once, before any reference segment exists)
    python panel3_score.py score      verifies the manifest BEFORE opening any reference -> results/panel/fresh3/score.json
    python panel3_score.py selftest   synthetic cases (no FE data)

Error = own-peak RMS of the top-surface patch e_yy over 0-20 ms (panel_score.own); weak release (reference peak < 0.1 x median peak of the
n scored releases) normalized by the median peak; meets tolerance below 1%; status not "ok" (or missing) is a miss. Threshold ceil(0.875 n).
C: per footprint, route L if the V own-load metric m_V > 1.0% (strictly), else V; both directions follow the route; C copies the routed
arm's prediction, status and diagnostics.
"""
import hashlib
import json
import math
import sys
import time

import numpy as np

THRESHOLD_PCT = 1.0
ARMS = ("L", "V", "V96")
GROUPS = {"edge strip": [f"R{i}" for i in range(33, 41)], "narrow near patch": [f"R{i}" for i in range(41, 45)],
          "control": [f"R{i}" for i in range(45, 49)]}


def route_of(m_v):
    return "L" if m_v > THRESHOLD_PCT else "V"


def decide(g56, g67):
    """Time-step qualification on the gate release (protocol Section 6). g56, g67: gate records (dict with "pass") or None.
    Returns the phase that drives the reference scheduler and the qualified reference level (None until qualified)."""
    if g56 is None:
        return {"phase": "k5 with gate", "score_k": None}
    if g56["pass"]:
        return {"phase": "k5", "score_k": 5}
    if g67 is None:
        return {"phase": "k6 fallback with gate", "score_k": None}
    if g67["pass"]:
        return {"phase": "k6", "score_k": 6}
    return {"phase": "stop", "score_k": None}


def chains(decision, G, cases):
    """Reference chains (case, k) to run in this phase, in priority order."""
    ph = decision["phase"]
    if ph == "k5 with gate":
        return [(G, 6), (G, 5)] + [(c, 5) for c in cases if c != G]
    if ph == "k5":
        return [(G, 5)] + [(c, 5) for c in cases if c != G]
    if ph == "k6 fallback with gate":
        return [(G, 7)] + [(c, 6) for c in cases if c != G]
    if ph == "k6":
        return [(G, 6)] + [(c, 6) for c in cases if c != G]
    return []


def foot_of(case):
    n = int(case[1:])
    return case if n % 2 else f"R{n - 1}"


def own(x, ref, scale=None):
    return float(100 * np.sqrt(np.mean((x - ref) ** 2)) / (scale if scale is not None else np.abs(ref).max()))


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def paths():
    import check_transient as ct
    d = ct.OUT / "fresh3"
    return ct.OUT, d


def manifest_files():
    out, d = paths()
    files = sorted((d / "pred").glob("pred_*")) + [d / "startstates.npz", d / "startstates.json"]
    files += sorted((out / "models3").glob("*")) + [out / "models2" / "v2B_model.npz", out / "models2" / "v2B_model.json"]
    return files


def make_manifest():
    import freeze_panel3
    freeze_panel3.require()
    out, d = paths()
    target = d / "manifest.json"
    if target.exists():
        raise SystemExit("manifest exists; it is written once")
    if (d / "reference" / "seg").exists() and any((d / "reference" / "seg").iterdir()):
        raise SystemExit("reference segments exist; the manifest must precede every reference")
    meta = json.loads((d / "startstates.json").read_text())
    need = [d / "pred" / f"pred_{a}_{c}.{x}" for a in ARMS for c in meta["cases"] for x in ("npz", "json")] + [out / "models3" / "metrics.json"]
    missing = [str(f) for f in need if not f.exists()]
    if missing:
        raise SystemExit(f"missing before sealing: {missing[:5]}")
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {str(f): sha256(f) for f in manifest_files()}}
    target.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"manifest: {len(rec['files'])} files, {rec['created']}")


def verify_manifest():
    out, d = paths()
    rec = json.loads((d / "manifest.json").read_text())
    if {str(f): sha256(f) for f in manifest_files()} != rec["files"]:
        raise SystemExit("prediction manifest does not match")
    return rec


def score_rows(preds, refs):
    """preds[arm][case] = dict(status, t, strain, ...) or {"status": ...}; refs[case]. Returns rows per arm and scoring constants."""
    names = list(refs)
    peaks = {c: float(np.abs(refs[c]["strain"][:, 1]).max()) for c in names}
    median = float(np.median(list(peaks.values())))
    weak = {c: peaks[c] < 0.1 * median for c in names}
    rows = {}
    for arm, pa in preds.items():
        rows[arm] = {}
        for c in names:
            p, r = pa.get(c, {"status": "missing"}), refs[c]
            row = {"status": str(p["status"])}
            if row["status"] != "ok":
                row.update(meets=False, error_pct=None)
            else:
                if p["t"].shape != r["t"].shape or np.abs(p["t"] - r["t"]).max() > 1e-12:
                    raise SystemExit(f"output grid differs for {arm} {c}")
                e, er = p["strain"][:, 1], r["strain"][:, 1]
                err = own(e, er, median if weak[c] else None)
                row.update(error_pct=err, own_peak_pct=own(e, er), weak_output=weak[c], meets=bool(err < 1.0),
                           e_xx_pct=own(p["strain"][:, 0], r["strain"][:, 0]), g_xy_pct=own(p["strain"][:, 2], r["strain"][:, 2]),
                           center_pct=own(p["center"], r["center"]), modal_pct=[own(p["q"][:, i], r["q"][:, i]) for i in range(r["q"].shape[1])])
            rows[arm][c] = row
    return rows, {"median_peak_e_yy": median, "weak_releases": [c for c in names if weak[c]]}


def c_rows(rows, routes):
    return {c: {**rows[routes[foot_of(c)]][c], "routed_to": routes[foot_of(c)]} for c in rows["L"]}


def summary(r, names):
    errs = [r[c]["error_pct"] if r[c]["error_pct"] is not None else np.inf for c in names]
    ok = [e for e in errs if np.isfinite(e)]
    return {"k": sum(r[c]["meets"] for c in names), "misses": [c for c in names if not r[c]["meets"]],
            "worst_error_pct": float(max(errs)) if errs else None, "median_error_pct": float(np.median(ok)) if ok else None,
            "groups": {g: {"meets": sum(r[c]["meets"] for c in cs if c in names), "of": sum(c in names for c in cs)} for g, cs in GROUPS.items()}}


def changes(a, b, names):
    return {"pass_to_miss": [c for c in names if a[c]["meets"] and not b[c]["meets"]],
            "miss_to_pass": [c for c in names if not a[c]["meets"] and b[c]["meets"]]}


def paired(a, b, names):
    """b vs a: per release difference (b - a) and which is lower; exact two-sided sign test on releases where both are ok (descriptive)."""
    from scipy.stats import binomtest
    both = [c for c in names if a[c]["error_pct"] is not None and b[c]["error_pct"] is not None]
    diff = {c: b[c]["error_pct"] - a[c]["error_pct"] for c in both}
    lower = sum(d < 0 for d in diff.values())
    higher = sum(d > 0 for d in diff.values())
    p = float(binomtest(lower, lower + higher, 0.5).pvalue) if lower + higher else None
    return {"difference_pct": diff, "second_lower": lower, "second_higher": higher, "sign_test_p_two_sided_descriptive": p}


def predictor(rows_arm, metric, names):
    from scipy.stats import spearmanr
    flag = {c: metric[foot_of(c)] > THRESHOLD_PCT for c in names}
    miss = {c: not rows_arm[c]["meets"] for c in names}
    tab = {"flag_miss": sum(flag[c] and miss[c] for c in names), "flag_pass": sum(flag[c] and not miss[c] for c in names),
           "noflag_miss": sum(not flag[c] and miss[c] for c in names), "noflag_pass": sum(not flag[c] and not miss[c] for c in names)}
    ok = [c for c in names if rows_arm[c]["error_pct"] is not None]
    rho = float(spearmanr([metric[foot_of(c)] for c in ok], [rows_arm[c]["error_pct"] for c in ok]).statistic) if len(ok) > 2 else None
    return {"table": tab, "every_miss_flagged": tab["noflag_miss"] == 0, "no_flagged_release_met_tolerance": tab["flag_pass"] == 0,
            "spearman_metric_vs_error": rho, "metric_pct": {c: metric[foot_of(c)] for c in names}}


def costs(cpu, names_attempted, feet, routes, complete):
    """Section 7.1. cpu: dict with B_V, B_96, B_L[foot], D_setup, D_foot[foot], P[arm][case], F (FE k = 5, all segments, summed).
    Totals per strategy; incremental totals with V already available; speed-ups withheld unless the workload is complete."""
    P = cpu["P"]
    N = len(names_attempted)
    H = [f for f in feet if routes[f] == "L"]
    sumP = lambda arm, cs: float(sum(P[arm].get(c, 0.0) for c in cs))
    D = cpu["D_setup"] + sum(cpu["D_foot"][f] for f in feet)
    pc_ = float(sum(P[routes[foot_of(c)]].get(c, 0.0) for c in names_attempted))
    T = {"V": cpu["B_V"] + sumP("V", names_attempted), "L": sum(cpu["B_L"][f] for f in feet) + sumP("L", names_attempted),
         "C": cpu["B_V"] + D + sum(cpu["B_L"][f] for f in H) + pc_, "V96": cpu["B_96"] + sumP("V96", names_attempted)}
    inc = {"V": T["V"] - cpu["B_V"], "C": T["C"] - cpu["B_V"]}
    out = {"N_attempted": N, "flagged_footprints": H, "L_builds_avoided_by_C": len(feet) - len(H), "screening_cpu_s": D,
           "B_V_historical_cpu_s": cpu["B_V"], "totals_cpu_s": T, "per_release_cpu_s": {s: t / N for s, t in T.items()},
           "incremental_with_V_available_cpu_s": inc, "FE_reference_k": cpu.get("k", 5), "FE_cpu_s": cpu["F"],
           "qualification_and_unused_reference_cpu_s": cpu.get("Q", {}),
           "L_build_cpu_s_per_footprint": dict(cpu["B_L"]),
           "prediction_cpu_s_range": {a: [min(P[a].values()), max(P[a].values())] if P[a] else None for a in P}}
    out["speed_up_vs_FE"] = {s: cpu["F"] / t for s, t in T.items()} if complete and cpu["F"] else "withheld: incomplete workload"
    return out


def score_all(preds, refs, routes, metrics, attempted, gate_pct=None):
    names = list(refs)
    rows, const = score_rows(preds, refs)
    rows["C"] = c_rows(rows, routes)
    n = len(names)
    thr = math.ceil(0.875 * n)
    out = {"n": n, "attempted": attempted, "excluded_no_reference": [c for c in attempted if c not in names], "threshold": thr, **const,
           "rows": rows, "summary": {a: summary(rows[a], names) for a in rows}}
    kL = out["summary"]["L"]["k"]
    out["primary"] = {"k_L": kL, "meets_threshold": kL >= thr,
                      "wording": (f"a load-aware static rule (modes ranked by the release's own load footprint, 64 coordinates), built from "
                                  f"static and linear finite-element operations only, met the 1% tolerance on the prespecified local strain "
                                  f"output against the 48 x 48 panel model on {kL} of {n} fresh releases" if kL >= thr
                                  else f"not supported: {kL} of {n}")}
    e = out["summary"]["L"]["groups"]["edge strip"]
    out["strip_subset"] = {"L_edge_strip": e, "all_eight_wording_allowed": e["of"] == 8 and e["meets"] == 8}
    out["paired"] = {"L_vs_V": paired(rows["V"], rows["L"], names), "V96_vs_V": paired(rows["V"], rows["V96"], names),
                     "V96_vs_L": paired(rows["L"], rows["V96"], names)}
    out["changes"] = {"V_to_C": changes(rows["V"], rows["C"], names), "L_to_C": changes(rows["L"], rows["C"], names),
                      "V_to_V96": changes(rows["V"], rows["V96"], names), "L_to_V96": changes(rows["L"], rows["V96"], names)}
    feet = sorted({foot_of(c) for c in attempted}, key=lambda c: int(c[1:]))
    out["C_routes"] = {"routes": {f: routes[f] for f in feet}, "flagged": sum(routes[f] == "L" for f in feet), "screened": len(feet)}
    out["predictor"] = {"V": predictor(rows["V"], {f: metrics[f]["m_V_pct"] for f in feet}, names),
                        "L": predictor(rows["L"], {f: metrics[f]["m_L_pct"] for f in feet}, names)}
    out["near_tolerance"] = {a: [c for c in names if rows[a][c]["error_pct"] is not None and abs(rows[a][c]["error_pct"] - 1) <= 0.2]
                             for a in rows}
    out["reference_uncertainty_gate_e_yy_pct"] = gate_pct
    return out


def score():
    import freeze_panel3
    freeze_panel3.require()
    from panel_score import load_npz
    verify_manifest()                                               # before any reference is opened
    out_dir, d = paths()
    meta = json.loads((d / "startstates.json").read_text())
    attempted = list(meta["cases"])
    pre = json.loads((out_dir / "preflight3.json").read_text())
    G = pre["timestep_check_release"]
    gates = {}
    for kc in (5, 6):
        f = d / "reference" / f"gate_{G}_k{kc}_k{kc + 1}.json"
        gates[kc] = json.loads(f.read_text()) if f.exists() else None
    dec = decide(gates[5], gates[6])
    k = dec["score_k"]
    if k is None:
        raise SystemExit(f"reference resolution not qualified (phase: {dec['phase']}); scoring refused")
    preds = {a: {c: load_npz(d / "pred" / f"pred_{a}_{c}.npz") for c in attempted} for a in ARMS}
    refs = {c: load_npz(d / "reference" / f"ref_{c}_k{k}.npz") for c in attempted if (d / "reference" / f"ref_{c}_k{k}.npz").exists()}
    m = json.loads((out_dir / "models3" / "metrics.json").read_text())
    routes = {f: v["route"] for f, v in m["footprints"].items()}
    out = score_all(preds, refs, routes, m["footprints"], attempted, gates[k]["e_yy_pct"])
    out["reference_k"] = k
    out["gates"] = gates
    feet = sorted({foot_of(c) for c in attempted}, key=lambda c: int(c[1:]))
    rj = lambda p: json.loads(p.read_text())
    cpu = {"B_V": rj(out_dir / "models2" / "v2B_model.json")["cpu_s"]["offline_total"],
           "B_96": rj(out_dir / "models3" / "V96_model.json")["cpu_s"]["offline_total"],
           "B_L": {f: rj(out_dir / "models3" / f"L_{f}_model.json")["cpu_s"]["offline_total"] for f in feet},
           "D_setup": m["screening_cpu_s"]["setup"], "D_foot": m["screening_cpu_s"]["per_footprint"],
           "P": {a: {c: rj(d / "pred" / f"pred_{a}_{c}.json")["cpu_s"] for c in attempted} for a in ARMS},
           "k": k, "F": sum(rj(d / "reference" / f"ref_{c}_k{k}.json")["cpu_s"] for c in refs)}
    seg = d / "reference" / "seg"
    cpu["Q"] = {f"{G} k{k + 1} (qualification)": sum(rj(p)["cpu_s"] for p in seg.glob(f"{G}_k{k + 1}_s*.json"))}
    if k == 6:
        cpu["Q"]["k5 segments incl. the gate release (unused after the failed k5/k6 gate)"] = sum(
            rj(p)["cpu_s"] for p in seg.glob("*_k5_s*.json"))
    out["costs"] = costs(cpu, attempted, feet, routes, complete=len(refs) == len(attempted))
    out["costs"]["start_states_cpu_s"] = meta.get("cpu_s")
    (d / "score.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for a in ("L", "V", "C", "V96"):
        s = out["summary"][a]
        print(f"{a:4s} k = {s['k']} of {out['n']} | worst {s['worst_error_pct']:.3f} | median {s['median_error_pct']:.3f} | misses {s['misses']}")
    print(out["primary"]["wording"])
    return out


def selftest():
    assert route_of(0.99) == "V" and route_of(1.0) == "V" and route_of(1.0 + 1e-12) == "L"
    t = np.arange(1281) * 15.625e-6
    names = [f"R{i}" for i in range(33, 49)]

    def ref(amp):
        s = amp * np.sin(2 * np.pi * 300 * t)
        return {"t": t, "strain": np.c_[s, s, s], "center": s, "q": np.c_[s, s], "lam": np.ones(2)}
    refs = {c: ref(1.0) for c in names}
    good = lambda r, eps: {"status": "ok", "t": r["t"], "strain": r["strain"] * (1 + eps), "center": r["center"], "q": r["q"]}
    preds = {"L": {c: good(refs[c], 0.005) for c in names}, "V": {c: good(refs[c], 0.002) for c in names},
             "V96": {c: good(refs[c], 0.003) for c in names}}
    preds["V"]["R33"] = good(refs["R33"], 0.02)                            # V misses R33/R34; R33's route goes to L
    preds["V"]["R34"] = good(refs["R34"], 0.02)
    preds["L"]["R35"] = {"status": "failed: evaluation cap"}                # routed footprint R35 -> L fails: C must miss R35
    feet = sorted({foot_of(c) for c in names}, key=lambda c: int(c[1:]))
    metrics = {f: {"m_V_pct": 0.5, "m_L_pct": 0.3} for f in feet}
    metrics["R33"]["m_V_pct"] = 1.8
    metrics["R35"]["m_V_pct"] = 1.2
    metrics["R37"]["m_V_pct"] = 1.0                                          # equality: routed to V
    routes = {f: route_of(metrics[f]["m_V_pct"]) for f in feet}
    assert routes["R33"] == "L" and routes["R35"] == "L" and routes["R37"] == "V"
    out = score_all(preds, refs, routes, metrics, names)
    s = out["summary"]
    assert s["L"]["k"] == 15 and out["primary"]["meets_threshold"] and s["V"]["k"] == 14
    assert s["C"]["k"] == 15 and s["C"]["misses"] == ["R35"] and out["rows"]["C"]["R33"]["routed_to"] == "L"
    assert out["rows"]["C"]["R35"]["status"].startswith("failed") and out["rows"]["C"]["R36"]["routed_to"] == "L"
    assert out["changes"]["V_to_C"] == {"pass_to_miss": ["R35"], "miss_to_pass": ["R33", "R34"]}
    pv = out["predictor"]["V"]["table"]
    assert pv == {"flag_miss": 2, "flag_pass": 2, "noflag_miss": 0, "noflag_pass": 12}
    assert out["strip_subset"]["all_eight_wording_allowed"] is False
    # zero and all flags
    for val, want in ((0.1, "V"), (5.0, "L")):
        r2 = {f: route_of(val) for f in feet}
        o2 = score_all(preds, refs, r2, {f: {"m_V_pct": val, "m_L_pct": val} for f in feet}, names)
        assert all(o2["rows"]["C"][c]["routed_to"] == want for c in names) and o2["C_routes"]["flagged"] == (8 if want == "L" else 0)
    # cost reconciliation
    cpu = {"B_V": 1000.0, "B_96": 3000.0, "B_L": {f: 1500.0 for f in feet}, "D_setup": 20.0, "D_foot": {f: 1.0 for f in feet},
           "P": {a: {c: x for c in names} for a, x in (("L", 100.0), ("V", 60.0), ("V96", 300.0))}, "F": 16 * 17000.0}
    co = costs(cpu, names, feet, routes, complete=True)
    T = co["totals_cpu_s"]
    assert T["V"] == 1000 + 16 * 60 and T["L"] == 8 * 1500 + 16 * 100 and T["V96"] == 3000 + 16 * 300
    assert T["C"] == 1000 + 28 + 2 * 1500 + 4 * 100 + 12 * 60 and co["L_builds_avoided_by_C"] == 6
    assert co["incremental_with_V_available_cpu_s"]["C"] == T["C"] - 1000
    assert costs(cpu, names, feet, routes, complete=False)["speed_up_vs_FE"].startswith("withheld")
    assert co["speed_up_vs_FE"]["V"] == 16 * 17000.0 / T["V"]
    # time-step qualification and fallback (Section 6)
    P_, F_ = {"pass": True}, {"pass": False}
    cs = [f"R{i}" for i in range(33, 49)]
    assert decide(None, None) == {"phase": "k5 with gate", "score_k": None}
    assert decide(P_, None)["score_k"] == 5 and decide(P_, F_)["score_k"] == 5
    assert decide(F_, None) == {"phase": "k6 fallback with gate", "score_k": None}
    assert decide(F_, P_) == {"phase": "k6", "score_k": 6}
    assert decide(F_, F_) == {"phase": "stop", "score_k": None}
    ch = chains(decide(None, None), "R34", cs)
    assert ch[:3] == [("R34", 6), ("R34", 5), ("R33", 5)] and len(ch) == 17
    assert chains(decide(P_, None), "R34", cs) == [("R34", 5)] + [(c, 5) for c in cs if c != "R34"]
    ch = chains(decide(F_, None), "R34", cs)
    assert ch[0] == ("R34", 7) and ("R34", 6) not in ch and ("R34", 5) not in ch and len(ch) == 16 and all(k == 6 for _, k in ch[1:])
    assert chains(decide(F_, P_), "R34", cs) == [("R34", 6)] + [(c, 6) for c in cs if c != "R34"]
    assert chains(decide(F_, F_), "R34", cs) == []
    # weak release and excluded reference
    refs2 = dict(refs); refs2["R48"] = ref(0.01); del refs2["R47"]
    preds2 = {a: dict(v) for a, v in preds.items()}; preds2["L"]["R48"] = good(refs2["R48"], 0.5)
    o3 = score_all(preds2, refs2, routes, metrics, names)
    assert o3["n"] == 15 and o3["excluded_no_reference"] == ["R47"] and o3["weak_releases"] == ["R48"] and o3["rows"]["L"]["R48"]["meets"]
    print("selftest passed")


if __name__ == "__main__":
    {"manifest": make_manifest, "score": score, "selftest": selftest}[sys.argv[1]]()
