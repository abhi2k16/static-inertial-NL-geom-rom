"""Fourth panel evaluation (protocol_panel4.md): start states, indicator and routes, builds, predictions, manifest, scoring, cost
reconciliation and reference scheduling. Everything here is unusable before panel4.sha256 exists (freeze_panel4.require) except
`selftest`, which uses synthetic data only. Reuses, unchanged, the frozen protocol-3 machinery (rule_v3, panel3_score, panel3_ref).

Regions A-D (selection.json) with releases R49/R50, R51/R52, R53/R54, R55/R56 (odd = downward +, even = upward -), all at 1.0 E0.

    python panel4_run.py startstates         -> results/panel/fresh4/startstates.npz (+ .json)
    python panel4_run.py metrics             -> results/panel/models4/metrics.json  (indicator, 400 modes, routes; checks selection.json)
    python panel4_run.py build V|L64|L96 <region>   V = hash check of the universal model only; L96 only for flagged regions
    python panel4_run.py predict V|L64|L96 <case> [<case> ...]   -> results/panel/fresh4/pred/pred_<tag>_<case>.npz (+ .json)
                                             a failure (exception, no model, integrator status) is stored as a status and scores as a miss
    python panel4_run.py manifest            SHA-256 of all predictions, models, metrics, start states -> fresh4/manifest.json (once,
                                             before any reference segment)
    python panel4_run.py gate | plan [n] | status | segment <case> <k> <j> | join <case> <k>     references (protocol 3 Section 6)
    python panel4_run.py score               verifies the manifest first -> results/panel/fresh4/score.json
    python panel4_run.py selftest            synthetic checks (no FE)

Regional error E_j = max over the two directions (a missing or failed prediction is a miss); a region meets the tolerance when E_j < 1%.
Strategies: V (universal 64), L64 (= width rule, rebuilt everywhere), C (L64 for regions with indicator > 1.0%, else V), comparator L96
(flagged regions only; outside C and the primary cost).
"""
import json
import sys
import time

import numpy as np

import check_transient as ct
import panel_cases as pc
import panel3_score as s3
import panel3_ref as r3

SET = "fresh4"
MODELS4 = ct.OUT / "models4"
DRAFT = ct.OUT / "panel4_draft"
POOL = 400
REGIONS = {"A": ("R49", "R50"), "B": ("R51", "R52"), "C": ("R53", "R54"), "D": ("R55", "R56")}
GATE_CASE = "R50"
CUT = s3.THRESHOLD_PCT


def region_of(case):
    return next(r for r, cs in REGIONS.items() if case in cs)


def need():
    import freeze_panel4
    freeze_panel4.require()


def selection():
    return json.loads((DRAFT / "selection.json").read_text())["selected"]


def startstates():
    need()
    import panel2_set as p2
    from check_transient import H
    from panel_fast import preload
    from startstate_check import load_of
    out = ct.OUT / SET
    out.mkdir(parents=True, exist_ok=True)
    target = out / "startstates.npz"
    if target.exists():
        raise SystemExit(f"{target} exists; start states are written once")
    sel = selection()
    pre = json.loads((DRAFT / "preflight.json").read_text())
    c0 = time.process_time()
    s, asm, K0, lam, phi, E0 = p2.setup()
    f = asm.free
    arrays, meta = {}, {"setup": __doc__, "E0_J": E0, "cases": {}}
    for reg, (c_dn, c_up) in REGIONS.items():
        box = tuple(x / 48 for x in sel[reg]["box48"])
        g = load_of(s, [box])
        for name, sign in ((c_dn, +1), (c_up, -1)):
            d = 1.0 * H
            for _ in range(8):
                u, p = preload(asm, g, g, sign * d)
                U = asm.strain_energy(u)
                if abs(U / E0 - 1) < 1e-4:
                    break
                d *= np.sqrt(E0 / U)
            else:
                raise RuntimeError(f"{name}: energy matching failed")
            q = phi.T @ (asm.M @ u[f])
            cum = np.cumsum(0.5 * lam * q**2) / (0.5 * u[f] @ (K0 @ u[f]))
            arrays[name] = u
            meta["cases"][name] = {"boxes": [list(box)], "box48": sel[reg]["box48"], "sign": sign, "level": 1.0, "region": reg,
                                   "energy_E0": float(U / E0), "patch_deflection_h": float(sign * d / H), "resultant_N": float(p),
                                   "share_m10": float(cum[9]), "share_m40": float(cum[39])}
            print(name, json.dumps(meta["cases"][name]), flush=True)
    gate = min(meta["cases"], key=lambda k: (meta["cases"][k]["share_m10"], int(k[1:])))
    if gate != GATE_CASE:
        raise SystemExit(f"gate release is {gate}, not the recorded {GATE_CASE}")
    meta["gate_release"] = gate
    np.savez(target, **arrays)
    meta["sha256"] = pc.sha256(target)
    meta["cpu_s"] = time.process_time() - c0
    (out / "startstates.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def pool_amplitudes():
    """Panel, 400 modes, strain gradient and the amplitudes A_i of every region (rule_v3 definitions); returns also CPU of the extraction."""
    import rule_v3 as v
    c0 = time.process_time()
    p = v.rp.Panel()
    g = v.rv.strain_gradient(p, v.rv.strain_mask(p))
    lam, phi = v.rv.eigsh(p.K, k=POOL, M=p.M, sigma=0., which="LM", v0=np.random.default_rng(31).normal(size=len(g)))
    phi = phi[:, np.argsort(lam)]
    ext = time.process_time() - c0
    sel = selection()
    amps = {r: v.own_amplitudes(p, dict(g=g, phi=phi), [tuple(x / 48 for x in sel[r]["box48"])]) for r in REGIONS}
    return v, p, phi, amps, ext


def metrics():
    need()
    target = MODELS4 / "metrics.json"
    MODELS4.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise SystemExit("metrics exist")
    v, p, phi, amps, ext = pool_amplitudes()
    vm = v.v_modes_used()
    sel = selection()
    out = {"threshold_pct": CUT, "pool": POOL, "extraction_cpu_s": ext, "regions": {}}
    for r, a in amps.items():
        t0 = time.process_time()
        m = v.missed_pct(a, vm)
        if abs(m - sel[r]["N400"]) > 1e-6 * max(1.0, sel[r]["N400"]):
            raise SystemExit(f"region {r}: indicator {m} does not reproduce selection.json {sel[r]['N400']}")
        mL = v.missed_pct(a, np.r_[np.arange(v.rv.N_BASE), v.aware_rank(a)[:64 - v.rv.N_BASE]])
        out["regions"][r] = {"m_V_pct": m, "m_L64_pct": mL, "route": s3.route_of(m), "screening_cpu_s": time.process_time() - t0}
        print(r, json.dumps(out["regions"][r]), flush=True)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")


def build(tag, region):
    need()
    import rule_v3 as v
    if tag == "V":
        v.verify_v()
        print("universal model matches fresh2/manifest.json")
        return
    MODELS4.mkdir(parents=True, exist_ok=True)
    m = json.loads((MODELS4 / "metrics.json").read_text())["regions"]
    if tag == "L96" and m[region]["route"] != "L":
        raise SystemExit(f"{region} is not flagged; the 96-coordinate comparator is built for flagged regions only")
    name = f"{tag}_{region}"
    if (MODELS4 / f"{name}_model.json").exists():
        raise SystemExit(f"{name} exists")
    c0 = time.process_time()
    p = v.rp.Panel()
    g = v.rv.strain_gradient(p, v.rv.strain_mask(p))
    lam, phi = v.rv.eigsh(p.K, k=POOL, M=p.M, sigma=0., which="LM", v0=np.random.default_rng(31).normal(size=len(g)))
    phi = phi[:, np.argsort(lam)]
    a = v.own_amplitudes(p, dict(g=g, phi=phi), [tuple(x / 48 for x in selection()[region]["box48"])])
    size = 64 if tag == "L64" else 96
    modes = np.r_[np.arange(v.rv.N_BASE), v.aware_rank(a)[:size - v.rv.N_BASE]]
    assert len(set(modes.tolist())) == size
    v.build_model(p, dict(phi=phi), modes, name, MODELS4, {"region": region, "pool": POOL, "own_metric_pct": v.missed_pct(a, modes)}, c0)


def model_path(tag, case):
    import rule_v3 as v
    return v.V_MODEL if tag == "V" else MODELS4 / f"{tag}_{region_of(case)}_model"


def predict(tag, cases):
    need()
    import rule_v3 as v
    import condensed_rom as cr
    import panel_arms as pa
    from scipy.linalg import eigh
    p = v.rp.Panel()
    mask = v.rv.strain_mask(p)
    states, meta = pc.load(SET)
    out = pc.set_dir(SET) / "pred"
    out.mkdir(parents=True, exist_ok=True)
    if tag == "V":
        v.verify_v()
    loaded = {}
    for case in cases:
        if case not in meta["cases"]:
            raise SystemExit(f"{case} not in the fresh4 start states")
        stem = out / f"pred_{tag}_{case}"
        if stem.with_suffix(".json").exists():
            raise SystemExit(f"{stem}.json exists")
        path = model_path(tag, case)
        rec = {"model": path.name, "case": case}
        arrays = {"status": np.array("no model")}
        rec.update(status="no model", cpu_s=0.0)
        if path.with_suffix(".npz").exists():
            try:
                if path not in loaded:
                    d = np.load(path.with_suffix(".npz"))
                    cm = cr.Condensed(p, d["basis"])
                    if np.abs(cm.T - d["T"]).max() > 1e-10:
                        raise SystemExit(f"{path.name}: basis reconstruction differs from the saved model")
                    M_red = d["M_red"]
                    lam_all, V = eigh(d["K_red"], M_red)
                    loaded[path] = (cm, v.rv.Poly(d), np.linalg.inv(M_red), lam_all[:v.rp.M_RET], V[:, :v.rp.M_RET].T @ M_red)
                cm, poly, Minv, lam, P10 = loaded[path]

                def guard10(x, w):
                    xi, vi = P10 @ x, P10 @ w
                    return 0.5 * (vi @ vi + lam @ xi**2)

                q0 = cm.T.T @ (cm.Mtt @ states[case][p.f][cm.it])
                c = time.process_time()
                res = v.rp.simulate(lambda x, w: -(Minv @ poly(x)), q0, np.zeros_like(q0), lam, 20e-3, guard=guard10)
                rec.update(status=res["status"], evaluations=res["evaluations"])
                arrays = {"status": np.array(res["status"])}
                if res["status"] == "ok":
                    eps, center, q6 = pa.outputs(p, np.array([cm.field(e) for e in res["q"]]), mask)
                    arrays.update(t=res["t"], strain=eps, center=center, q=q6)
                rec["cpu_s"] = time.process_time() - c
            except SystemExit:
                raise
            except Exception as e:                                     # recorded, scored as a miss; never silently dropped
                rec.update(status=f"failed: {type(e).__name__}: {str(e)[:200]}", cpu_s=0.0)
                arrays = {"status": np.array(rec["status"])}
        np.savez(stem.with_suffix(".npz"), **arrays)
        stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps(rec), flush=True)


def flagged_regions(m):
    return [r for r in REGIONS if m[r]["route"] == "L"]


def expected_preds(meta, m):
    fl = flagged_regions(m)
    return [("V", c) for c in meta["cases"]] + [("L64", c) for c in meta["cases"]] + [("L96", c) for c in meta["cases"] if region_of(c) in fl]


def manifest_files(d, m_meta):
    files = sorted((d / "pred").glob("pred_*")) + [d / "startstates.npz", d / "startstates.json"]
    files += sorted(MODELS4.glob("*")) + [ct.OUT / "models2" / "v2B_model.npz", ct.OUT / "models2" / "v2B_model.json"]
    return files


def make_manifest():
    need()
    d = ct.OUT / SET
    target = d / "manifest.json"
    if target.exists():
        raise SystemExit("manifest exists; it is written once")
    if (d / "reference" / "seg").exists() and any((d / "reference" / "seg").iterdir()):
        raise SystemExit("reference segments exist; the manifest must precede every reference")
    meta = json.loads((d / "startstates.json").read_text())
    m = json.loads((MODELS4 / "metrics.json").read_text())["regions"]
    miss = [str(d / "pred" / f"pred_{t}_{c}.{x}") for t, c in expected_preds(meta, m) for x in ("npz", "json")
            if not (d / "pred" / f"pred_{t}_{c}.{x}").exists()]
    if miss:
        raise SystemExit(f"missing before sealing: {miss[:5]}")
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {str(f): s3.sha256(f) for f in manifest_files(d, meta)}}
    target.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"manifest: {len(rec['files'])} files")


def verify_manifest():
    d = ct.OUT / SET
    rec = json.loads((d / "manifest.json").read_text())
    if {str(f): s3.sha256(f) for f in manifest_files(d, None)} != rec["files"]:
        raise SystemExit("prediction manifest does not match")


# ---------------------------------------------------------------- references (protocol 3 Section 6, fresh4 paths)
def seg_dir():
    return pc.set_dir(SET) / "reference" / "seg"


def gate_records():
    d = pc.set_dir(SET) / "reference"
    f = lambda kc: d / f"gate_{GATE_CASE}_k{kc}_k{kc + 1}.json"
    return tuple(json.loads(f(kc).read_text()) if f(kc).exists() else None for kc in (5, 6))


def ref_state():
    meta = json.loads((pc.set_dir(SET) / "startstates.json").read_text())
    dec = s3.decide(*gate_records())
    return [(c, k, sum(r3.seg_stem(seg_dir(), c, k, j).with_suffix(".json").exists() for j in range(r3.n_segments(k))),
             any(r3.Path(str(r3.seg_stem(seg_dir(), c, k, j)) + ".started").exists() for j in range(r3.n_segments(k))))
            for c, k in s3.chains(dec, GATE_CASE, list(meta["cases"]))]


def gate():
    need()
    import panel_r4_gate
    g56, g67 = gate_records()
    if g56 is None:
        return panel_r4_gate.gate(SET, GATE_CASE, 5, 6)
    if not g56["pass"] and g67 is None:
        return panel_r4_gate.gate(SET, GATE_CASE, 6, 7)
    raise SystemExit(f"no gate pending (phase: {s3.decide(g56, g67)['phase']})")


def plan(n=5):
    st = ref_state()
    ready = [(c, k, done) for c, k, done, running in st if not running and done < r3.n_segments(k)]
    for c, k, j in ready[:max(0, n - sum(running for *_, running in st))]:
        print(c, k, j)


def status():
    print("phase:", s3.decide(*gate_records())["phase"])
    for c, k, done, running in ref_state():
        print(f"{c} k{k}: {done}/{r3.n_segments(k)} segments" + (" (running)" if running else ""))


# ---------------------------------------------------------------- scoring
def region_table(rows_arm, regions):
    """E_j = max over the two directions; a missing error counts as a miss (infinite)."""
    out = {}
    for r in regions:
        es = [rows_arm[c]["error_pct"] if rows_arm[c]["error_pct"] is not None else np.inf for c in REGIONS[r]]
        out[r] = {"E_pct": float(max(es)), "meets": bool(max(es) < 1.0), "directions": {c: rows_arm[c]["error_pct"] for c in REGIONS[r]}}
    return out


def interpret(tab, flagged):
    """Evaluates the observation rows of protocol Section 6 from regional results tab[arm][region] (V, L64, C, L96)."""
    obs = []
    nf = [r for r in REGIONS if r not in flagged]
    for r in flagged:
        V, L = tab["V"][r], tab["L64"][r]
        if not V["meets"]:
            obs.append(f"{r}: flagged, fails with V (indicator found an inadequacy missed by the edge-location rule)")
            if L["meets"]:
                obs.append(f"{r}: ... and the rebuilt model meets the tolerance (information actionable)")
            elif L["E_pct"] < V["E_pct"]:
                obs.append(f"{r}: ... and the rebuilt model improves but stays above 1% (partial improvement)")
            else:
                obs.append(f"{r}: ... and the rebuilt model is not better (flag right, rebuilding did not help)")
        elif L["meets"]:
            obs.append(f"{r}: flagged, passes with V and with the rebuilt model (rebuilding unnecessary: false flag)")
        else:
            obs.append(f"{r}: flagged, passes with V and fails with the rebuilt model (rebuilding introduced an accuracy loss)")
    for r in nf:
        if not tab["V"][r]["meets"]:
            obs.append(f"{r}: unflagged, fails with V (missed warning: limitation of the screening)")
    if flagged and all(tab["V"][r]["meets"] for r in flagged):
        obs.append("no flagged region fails with V (no practical advantage over the simple rules shown on this test)")
    if any(not tab["V"][r]["meets"] for r in flagged) and any(tab["V"][r]["meets"] for r in nf):
        obs.append("a flagged region fails with V and an unflagged region passes (indicator separated loads a width rule treats alike)")
    for a, b in (("B", "D"),):
        obs.append(f"equal-area pair {a}/{b}: V errors {tab['V'][a]['E_pct']:.3f}/{tab['V'][b]['E_pct']:.3f}%, flagged {a in flagged}/{b in flagged}")
    return obs


def cost_report(cpu, meta_cases, flagged, complete):
    """Section 6a: reported separately; the 96-coordinate comparator stays outside the primary selective-rebuilding cost."""
    P = cpu["P"]
    sumP = lambda arm, cs: float(sum(P[arm].get(c, 0.0) for c in cs))
    cs = list(meta_cases)
    routed = {c: ("L64" if region_of(c) in flagged else "V") for c in cs}
    prim = {"universal_reuse_cpu_s": 0.0, "universal_standalone_cpu_s": cpu["B_V"],
            "screening_cpu_s": cpu["D_setup"] + sum(cpu["D_region"].values()),
            "incremental_400_mode_extraction_cpu_s": cpu["ext"],
            "L64_builds_flagged_cpu_s": sum(cpu["B_L64"][r] for r in flagged),
            "predictions_routed_cpu_s": float(sum(P[routed[c]].get(c, 0.0) for c in cs))}
    prim["C_incremental_total_cpu_s"] = prim["screening_cpu_s"] + prim["incremental_400_mode_extraction_cpu_s"] + prim["L64_builds_flagged_cpu_s"] + prim["predictions_routed_cpu_s"]
    sec = {"L96_builds_cpu_s": sum(cpu["B_L96"].values()), "L96_predictions_cpu_s": sumP("L96", cs)}
    allL = {"L64_builds_all_cpu_s": sum(cpu["B_L64"].values()), "L64_predictions_cpu_s": sumP("L64", cs)}
    V = {"V_predictions_cpu_s": sumP("V", cs)}
    ref = {"reference_cpu_s": cpu["F"], "qualification_and_unused_cpu_s": cpu.get("Q", {})}
    return {"primary_C": prim, "universal": V, "L64_all_regions_width_rule": allL, "secondary_L96_comparator": sec, "reference": ref,
            "speed_up_vs_reference": {"V": cpu["F"] / (cpu["B_V"] + V["V_predictions_cpu_s"]) if complete and cpu["F"] else "withheld",
                                      "C_incremental": cpu["F"] / prim["C_incremental_total_cpu_s"] if complete and cpu["F"] else "withheld"}}


def score_all(preds, refs, m, flagged, attempted):
    names = list(refs)
    rows, const = s3.score_rows({a: p for a, p in preds.items()}, refs)
    routes = {r: ("L64" if r in flagged else "V") for r in REGIONS}
    rows["C"] = {c: {**rows[routes[region_of(c)]][c], "routed_to": routes[region_of(c)]} for c in rows["V"]}
    regions_ok = [r for r in REGIONS if all(c in refs for c in REGIONS[r])]
    tab = {a: region_table(rows[a], regions_ok if a != "L96" else [r for r in regions_ok if r in flagged]) for a in ("V", "L64", "C", "L96")}
    return {"attempted": attempted, "excluded_no_reference": [c for c in attempted if c not in names], **const,
            "rows": rows, "regions": tab, "flagged": flagged,
            "indicator_pct": {r: m[r]["m_V_pct"] for r in REGIONS},
            "passes_of_regions": {a: sum(t["meets"] for t in tab[a].values()) for a in tab},
            "passes_of_releases": {a: sum(rows[a][c]["meets"] for c in names) for a in ("V", "L64", "C")},
            "interpretation": interpret(tab, flagged) if len(regions_ok) == 4 else ["incomplete references: no interpretation"]}


def score():
    need()
    from panel_score import load_npz
    verify_manifest()
    d = ct.OUT / SET
    meta = json.loads((d / "startstates.json").read_text())
    attempted = list(meta["cases"])
    dec = s3.decide(*gate_records())
    k = dec["score_k"]
    if k is None:
        raise SystemExit(f"reference resolution not qualified (phase: {dec['phase']}); scoring refused")
    mj = json.loads((MODELS4 / "metrics.json").read_text())
    m = mj["regions"]
    fl = flagged_regions(m)
    load = lambda t, c: load_npz(d / "pred" / f"pred_{t}_{c}.npz")
    preds = {"V": {c: load("V", c) for c in attempted}, "L64": {c: load("L64", c) for c in attempted},
             "L96": {c: load("L96", c) for c in attempted if region_of(c) in fl}}
    refs = {c: load_npz(d / "reference" / f"ref_{c}_k{k}.npz") for c in attempted if (d / "reference" / f"ref_{c}_k{k}.npz").exists()}
    out = score_all(preds, refs, m, fl, attempted)
    out["reference_k"] = k
    rj = lambda p: json.loads(p.read_text())
    cpu = {"B_V": rj(ct.OUT / "models2" / "v2B_model.json")["cpu_s"]["offline_total"],
           "B_L64": {r: rj(MODELS4 / f"L64_{r}_model.json")["cpu_s"]["offline_total"] for r in REGIONS},
           "B_L96": {r: rj(MODELS4 / f"L96_{r}_model.json")["cpu_s"]["offline_total"] for r in fl},
           "D_setup": 0.0, "D_region": {r: m[r]["screening_cpu_s"] for r in REGIONS}, "ext": mj["extraction_cpu_s"],
           "P": {a: {c: rj(d / "pred" / f"pred_{a}_{c}.json")["cpu_s"] for c in (attempted if a != "L96" else [c for c in attempted if region_of(c) in fl])}
                 for a in ("V", "L64", "L96")},
           "F": sum(rj(d / "reference" / f"ref_{c}_k{k}.json")["cpu_s"] for c in refs)}
    seg = d / "reference" / "seg"
    cpu["Q"] = {f"{GATE_CASE} k{k + 1} (qualification)": sum(rj(p)["cpu_s"] for p in seg.glob(f"{GATE_CASE}_k{k + 1}_s*.json"))}
    if k == 6:
        cpu["Q"]["k5 segments (unused after the failed k5/k6 gate)"] = sum(rj(p)["cpu_s"] for p in seg.glob("*_k5_s*.json"))
    out["costs"] = cost_report(cpu, attempted, fl, complete=len(refs) == len(attempted))
    out["costs"]["start_states_cpu_s"] = meta.get("cpu_s")
    (d / "score.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"flagged": fl, "passes_of_regions": out["passes_of_regions"], "passes_of_releases": out["passes_of_releases"]}))
    for line in out["interpretation"]:
        print(" -", line)


# ---------------------------------------------------------------- self-test (synthetic)
def selftest():
    t = np.arange(1281) * 15.625e-6
    cases = [c for cs in REGIONS.values() for c in cs]

    def ref(amp=1.0):
        s = amp * np.sin(2 * np.pi * 300 * t)
        return {"t": t, "strain": np.c_[s, s, s], "center": s, "q": np.c_[s, s], "lam": np.ones(2)}
    refs = {c: ref() for c in cases}
    good = lambda r, e: {"status": "ok", "t": r["t"], "strain": r["strain"] * (1 + e), "center": r["center"], "q": r["q"]}
    bad = lambda msg: {"status": msg}
    m = {r: {"m_V_pct": x, "route": s3.route_of(x), "screening_cpu_s": 1.0} for r, x in zip("ABCD", (2.17, 1.35, 0.85, 1.0))}
    assert [r for r in m if m[r]["route"] == "L"] == ["A", "B"] and m["D"]["route"] == "V"       # equality goes to V
    fl = flagged_regions(m)
    preds = {"V": {c: good(refs[c], 0.002) for c in cases}, "L64": {c: good(refs[c], 0.004) for c in cases},
             "L96": {c: good(refs[c], 0.001) for c in cases if region_of(c) in fl}}
    # A fails with V in one direction only (region error = max); B's rebuilt model fails to run; C unflagged fails with V
    preds["V"]["R50"] = good(refs["R50"], 0.03)
    preds["L64"]["R51"] = bad("failed: RuntimeError: x")
    preds["V"]["R54"] = good(refs["R54"], 0.02)
    o = score_all(preds, refs, m, fl, cases)
    r = o["regions"]
    assert not r["V"]["A"]["meets"] and r["V"]["A"]["E_pct"] > 2.0 and r["L64"]["A"]["meets"] and r["C"]["A"]["meets"]
    assert r["L64"]["B"]["E_pct"] == np.inf and not r["C"]["B"]["meets"] and r["V"]["B"]["meets"]
    assert not r["V"]["C"]["meets"] and not r["C"]["C"]["meets"] and r["C"]["D"]["meets"]
    assert o["passes_of_regions"] == {"V": 2, "L64": 3, "C": 2, "L96": 2}
    txt = " | ".join(o["interpretation"])
    assert "A: flagged, fails with V" in txt and "A: ... and the rebuilt model meets" in txt and "B: flagged, passes with V and fails with the rebuilt" in txt
    assert "C: unflagged, fails with V" in txt and "separated loads" in txt and "equal-area pair B/D" in txt
    # no flagged failure at all
    preds["V"]["R50"] = good(refs["R50"], 0.002)
    assert "no flagged region fails with V" in " | ".join(score_all(preds, refs, m, fl, cases)["interpretation"])
    # missing reference for a region: excluded, no interpretation
    refs2 = {c: v for c, v in refs.items() if c != "R56"}
    o2 = score_all(preds, refs2, m, fl, cases)
    assert o2["excluded_no_reference"] == ["R56"] and "D" not in o2["regions"]["V"] and o2["interpretation"][0].startswith("incomplete")
    # all flagged / none flagged routes
    for fl2 in (list(REGIONS), []):
        o3 = score_all({**preds, "L96": {c: preds["L64"][c] for c in cases if region_of(c) in fl2}}, refs, m, fl2, cases)
        assert all(o3["rows"]["C"][c]["routed_to"] == ("L64" if region_of(c) in fl2 else "V") for c in cases)
    # cost reconciliation: parts sum to the primary total, the comparator stays outside it
    cpu = {"B_V": 1000.0, "B_L64": {r: 1400.0 for r in REGIONS}, "B_L96": {r: 3700.0 for r in fl}, "D_setup": 0.0,
           "D_region": {r: 1.0 for r in REGIONS}, "ext": 60.0,
           "P": {"V": {c: 60.0 for c in cases}, "L64": {c: 100.0 for c in cases}, "L96": {c: 300.0 for c in cases if region_of(c) in fl}}, "F": 8 * 36900.0}
    co = cost_report(cpu, cases, fl, True)
    p = co["primary_C"]
    assert p["L64_builds_flagged_cpu_s"] == 2800 and p["predictions_routed_cpu_s"] == 4 * 100 + 4 * 60 and p["screening_cpu_s"] == 4
    assert p["C_incremental_total_cpu_s"] == 4 + 60 + 2800 + 640
    assert co["secondary_L96_comparator"] == {"L96_builds_cpu_s": 7400, "L96_predictions_cpu_s": 1200.0}
    assert costs_withheld(cpu, cases, fl)
    # reference scheduling uses the same decision logic as protocol 3 with R50 as gate
    ch = s3.chains(s3.decide(None, None), GATE_CASE, cases)
    assert ch[:3] == [(GATE_CASE, 6), (GATE_CASE, 5), ("R49", 5)] and len(ch) == 9
    # failure handling in region_table: None error is a miss
    assert not region_table({"R49": {"error_pct": None}, "R50": {"error_pct": 0.1}}, ["A"])["A"]["meets"]
    # explicit regions and gate
    assert sorted(cases) == [f"R{i}" for i in range(49, 57)] and region_of("R56") == "D"
    print("selftest passed")


def costs_withheld(cpu, cases, fl):
    c = cost_report(cpu, cases, fl, False)
    return c["speed_up_vs_reference"] == {"V": "withheld", "C_incremental": "withheld"}


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "selftest"
    if cmd == "startstates":
        startstates()
    elif cmd == "metrics":
        metrics()
    elif cmd == "build":
        build(a[1], a[2] if len(a) > 2 else None)
    elif cmd == "predict":
        predict(a[1], a[2:])
    elif cmd == "manifest":
        make_manifest()
    elif cmd == "gate":
        gate()
    elif cmd == "plan":
        plan(*(int(x) for x in a[1:2]))
    elif cmd == "status":
        status()
    elif cmd == "segment":
        need()
        c, k, j = a[1], int(a[2]), int(a[3])
        if not 0 <= j < r3.n_segments(k):
            raise SystemExit("segment index out of range")
        r3.run_segment(r3.Model(), SET, c, k, j, r3.SEG_MS[k], seg_dir())
    elif cmd == "join":
        need()
        r3.join(a[1], int(a[2]), which=SET, d=seg_dir(), target_dir=pc.set_dir(SET) / "reference")
    elif cmd == "score":
        score()
    else:
        selftest()
