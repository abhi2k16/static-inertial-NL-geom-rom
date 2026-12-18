"""Matched seven-dual study, stages M5-M7 (protocol_matched7_draft.md, Draft 2, sections 6-8): sealed predictions, G references, scoring.

    python matched7_g.py predict       M5: A7 and C7, seeds 1-5, G01-G16, serial and alone on the machine; then the seal manifest
    python matched7_g.py verify        verify the seal (fails closed on a missing, modified or extra prediction)
    python matched7_g.py ref G01 4     M6: one FE reference, k = 3, 4 or 5; refuses unless the predictions are sealed
    python matched7_g.py score         M7: reference qualification, scoring, paired outcomes, margins, costs, decision table
    python matched7_g.py dry           software test of the whole pipeline on D71-D74 (seed 1 only) in results/matched7/dry; not evidence

Seed-s models: A7 = results/matched7/A7_seed<s>.npz; C7 = A7 plus the increment with theta from results/matched7/m2_record.json. Order of the arms in
a task alternates by ascending G index (A7 first on odd indices). Every run is saved on its own and a killed job can be resumed without redoing a
run, so the primary timing of a task is the one recorded when it first ran. Nothing here changes a model, a rule or a criterion.
"""
import hashlib
import json
import platform
import sys
import time

import numpy as np
import scipy

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import check_matched7_cases as CC
import freeze_matched7_dev as L
import freeze_matched7_prosp as FP
import matched7_model as X
import stage1 as S1
import stage3_m2 as M

HERE, OUTM = L.HERE, X.OUT
COLS = M.S0.COLS
SEEDS = tuple(M.SEEDS)
ARMS = ("A7", "C7")


class Kind:
    def __init__(self, kind):
        self.kind = kind
        data = json.loads((HERE / "matched7_cases.json").read_text())
        self.cases = data["evaluation"] if kind == "G" else data["development"]
        self.root = OUTM / ("G" if kind == "G" else "dry")
        self.pred, self.ref = self.root / "pred", (self.root / "reference" if kind == "G" else OUTM / "reference")
        self.seeds = SEEDS if kind == "G" else (1,)
        self.names = sorted(self.cases)

    def require(self):
        if self.kind == "G":
            FP.require()


def level(row):
    return row[2] + (row[5] if len(row) == 6 else 0.0)


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def models(op, lam):
    m2 = json.loads((OUTM / "m2_record.json").read_text())
    out = {}
    for s in SEEDS:
        a7 = X.load_a7(s, op)
        out[("A7", s)] = a7
        out[("C7", s)] = X.make_c7(a7, np.array(m2["seeds"][str(s)]["theta"]), lam, op)
    return out, m2


def expected_files(K):
    return {f"{arm}_s{s}_{n}.npz" for arm in ARMS for s in K.seeds for n in K.names}


# ---------------------------------------------------------------- M5: predictions and seal
def predict(K):
    K.require()
    assert not (K.root / "manifest.json").exists(), "already sealed"
    if K.kind == "G":
        assert not any(K.ref.glob("*.npz")) if K.ref.exists() else True, "a G reference exists: predictions must precede every reference"
    K.pred.mkdir(parents=True, exist_ok=True)
    beam = F.FlatBeam()
    op = M.Operators(beam)
    mods, _ = models(op, beam.lam)
    log = K.pred / "log.jsonl"
    for seed in K.seeds:
        for idx, name in enumerate(K.names, 1):
            order = ARMS if idx % 2 == 1 else ARMS[::-1]
            for arm in order:
                path = K.pred / f"{arm}_s{seed}_{name}.npz"
                if path.exists():
                    continue
                t0 = time.perf_counter()
                out = X.run(mods[(arm, seed)], beam, CC.case(K.cases[name]), F.WINDOW)
                wall = time.perf_counter() - t0
                if out["status"] == "ok":
                    np.savez(path, q=out["q"], status=out["status"], cpu_s=out["cpu_s"], wall_s=wall, evaluations=out.get("evaluations", -1))
                else:
                    np.savez(path, status=out["status"], cpu_s=out["cpu_s"], wall_s=wall, evaluations=out.get("evaluations", -1))
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"time": time.strftime("%F %T"), "file": path.name, "status": out["status"], "cpu_s": out["cpu_s"], "wall_s": wall}) + "\n")
                print(path.name, out["status"], f"{out['cpu_s']:.1f} CPU-s", flush=True)
    seal(K)


def seal(K):
    files = sorted(p.name for p in K.pred.glob("*.npz"))
    missing = expected_files(K) - set(files)
    assert not missing, f"missing predictions: {sorted(missing)[:5]}"
    manifest = {"sealed": time.strftime("%Y-%m-%d %H:%M:%S %z"), "n": len(files), "sha256": {f: sha_file(K.pred / f) for f in files},
                "log_sha256": sha_file(K.pred / "log.jsonl"),
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                "platform": platform.platform(), "processor": platform.processor()}}
    if K.kind == "G":
        manifest["prospective_freeze"] = FP.summary()
    with (K.root / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print("sealed", len(files), "predictions")


def verify_seal(K):
    path = K.root / "manifest.json"
    if not path.exists():
        raise SystemExit("predictions are not sealed")
    m = json.loads(path.read_text())
    files = {p.name for p in K.pred.glob("*.npz")}
    if files != set(m["sha256"]) or files != expected_files(K):
        raise SystemExit(f"seal broken: file set differs (extra {sorted(files - set(m['sha256']))[:3]}, missing {sorted(set(m['sha256']) - files)[:3]})")
    bad = [f for f in files if sha_file(K.pred / f) != m["sha256"][f]]
    if bad or sha_file(K.pred / "log.jsonl") != m["log_sha256"]:
        raise SystemExit(f"seal broken: modified {bad[:3]}")
    return m


# ---------------------------------------------------------------- M6: references
def reference(K, name, k):
    K.require()
    verify_seal(K)
    k = int(k)
    assert k in (3, 4, 5) and name in K.cases
    path = K.ref / f"{name}_k{k}.npz"
    K.ref.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(json.dumps({"case": name, "k": k, "status": "kept"}))
        return
    beam = F.FlatBeam()
    u0, v0 = beam.case_state(CC.case(K.cases[name]))
    dt = F.OUTPUT_STEP / 2**k
    cpu = time.process_time()
    t, u, v, seconds = beam.release(u0, v0, F.WINDOW, dt)
    cpu = time.process_time() - cpu
    assert len(t) == round(F.WINDOW / dt) + 1 and np.isfinite(u).all()
    pick = slice(None, None, 2**k)
    np.savez_compressed(path, t=t[pick], q=u[pick] @ (beam.M @ beam.shapes), cpu_s=cpu, seconds=seconds, u0=u0, v0=v0)
    print(json.dumps({"case": name, "k": k, "status": "done", "cpu_s": cpu}))


# ---------------------------------------------------------------- M7: scoring
def metrics(q_rom, q_fe, lam, lev):
    peak = np.abs(q_fe).max(axis=0)
    rms = np.sqrt(np.mean((q_rom - q_fe)**2, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        own = 100 * rms / peak
    scaled = 100 * np.sqrt(lam) * rms / np.sqrt(2 * lev * F.E0)
    weak = np.sqrt(lam) * peak < 1e-3 * np.max(np.sqrt(lam) * peak)
    s = np.where(weak, scaled / 0.1, own / 1.0)
    S = float(np.nanmax(np.where(np.isnan(s), np.inf, s)))
    return {"own_peak_pct": own.tolist(), "energy_scaled_pct": scaled.tolist(), "weak": weak.tolist(), "s": s.tolist(), "S": S, "pass": bool(S < 1.0)}


FAILED = {"S": float("inf"), "pass": False}


def load_pred(K, arm, seed, name):
    d = np.load(K.pred / f"{arm}_s{seed}_{name}.npz")
    return (d["q"], str(d["status"]), float(d["cpu_s"])) if "q" in d.files else (None, str(d["status"]), float(d["cpu_s"]))


def phase_rms(q, q_fe):
    e, p = q[:, :3] - q_fe, np.abs(q_fe).max(axis=0)
    mid = len(e) // 2
    first = 100 * np.sqrt(np.mean(e[:mid]**2, axis=0)) / p
    second = 100 * np.sqrt(np.mean(e[mid:]**2, axis=0)) / p
    return {"0_40ms_pct": first.tolist(), "40_80ms_pct": second.tolist()}


def category(a_pass, c_pass, a_cost, c_cost):
    A, C = a_pass >= 14, c_pass >= 14
    if C and not A:
        return "C7 alone reaches 14: the decay rescues qualification"
    if A and not C:
        return "A7 alone reaches 14: the correction loses qualification; prefer A7"
    if A and C:
        cheaper, ratio = ("A7", a_cost / c_cost) if a_cost <= c_cost else ("C7", c_cost / a_cost)
        return (f"both reach 14: {cheaper} preferred on cost (ratio {ratio:.3f} <= 0.8)" if ratio <= 0.8
                else f"both reach 14: no cost preference (cost ratio {ratio:.3f} > 0.8)")
    return "neither reaches 14: neither qualifies"


def score(K):
    K.require()
    manifest = verify_seal(K)
    path = K.root / "score.json"
    assert not path.exists(), f"{path} exists"
    beam = F.FlatBeam()
    op = M.Operators(beam)
    lam = beam.lam
    r = X.load_a7(1, op).parts["ranges"]
    p4peak = np.abs(np.load(S1.OUT / "purchase" / "P4.npz")["q"][:, COLS]).max(axis=0)
    names = K.names
    levels = {n: level(K.cases[n]) for n in names}
    refs = {k: {n: np.load(K.ref / f"{n}_k{k}.npz") for n in names} for k in (3, 4, 5) if all((K.ref / f"{n}_k{k}.npz").exists() for n in names)}
    rec = {"seal": {"sealed": manifest["sealed"], "n": manifest["n"]}, "kind": K.kind, "grids_available": sorted(refs), "qualification": {}}
    for k in refs:
        for n in names:
            assert np.all(np.isfinite(refs[k][n]["q"])), f"nonfinite reference {n} k{k}"

    def qualifies(coarse, fine):
        if coarse not in refs or fine not in refs:
            return None
        res = {n: metrics(refs[coarse][n]["q"][:, COLS], refs[fine][n]["q"][:, COLS], lam, levels[n]) for n in names}
        return {"max_S": max(v["S"] for v in res.values()), "per_case_S": {n: v["S"] for n, v in res.items()},
                "qualifies": bool(all(v["S"] < 0.1 for v in res.values()))}
    q34 = qualifies(3, 4)
    rec["qualification"]["k3_vs_k4"] = q34
    if q34 and q34["qualifies"]:
        primary, other = 4, 3
    else:
        q45 = qualifies(4, 5)
        rec["qualification"]["k4_vs_k5"] = q45
        if not (q45 and q45["qualifies"]):
            rec["stop"] = "no reference pair qualifies: stop before ROM scoring"
            with path.open("x", encoding="utf-8") as f:
                json.dump(rec, f, indent=1, default=float)
            raise SystemExit(rec["stop"])
        primary, other = 5, 4
    rec["primary_grid"], rec["other_grid"] = primary, other
    q = {(a, s, n): load_pred(K, a, s, n) for a in ARMS for s in K.seeds for n in names}
    grids = {}
    for k in (primary, other):
        g = {}
        for (a, s, n), (qq, status, cpu) in q.items():
            g[(a, s, n)] = metrics(qq[:, :3], refs[k][n]["q"][:, COLS], lam, levels[n]) if qq is not None else dict(FAILED)
        grids[k] = g
    summary = {}
    for k, g in grids.items():
        out = {}
        for s in K.seeds:
            for a in ARMS:
                out[f"{a}_seed{s}_passes"] = sum(g[(a, s, n)]["pass"] for n in names)
        sa, sc = [g[("A7", 1, n)] for n in names], [g[("C7", 1, n)] for n in names]
        pa, pc = [v["pass"] for v in sa], [v["pass"] for v in sc]
        Sa, Sc = np.array([v["S"] for v in sa]), np.array([v["S"] for v in sc])
        rescues = [n for n, x, y in zip(names, pa, pc) if not x and y]
        losses = [n for n, x, y in zip(names, pa, pc) if x and not y]
        finite = np.isfinite(Sa) & np.isfinite(Sc)
        gain = (Sa - Sc)[finite]
        out.update({"rescues": rescues, "losses": losses, "joint_passes": [n for n, x, y in zip(names, pa, pc) if x and y],
                    "joint_misses": [n for n, x, y in zip(names, pa, pc) if not x and not y], "net_pass_gain": len(rescues) - len(losses),
                    "A7_misses": [n for n, x in zip(names, pa) if not x], "C7_misses": [n for n, x in zip(names, pc) if not x],
                    "margin": {"A7_S": Sa.tolist(), "C7_S": Sc.tolist(), "paired_gain_SA_minus_SC": (Sa - Sc).tolist(),
                               "n_improved": int((gain > 0).sum()), "median_paired_gain": float(np.median(gain)) if gain.size else None,
                               "worst_S_A7": float(Sa.max()), "worst_S_C7": float(Sc.max()), "n_finite_pairs": int(finite.sum())},
                    "worst_modes": {n: {a: int(np.argmax(np.where(np.isnan(np.array(g[(a, 1, n)]["s"])), np.inf, np.array(g[(a, 1, n)]["s"])))) + 1
                                        if "s" in g[(a, 1, n)] else None for a in ARMS} for n in names}})
        summary[str(k)] = out
    rec["summary_by_grid"] = summary
    rec["per_start"] = {}
    for n in names:
        e = {"level": levels[n], "scores": {str(k): {a: {kk: v for kk, v in grids[k][(a, 1, n)].items()} for a in ARMS} for k in grids},
             "extrapolation": {}, "phase_diagnostics": {}, "cpu_s_seed1": {a: q[(a, 1, n)][2] for a in ARMS}, "status_seed1": {a: q[(a, 1, n)][1] for a in ARMS}}
        for a in ARMS:
            qq = q[(a, 1, n)][0]
            if qq is not None:
                pk = np.abs(qq[:, :3]).max(axis=0)
                e["extrapolation"][a] = {"peak_over_range": (pk / r[:3]).tolist(), "peak_over_p4_peak": (pk / p4peak).tolist()}
                e["phase_diagnostics"][a] = phase_rms(qq, refs[primary][n]["q"][:, COLS])
        rec["per_start"][n] = e
    # resolution sensitivity
    sp, so = summary[str(primary)], summary[str(other)]
    lab = lambda sm, key: sorted(sm[key])
    rec["resolution_sensitivity"] = {"classification_changes": {a: sorted(set(sp[f"{a}_misses"]) ^ set(so[f"{a}_misses"])) for a in ("A7", "C7")},
        "decision_category_changes": category(sp["A7_seed1_passes"], sp["C7_seed1_passes"], 1.0, 2.0) != category(so["A7_seed1_passes"], so["C7_seed1_passes"], 1.0, 2.0)}
    # costs (section 8)
    m0 = json.loads((OUTM / "m0_record.json").read_text())
    m2 = json.loads((OUTM / "m2_record.json").read_text())
    a_j = [q[("A7", 1, n)][2] for n in names]
    c_j = [q[("C7", 1, n)][2] for n in names]
    H, P, T = m0["offline_cpu_s"], m2["purchase_cpu_s"], m2["seeds"]["1"]["cpu_s"]
    T5 = sum(v["cpu_s"] for v in m2["seeds"].values())
    CA, CC_ = H + sum(a_j), H + P + T + sum(c_j)
    prim_fe = sum(float(refs[primary][n]["cpu_s"]) for n in names)
    rec["costs_cpu_s"] = {"H": H, "P": P, "T": T, "T_all_five_seeds": T5, "sum_a_j": sum(a_j), "sum_c_j": sum(c_j), "C_A": CA, "C_C": CC_, "delta_C": P + T + sum(c_j) - sum(a_j),
                          "C_C_over_C_A": CC_ / CA, "C_C_five_seed_calibration": H + P + T5 + sum(c_j), "C_A_sunk_H": CA - H, "C_C_sunk_H": CC_ - H,
                          "direct_FE_primary_grid_16_references": prim_fe,
                          "reference_qualification_other_grids": {str(k): sum(float(refs[k][n]["cpu_s"]) for n in names) for k in refs if k != primary},
                          "seeds_2_to_5_G_predictions": sum(q[(a, s, n)][2] for a in ARMS for s in K.seeds if s != 1 for n in names),
                          "note": "references were timed with several processes sharing the machine; predictions alone on one process"}
    n_net = summary[str(primary)]["net_pass_gain"]
    rec["cost_per_net_extra_pass"] = (rec["costs_cpu_s"]["delta_C"] / n_net) if n_net > 0 else None
    rec["decision_seed1_primary_grid"] = category(sp["A7_seed1_passes"], sp["C7_seed1_passes"], CA, CC_)
    with path.open("x", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=float)
    print(json.dumps({"primary_grid": primary, "qualification_max_S": {k: v["max_S"] for k, v in rec["qualification"].items() if v},
                      "seed1_passes": {a: sp[f"{a}_seed1_passes"] for a in ARMS}, "rescues": sp["rescues"], "losses": sp["losses"],
                      "A7_misses": sp["A7_misses"], "C7_misses": sp["C7_misses"], "worst_S": [sp["margin"]["worst_S_A7"], sp["margin"]["worst_S_C7"]],
                      "median_paired_gain": sp["margin"]["median_paired_gain"], "n_improved": sp["margin"]["n_improved"],
                      "other_grid_seed1_passes": {a: so[f"{a}_seed1_passes"] for a in ARMS}, "resolution": rec["resolution_sensitivity"],
                      "costs": {k: rec["costs_cpu_s"][k] for k in ("C_A", "C_C", "delta_C", "C_C_over_C_A", "direct_FE_primary_grid_16_references")},
                      "decision": rec["decision_seed1_primary_grid"]}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "predict":
        predict(Kind("G"))
    elif cmd == "verify":
        verify_seal(Kind("G"))
        print("seal matches")
    elif cmd == "ref":
        reference(Kind("G"), *sys.argv[2:4])
    elif cmd == "score":
        score(Kind("G"))
    elif cmd == "dry":
        K = Kind("dry")
        predict(K)
        verify_seal(K)
        score(K)
    else:
        sys.exit(__doc__)
