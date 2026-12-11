"""Stage 1 of protocol.md (development only; rules in stage1_rules.md).

Usage (from this folder):
    python stage1.py h1             # paired S0 versus S0 + I on T1-T6 (static solves only; no full-order time integration)
    python stage1.py buy P1 P2      # purchase development releases (80 ms, 1.953 us; at most 5 processes)
    python stage1.py dtest P1 [P2 ...] [--ridge R]  # S0 + I corrected by the discrepancy fitted on the purchases; scored on T1-T6 (with coverage guard)
    python stage1.py mode7          # mode-7 check on saved reference fields

Results: results/stage1/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import freeze_protocol
import rom as R
import stage0 as S0

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "stage1"
H1_RELEASES = ("T1", "T2", "T3", "T4", "T5b", "T6")      # stage1_rules.md
REPORTED = ("T5a",)
ENERGY = 1.5 * F.E0
N_STATIC, SEED = 30, 1


def run(beam, model, case):
    u0, v0 = beam.case_state(S0.CASES[case])
    q0, qd0 = model.initial(u0[beam.free], v0[beam.free])
    cpu = time.process_time()
    out = model.simulate(q0, qd0, beam.lam, F.WINDOW)
    out["cpu_s"] = time.process_time() - cpu
    return out


def measures(out, reference):
    if out["status"] != "ok":
        return {"status": out["status"], "cpu_s": out["cpu_s"]}
    freq = R.frequency_error_pct(out["q"], reference)
    valid = [abs(f) for f in freq if f is not None]
    return {"status": "ok", "cpu_s": out["cpu_s"], "own_pct": R.own_peak_error_pct(out["q"], reference).tolist(),
            "frequency_pct": freq, "mean_abs_frequency_pct": float(np.mean(valid)),
            "envelope_pct": R.envelope_error_pct(out["q"], reference)}


def h1():
    freeze_protocol.require()
    beam = F.FlatBeam()
    cpu = time.process_time()
    data = R.condensation_samples(beam, N_STATIC, SEED, ENERGY)
    static_cpu = time.process_time() - cpu
    cpu = time.process_time()
    rom = R.Condensation(beam, data, ENERGY)
    fit_cpu = time.process_time() - cpu
    linear = R.Condensation(beam, data, ENERGY, linear_map=True)

    # check 1: a strictly linear map reproduces S0 to round-off
    a = run(beam, rom.model(False), "T1")
    b = run(beam, linear.model(True), "T1")
    linear_check = float(np.abs(a["q"] - b["q"]).max() / np.abs(a["q"]).max())

    rows = {}
    for case in H1_RELEASES + REPORTED:
        reference = S0.reference_for_scoring(case) if case != "T6" else np.load(S0.OUT / "reference" / "T6_k3.npz")["q"][:, S0.COLS]
        rom.min_mass_eigenvalue = np.inf
        rows[case] = {"S0": measures(run(beam, rom.model(False), case), reference),
                      "S0+I": measures(run(beam, rom.model(True), case), reference),
                      "min_mass_eigenvalue": rom.min_mass_eigenvalue}
    counted = [c for c in H1_RELEASES if rows[c]["S0"]["status"] == "ok" and rows[c]["S0+I"]["status"] == "ok"]
    improved = [c for c in counted if rows[c]["S0+I"]["mean_abs_frequency_pct"] < rows[c]["S0"]["mean_abs_frequency_pct"]]
    mass_ok = all(rows[c]["min_mass_eigenvalue"] >= 1 - 1e-9 for c in rows)
    result = {"static_solves": N_STATIC, "seed": SEED, "static_cpu_s": static_cpu, "fit_cpu_s": fit_cpu,
              "linear_map_check_relative_difference": linear_check, "mass_positive_definite": mass_ok,
              "h1_releases": list(H1_RELEASES), "improved": improved, "h1_holds": len(improved) >= 4 and linear_check < 1e-8 and mass_ok,
              "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "h1.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    print(f"static solves {N_STATIC} ({static_cpu:.1f} s CPU), fit {fit_cpu:.2f} s; linear-map check {linear_check:.1e}; "
          f"J'MJ min eigenvalue >= 1: {mass_ok}")
    print("release | arm   | mean |freq err| % | freq err % (m1, m3, m5)       | own-peak % (m1, m3, m5)    | envelope % (m1, m3, m5)   | CPU s")
    for case, row in rows.items():
        for arm in ("S0", "S0+I"):
            m = row[arm]
            if m["status"] != "ok":
                print(f"{case:7s} | {arm:5s} | {m['status']}")
                continue
            fr = [None if f is None else round(f, 4) for f in m["frequency_pct"]]
            print(f"{case:7s} | {arm:5s} | {m['mean_abs_frequency_pct']:.4f}            | {str(fr):29s} | "
                  f"{str(np.round(m['own_pct'], 3).tolist()):26s} | {str(np.round(m['envelope_pct'], 3).tolist()):25s} | {m['cpu_s']:.1f}")
        print(f"        | min eigenvalue of J'MJ {row['min_mass_eigenvalue']:.6f}")
    print(f"H1: S0 + I lower on {len(improved)} of {len(H1_RELEASES)} counted releases {improved} -> {'holds' if result['h1_holds'] else 'does not hold'}")




# ---------------------------------------------------------------- D: purchases and the discrepancy test
PURCHASES = {   # stage1_rules.md (shares of modes 1, 3, 5; signs of modes 1, 3; mode 5 positive; level in E0)
    "P1": ((0.85, 0.15, 0.0), (1, 1), 1.0), "P2": ((0.55, 0.45, 0.0), (-1, 1), 1.0), "P3": ((0.35, 0.65, 0.0), (1, -1), 1.0),
    "P4": ((0.65, 0.25, 0.10), (1, 1), 1.0), "P5": ((0.45, 0.35, 0.20), (-1, -1), 1.0), "P6": ((0.55, 0.15, 0.30), (1, -1), 1.25),
    "P7": ((0.85, 0.15, 0.0), (-1, -1), 1.25), "P8": ((0.55, 0.45, 0.0), (1, 1), 0.75), "P9": ((0.35, 0.65, 0.0), (-1, 1), 1.25),
    "P10": ((0.65, 0.25, 0.10), (1, -1), 0.75), "P11": ((0.45, 0.35, 0.20), (-1, 1), 1.25), "P12": ((0.55, 0.15, 0.30), (1, 1), 0.75),
}
FIRST_RIDGE, RIDGES = 1e-8, (0.0, 1e-12, 1e-10, 1e-8, 1e-6)


def buy_one(name):
    path = OUT / "purchase" / f"{name}.npz"
    if path.exists():
        return name, "kept", 0.0
    shares, signs, level = PURCHASES[name]
    beam = F.FlatBeam()
    u0, v0 = beam.case_state({"shares": shares, "signs": (signs[0], signs[1], 1), "level": level})
    cpu = time.process_time()
    t, u, v, seconds = beam.release(u0, v0, F.WINDOW, F.OUTPUT_STEP / 8)
    cpu = time.process_time() - cpu
    assert len(t) == round(F.WINDOW / (F.OUTPUT_STEP / 8)) + 1 and np.isfinite(u).all()
    u, v = u[::8], v[::8]
    projector = beam.M @ beam.shapes
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=t[::8], q=u @ projector, qdot=v @ projector, u=u[::4], seconds=seconds, cpu_s=cpu)
    return name, "bought", cpu


def buy(names, workers=5):
    from multiprocessing import Pool
    freeze_protocol.require()
    with Pool(min(len(names), int(workers), 5)) as pool:
        for name, status, cpu in pool.imap_unordered(buy_one, names):
            print(name, status, f"{cpu:.0f} s CPU", flush=True)


def purchased(name, beam):
    with np.load(OUT / "purchase" / f"{name}.npz") as d:
        return {"q": d["q"][:, S0.COLS], "qdot": d["qdot"][:, S0.COLS], "u": d["u"][:, beam.free], "cpu_s": float(d["cpu_s"])}


def signed_reach(states, data):
    """Per coordinate: rollout 95th / 5th percentile over the purchased maximum / minimum (stage1_rules.md addendum)."""
    p95, p5 = np.percentile(states, 95, axis=0), np.percentile(states, 5, axis=0)
    top, bottom = data.max(axis=0), data.min(axis=0)
    reach = np.zeros(states.shape[1])
    for c in range(states.shape[1]):
        parts = []
        if p95[c] > 0:
            parts.append(p95[c] / top[c] if top[c] > 0 else np.inf)
        if p5[c] < 0:
            parts.append(p5[c] / bottom[c] if bottom[c] < 0 else np.inf)
        reach[c] = max(parts) if parts else 0.0
    return reach


def dtest(names, ridge_override=None):
    """S0 + I (30 static solves) corrected by a discrepancy fitted on the purchased releases `names`; scored on T1-T6 and T5a."""
    freeze_protocol.require()
    beam = F.FlatBeam()
    cpu = time.process_time()
    rom = R.Condensation(beam, R.condensation_samples(beam, N_STATIC, SEED, ENERGY), ENERGY)
    base = rom.model(True)
    static_cpu = time.process_time() - cpu
    releases = [purchased(n, beam) for n in names]
    cpu = time.process_time()
    groups = [R.discrepancy_samples([r], base.acceleration) for r in releases]
    if ridge_override is not None:
        ridge, ridge_scores = ridge_override, None
    elif len(groups) == 1:
        ridge, ridge_scores = FIRST_RIDGE, None
    else:
        ridge, ridge_scores = R.loro_ridge(groups, RIDGES)
    x, target = np.vstack([g[0] for g in groups]), np.vstack([g[1] for g in groups])
    correction = R.fit_discrepancy(x, target, ridge)
    fit_cpu = time.process_time() - cpu
    model = R.corrected_model(base, correction, "S0+I+D")
    rows, run_cpu = {}, 0.0
    for case in H1_RELEASES + REPORTED:
        ref = np.load(S0.OUT / "reference" / f"{case}_k3.npz")["q"][:, S0.COLS]
        base_run = run(beam, base, case)
        before = measures(base_run, ref)
        after = measures(run(beam, model, case), ref)
        run_cpu += after["cpu_s"] + before["cpu_s"]
        reach = signed_reach(np.hstack([base_run["q"], base_run["v"]])[::4], x) if base_run["status"] == "ok" else np.full(6, np.inf)
        covered = bool(np.all(reach <= 1.1))
        rows[case] = {"S0+I": before, "S0+I+D": after, "reach": reach.tolist(), "covered": covered,
                      "guarded": after if covered else before}
    fe_cpu = sum(r["cpu_s"] for r in releases)
    total = static_cpu + fe_cpu + fit_cpu + run_cpu
    meet = {arm: sorted(c for c in rows if rows[c][arm]["status"] == "ok" and max(rows[c][arm]["own_pct"]) < 1.0) for arm in ("S0+I", "S0+I+D", "guarded")}
    result = {"purchases": list(names), "ridge": ridge, "ridge_scores": ridge_scores, "relative_fit_residual":
              float(np.mean((correction(x) - target)**2) / np.mean(target**2)),
              "cpu_s": {"static": static_cpu, "fe_releases": fe_cpu, "fit": fit_cpu, "reduced_runs": run_cpu, "total": total},
              "releases_meeting_1pct": meet, "rows": rows}
    tag = "_".join(names) + ("" if ridge_override is None else f"_ridge{ridge_override:g}")
    (OUT / f"dtest_{tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"purchases {names}; ridge {ridge}; fit residual {result['relative_fit_residual']:.3f} of the target variance; "
          f"CPU: static {static_cpu:.0f} s, FE {fe_cpu:.0f} s, fit {fit_cpu:.0f} s, runs {run_cpu:.0f} s, total {total / 3600:.3f} h")
    for case, row in rows.items():
        for arm in ("S0+I", "S0+I+D"):
            m = row[arm]
            if m["status"] != "ok":
                print(f"{case:4s} {arm:7s} {m['status']}")
                continue
            print(f"{case:4s} {arm:7s} own-peak {np.round(m['own_pct'], 3).tolist()}  envelope {np.round(m['envelope_pct'], 3).tolist()}  "
                  f"freq {[None if f is None else round(f, 4) for f in m['frequency_pct']]}")
        print(f"     guard: reach {np.round(row['reach'], 2).tolist()} -> {'covered (use D)' if row['covered'] else 'NOT covered (fall back to S0+I)'}")
    print("releases meeting 1% on all modes:", meet)


def mode7():
    """Mode-7 check on saved reference fields (every 4th output step): frequency, spectrum of the mode-7 coordinate near 2 f3 + f5, against
    the static-condensation prediction (fitted map evaluated on the FE modal coordinates)."""
    beam = F.FlatBeam()
    freqs, shapes = beam.system.solve_modal(n_modes=10)
    shapes = np.asarray(shapes)[:, :10]
    transverse = shapes[1::3, :]
    parity = np.sum(transverse * transverse[::-1], axis=0) / np.sum(transverse**2, axis=0)
    bending = [k for k in range(10) if abs(parity[k]) > 0.9]
    print("first 10 modes (Hz, parity):", [(round(float(f), 1), round(float(p), 2)) for f, p in zip(freqs[:10], parity)])
    sym = [k for k in range(10) if parity[k] > 0.9]
    k7 = sym[3]                                                                  # symmetric bending modes 1, 3, 5, 7
    phi7 = shapes[:, k7] / np.sqrt(shapes[:, k7] @ beam.M @ shapes[:, k7])
    f1, f3, f5, f7 = float(freqs[sym[0]]), float(freqs[sym[1]]), float(freqs[sym[2]]), float(freqs[k7])
    print(f"symmetric modes: f1 {f1:.1f}, f3 {f3:.1f}, f5 {f5:.1f}, f7 {f7:.1f} Hz; 2 f3 + f5 = {2 * f3 + f5:.1f} Hz; 3 f3 = {3 * f3:.1f}; "
          f"f1 + f3 + f5 = {f1 + f3 + f5:.1f}")
    rom = R.Condensation(beam, R.condensation_samples(beam, N_STATIC, SEED, ENERGY), ENERGY)
    dt = 4 * F.OUTPUT_STEP
    rows = {}
    for case in ("T1", "T2", "T5b", "T6"):
        with np.load(S0.OUT / "reference" / f"{case}_k3.npz") as d:
            u, q = d["u"], d["q"][::4][:, S0.COLS]
        q7_fe = u @ (beam.M @ phi7)
        q7_static = np.array([rom.map(qi) for qi in q]) @ (beam.M[np.ix_(beam.free, beam.free)] @ phi7[beam.free])
        n = len(q7_fe)
        window = np.hanning(n)
        freq_axis = np.fft.rfftfreq(n, dt)
        a_fe, a_st = np.abs(np.fft.rfft(q7_fe * window)), np.abs(np.fft.rfft(q7_static * window))
        band = (freq_axis > 0.85 * f7) & (freq_axis < 1.15 * f7)
        peak = freq_axis[band][np.argmax(a_fe[band])]
        rows[case] = {"rms_fe": float(np.sqrt(np.mean(q7_fe**2))), "rms_static": float(np.sqrt(np.mean(q7_static**2))),
                      "rms_difference": float(np.sqrt(np.mean((q7_fe - q7_static)**2))),
                      "band_energy_fe": float(np.sum(a_fe[band]**2)), "band_energy_static": float(np.sum(a_st[band]**2)),
                      "band_peak_hz": float(peak)}
        r = rows[case]
        print(f"{case}: mode-7 RMS FE {r['rms_fe']:.3e}, static map {r['rms_static']:.3e}, difference {r['rms_difference']:.3e}; "
              f"spectral energy within 15% of f7: FE / static = {r['band_energy_fe'] / max(r['band_energy_static'], 1e-300):.1f}, FE peak at {peak:.0f} Hz")
    (OUT / "mode7.json").write_text(json.dumps({"f": [f1, f3, f5, f7], "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "buy":
        buy(sys.argv[2:])
    elif sys.argv[1] == "dtest":
        args = sys.argv[2:]
        ridge = float(args[args.index("--ridge") + 1]) if "--ridge" in args else None
        dtest([a for i, a in enumerate(args) if a != "--ridge" and (i == 0 or args[i - 1] != "--ridge")], ridge)
    elif sys.argv[1] == "mode7":
        mode7()
    else:
        {"h1": h1}[sys.argv[1]]()
