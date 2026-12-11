"""Post-hoc mechanism controls for the M2 + mode 7 result (9 Dec 2026, defined before scoring; no FE runs).

    python diagnose_mode7_sweep.py [workers<=5]

A. Stiffness sweep: the 10-coordinate M2 + mode 7 models (seeds 1-5, results/stage3/m2_mode7/data.npz) with only the mode-7 diagonal linear
   stiffness changed so that its frequency is 1960 (exact), 2020, 2080, 2140 or 2199 Hz (M2's lowest dual frequency). Basis, fitted nonlinear
   force, damping, start states and integrator unchanged (mode 7 is an exact eigenvector, so the entry moves only its frequency).
   Releases E5, E8 (misses of M2) and E4 (pass, control).
B. Sampling control: the 9-coordinate static-only M2 refitted with 550 samples per seed (same static ranges and seeds), on E1-E16.
Per run: own-peak and energy-scaled (common-scale) errors per mode; the mode-5 error in the 900-1010 Hz band; for sweep runs, the mode-7
amplitude at the observed lines (87, 262, 437, 612, 962, 1311 Hz) and its amplification relative to static compliance,
|Q7(w)| k77 / |F7(w)| with F7 the nonlinear force on mode 7, beside the same quantities from the FE field (true lambda_7).
Output: results/diagnosis/mode7_sweep.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import rom as R
import stage0 as S0
import stage3 as S3
import stage3_m2 as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "diagnosis"
SWEEP_HZ = (1959.69, 2020.0, 2080.0, 2140.0, 2199.0)
SWEEP_CASES = ("E5", "E8", "E4")
LINES = (87.0, 262.0, 437.0, 612.0, 962.0, 1311.0)
N_CONTROL = 550
_w = {}


def line_amplitudes(x, dt):
    s = np.fft.rfft((x - x.mean()) * np.hanning(len(x)))
    f = np.fft.rfftfreq(len(x), dt)
    out = []
    for c in LINES:
        band = np.where(np.abs(f - c) <= 20)[0]
        i = band[np.argmax(np.abs(s[band]))]
        out.append(s[i])
    return np.array(out)


def band_fraction(e, dt, lo=900.0, hi=1010.0):
    s = np.abs(np.fft.rfft(e * np.hanning(len(e))))**2
    f = np.fft.rfftfreq(len(e), dt)
    return float(s[(f >= lo) & (f < hi)].sum() / s.sum())


def model(op, b, r, q, theta, f7=None):
    force = R.Polynomial(r, M.DEGREES).fit(q, theta, M.RIDGE)
    c, k = b.T @ op.C @ b, b.T @ op.K @ b
    if f7 is not None:
        k = k.copy()
        k[3, 3] = (2 * np.pi * f7)**2
    m = R.Reduced("M2", b, op.M, lambda x, v: -(c @ v) - k @ x - force(x), lambda x, v: x @ b.T)
    return m, force, k


def init():
    op = F.FlatBeam()
    _w["op"] = M.Operators(op)
    _w["m7"] = np.load(HERE / "results" / "stage3" / "m2_mode7" / "data.npz")
    st = np.load(HERE / "results" / "stage3" / "m2_static" / "data.npz")
    o = _w["op"]
    ctrl = {}
    for s in M.SEEDS:
        q = (2 * np.random.default_rng(s).random((N_CONTROL, st["basis"].shape[1])) - 1) * st["ranges"]
        kk = st["basis"].T @ o.K @ st["basis"]
        theta = np.array([st["basis"].T @ o.internal(st["basis"] @ x) for x in q]) - q @ kk
        ctrl[s] = (q, theta)
    _w["static"], _w["control"] = st, ctrl


def job(item):
    kind, seed, name, f7 = item
    op = _w["op"]
    if kind == "sweep":
        d = _w["m7"]
        m, force, k = model(op, d["basis"], d["ranges"], d[f"q_{seed}"], d[f"theta_{seed}"], f7)
    else:
        st = _w["static"]
        q, theta = _w["control"][seed]
        m, force, k = model(op, st["basis"], st["ranges"], q, theta)
    ref = np.load(S3.OUT / "reference" / f"{name}_k3.npz")["q"][:, S0.COLS]
    case = S3.case(name)
    u0, v0 = op.beam.case_state(case)
    q0, qd0 = m.initial(u0[op.free], v0[op.free])
    cpu = time.process_time()
    out = m.simulate(q0, qd0, op.beam.lam, F.WINDOW)
    row = {"kind": kind, "seed": seed, "case": name, "f7_hz": f7, "status": out["status"], "run_cpu_s": time.process_time() - cpu}
    if out["status"] != "ok":
        return row
    q3 = out["q"][:, :3]
    row["own_peak_pct"] = R.own_peak_error_pct(q3, ref).tolist()
    row["common_scale_pct"] = R.common_scale_error_pct(q3, ref, op.beam.lam, case["level"] * F.E0).tolist()
    row["mode5_band_960_fraction"] = band_fraction(q3[:, 2] - ref[:, 2], F.OUTPUT_STEP)
    if kind == "sweep":
        x7 = out["q"][::4, 3]
        f_nl = np.array([force(x)[3] for x in out["q"][::4]])
        qa, fa = line_amplitudes(x7, 4 * F.OUTPUT_STEP), line_amplitudes(f_nl, 4 * F.OUTPUT_STEP)
        row["mode7_line_amp"] = np.abs(qa).tolist()
        row["mode7_amplification"] = (np.abs(qa) * k[3, 3] / np.abs(fa)).tolist()
    return row


def fe_mode7(op, b, name):
    """Mode-7 line amplitudes and amplification from the FE field (every 4th output step)."""
    u = np.load(S3.OUT / "reference" / f"{name}_k3.npz")["u"][:, op.free]
    p7 = b[:, 3]
    lam7 = float(p7 @ op.K @ p7)
    q7 = u @ (op.M @ p7)
    f7 = np.array([p7 @ op.internal(x) for x in u]) - lam7 * q7
    qa, fa = line_amplitudes(q7, 4 * F.OUTPUT_STEP), line_amplitudes(f7, 4 * F.OUTPUT_STEP)
    return {"line_amp": np.abs(qa).tolist(), "amplification": (np.abs(qa) * lam7 / np.abs(fa)).tolist(),
            "theory_undamped_1960": (1 / np.abs(1 - (np.array(LINES) / 1959.69)**2)).tolist()}


def main():
    workers = min(int(sys.argv[1]) if len(sys.argv) > 1 else 5, 5)
    begun = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    items = [("sweep", s, n, f) for f in SWEEP_HZ for s in M.SEEDS for n in SWEEP_CASES]
    items += [("control", s, n, None) for s in M.SEEDS for n in S3.EVALUATION]
    rows = []
    with Pool(workers, initializer=init) as pool:
        for i, row in enumerate(pool.imap_unordered(job, items), 1):
            rows.append(row)
            if i % 10 == 0:
                print(f"[{i}/{len(items)}] {time.time() - begun:.0f} s", flush=True)
    op = M.Operators(F.FlatBeam())
    b = np.load(HERE / "results" / "stage3" / "m2_mode7" / "data.npz")["basis"]
    fe = {n: fe_mode7(op, b, n) for n in SWEEP_CASES}
    sweep = {}
    for n in SWEEP_CASES:
        for f in SWEEP_HZ:
            rs = [r for r in rows if r["kind"] == "sweep" and r["case"] == n and r["f7_hz"] == f and r["status"] == "ok"]
            sweep.setdefault(n, {})[f"{f:.0f}"] = {
                "own_peak_median": np.median([r["own_peak_pct"] for r in rs], axis=0).tolist(),
                "common_scale_median": np.median([r["common_scale_pct"] for r in rs], axis=0).tolist(),
                "mode5_band_960_fraction_median": float(np.median([r["mode5_band_960_fraction"] for r in rs])),
                "mode7_line_amp_median": np.median([r["mode7_line_amp"] for r in rs], axis=0).tolist(),
                "mode7_amplification_median": np.median([r["mode7_amplification"] for r in rs], axis=0).tolist(),
                "ok_runs": len(rs)}
    control = {}
    for n in S3.EVALUATION:
        rs = [r for r in rows if r["kind"] == "control" and r["case"] == n]
        ok = [r["own_peak_pct"] for r in rs if r["status"] == "ok"]
        control[n] = {"own_peak_median": np.median(ok, axis=0).tolist() if len(ok) == len(rs) else None,
                      "below_1pct_seeds": sum(max(e) < M.TOL for e in ok), "failures": len(rs) - len(ok)}
    record = {"definition": __doc__, "lines_hz": LINES, "sweep": sweep, "fe_mode7": fe, "control_550": control,
              "control_550_releases_median_below_1pct": sum(v["own_peak_median"] is not None and max(v["own_peak_median"]) < M.TOL
                                                            for v in control.values()), "rows": rows}
    (OUT / "mode7_sweep.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for n in SWEEP_CASES:
        print(n, "FE amplification at lines", np.round(fe[n]["amplification"], 2), "theory(1960)", np.round(fe[n]["theory_undamped_1960"], 2))
        for f, v in sweep[n].items():
            print(f"  f7 {f}: own-peak {np.round(v['own_peak_median'], 3)} common {np.round(v['common_scale_median'], 4)} "
                  f"band960 {v['mode5_band_960_fraction_median']:.2f} amp {np.round(v['mode7_amplification_median'], 2)} ok {v['ok_runs']}")
    print("control 550:", record["control_550_releases_median_below_1pct"], "/16;",
          {n: (None if v["own_peak_median"] is None else round(max(v["own_peak_median"]), 3)) for n, v in control.items()})
    print(f"done in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
