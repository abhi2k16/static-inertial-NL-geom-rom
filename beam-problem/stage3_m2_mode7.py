"""Post-hoc controlled basis comparison (9 Dec 2026, defined before scoring): static-only M2 plus the exact mode 7.

    python stage3_m2_mode7.py [workers<=5]

Motivation (diagnose_e5_e8.py): the E5/E8 mode-5 misses sit at 2f3+f1 ~ 960 Hz; the M2 force fit is exact to 0.03% and the field lies in the
M2 span, but M2's lowest dual frequency is 2199 Hz against the true mode 7 at 1960 Hz (near 2f3+f5).
Basis: modes 1, 3, 5, 7 (M-orthonormal) and the six static-only M2 dual modes made M-orthogonal to mode 7 and re-orthonormalized (10 coords).
Everything else as static-only M2 small: ranges by the static rule (modes 1, 3, 5 from the S0 envelope; mode 7 and duals 1.2 x the largest
content of the 30 S0 condensed states), 2 x terms samples, seeds 1-5, degrees 2-3, ridge 1e-8. Scored on E1-E16 against the Stage 3
references, beside static-only M2. Success: E5 and E8 below 1% and the other 14 kept below 1%, no failures. Output results/stage3/m2_mode7.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import rom as R
import stage1 as S1
import stage3 as S3
import stage3_m2 as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "stage3" / "m2_mode7"
_w = {}


def mode7(beam):
    f, shapes = beam.system.solve_modal(n_modes=7)
    v = np.asarray(shapes)[:, 6].copy()
    v /= np.sqrt(v @ beam.M @ v)
    return float(f[6]), v[beam.free]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    op = M.Operators(F.FlatBeam())
    cpu = time.process_time()
    old = np.load(HERE / "results" / "stage3" / "m2_static" / "data.npz")
    f7, p7 = mode7(op.beam)
    duals = old["basis"][:, 3:]
    duals = duals - np.outer(p7, p7 @ op.M @ duals)
    g = duals.T @ op.M @ duals
    lam, w = np.linalg.eigh(0.5 * (g + g.T))
    duals = duals @ (w / np.sqrt(lam))
    b = np.column_stack([old["basis"][:, :3], p7, duals])
    assert np.allclose(b.T @ op.M @ b, np.eye(10), atol=1e-8)
    data = R.condensation_samples(op.beam, S1.N_STATIC, S1.SEED, S1.ENERGY)
    r = np.r_[M.FACTOR * np.sqrt(2 * S1.ENERGY / op.beam.lam), M.FACTOR * np.abs(data["u"] @ (op.M @ b)).max(axis=0)[3:]]
    basis_cpu = time.process_time() - cpu
    k = b.T @ op.K @ b
    info = {"mode7_hz": f7, "lowest_extra_frequency_hz": float(np.sqrt(np.linalg.eigvalsh(k[3:, 3:]).min()) / (2 * np.pi)),
            "duals_kept_eigs": lam.tolist(), "basis_cpu_s": basis_cpu, "static_solves": 9 + S1.N_STATIC}
    store = {"basis": b, "ranges": r}
    for s in M.SEEDS:
        q, theta, c = M.samples(op, b, r, "small", s)
        store[f"q_{s}"], store[f"theta_{s}"] = q, theta
        info[f"samples_{s}"] = {"n": len(q), "cpu_s": c}
    np.savez(OUT / "data.npz", **store)
    return info


def init():
    op = M.Operators(F.FlatBeam())
    d = np.load(OUT / "data.npz")
    _w.update(op=op, models={s: M.model(op, d["basis"], d["ranges"], d[f"q_{s}"], d[f"theta_{s}"]) for s in M.SEEDS})


def job(item):
    seed, name = item
    op, (m, fit_cpu) = _w["op"], _w["models"][seed]
    ref = np.load(S3.OUT / "reference" / f"{name}_k3.npz")["q"][:, M.S0.COLS]
    u0, v0 = op.beam.case_state(S3.case(name))
    q0, qd0 = m.initial(u0[op.free], v0[op.free])
    cpu = time.process_time()
    out = m.simulate(q0, qd0, op.beam.lam, F.WINDOW)
    return {"seed": seed, "case": name, "status": out["status"], "run_cpu_s": time.process_time() - cpu, "fit_cpu_s": fit_cpu,
            "errors": R.own_peak_error_pct(out["q"][:, :3], ref).tolist() if out["status"] == "ok" else None}


def main():
    workers = min(int(sys.argv[1]) if len(sys.argv) > 1 else 5, 5)
    begun = time.time()
    info = build()
    print("basis", json.dumps({k: v for k, v in info.items() if not k.startswith("samples")}), flush=True)
    names = tuple(S3.EVALUATION)
    items = [(s, n) for s in M.SEEDS for n in names]
    rows = []
    with Pool(workers, initializer=init) as pool:
        for i, row in enumerate(pool.imap_unordered(job, items), 1):
            rows.append(row)
            if i % 10 == 0:
                print(f"[{i}/{len(items)}] {time.time() - begun:.0f} s", flush=True)
    alone = [r for r in json.loads((HERE / "results" / "stage3" / "m2_static.json").read_text(encoding="utf-8"))["rows"] if r["budget"] == "small"]
    table = {}
    for n in names:
        h = [r for r in rows if r["case"] == n]
        ok = [r["errors"] for r in h if r["errors"] is not None]
        table[n] = {"median": np.median(ok, axis=0).tolist() if len(ok) == len(h) else None,
                    "m2_median": np.median([r["errors"] for r in alone if r["case"] == n], axis=0).tolist(),
                    "below_1pct_seeds": sum(max(e) < M.TOL for e in ok), "failures": [r["seed"] for r in h if r["errors"] is None],
                    "run_cpu_s_median": float(np.median([r["run_cpu_s"] for r in h]))}
    by_seed = {s: sum(max(r["errors"]) < M.TOL for r in rows if r["seed"] == s and r["errors"] is not None) for s in M.SEEDS}
    build_cpu = info["basis_cpu_s"] + float(np.median([info[f"samples_{s}"]["cpu_s"] for s in M.SEEDS]))
    record = {"basis": info, "table": table, "rows": rows, "below_1pct_by_seed": by_seed,
              "cost_h": {"build_excl_dual_solves": build_cpu / 3600, "prediction_runs": sum(v["run_cpu_s_median"] for v in table.values()) / 3600},
              "success": all(v == len(names) for v in by_seed.values()) and not any(v["failures"] for v in table.values())}
    (HERE / "results" / "stage3" / "m2_mode7.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for n, v in table.items():
        print(n, "M2+mode7", None if v["median"] is None else [round(x, 3) for x in v["median"]], "M2", [round(x, 3) for x in v["m2_median"]],
              "seeds<1%", v["below_1pct_seeds"], "fail", v["failures"])
    print(json.dumps({k: record[k] for k in ("below_1pct_by_seed", "cost_h", "success")}, indent=1))
    print(f"done in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
