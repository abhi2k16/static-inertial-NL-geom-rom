"""Tolerance robustness of the static dual construction (9 Dec 2026, defined before running).

    python robustness_duals.py [workers<=5]

Amended before any result (the solver stalls at an absolute residual of about 3.5e-8, so its tol cannot be tightened): the original
solves (tol 1e-6) are polished by full-tangent Newton iterations to relative residual targets 1e-9 and 1e-12 (or the achievable floor).
For the original and the two polished levels: rebuild all 9 dual candidates (same loads, mesh, amplitudes),
record the achieved equilibrium residuals ||f_int(u) - F|| / ||F|| and the relative singular values; build the nested bases from the
rebuilt candidates (6 duals = top two per set, then the third per set in score order, residual mass norm > 1e-3).
Primary checks: (1) mass-weighted angle (sign ignored) between each tolerance's 7th direction and the original's, after projecting both
out of the original 6-dual span, and the principal angles of the added 2-D subspace (7th + 8th); (2) the static validation of
stage3_m2_duals.py (20 held-out states, seed 2; seeds 1-5; 10% rule) rerun per tolerance: does it choose 7 duals and keep the strain gain?
Secondary: E5 and E8 transient errors (seeds 1-5) of the chosen basis per tolerance. Output: results/diagnosis/robustness_duals.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import stage1 as S1
import stage3 as S3
import stage3_m2 as M
import stage3_m2_duals as D

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "diagnosis"
# Amended again before any result: polishing cannot lower the residual (double-precision floor, relative residual up to 1.7e-5), so the
# check perturbs the converged solutions at roundoff level instead: original (10 load steps), Newton-polished, 5 and 20 load steps.
TOLS = ("original", "polished", "steps5", "steps20")
_w = {}


def candidates(op, tol):
    phi = op.phi
    alphas = [a * F.THICK / np.abs(phi[:, 0]).max() for a in M.AMPLITUDES]
    out, residuals = [], []
    for j in range(3):
        shape = op.K @ (0.5 * (phi[:, 0] + phi[:, j]))
        cols = []
        for a in alphas:
            load = a * shape
            u = op.beam.static_load(load, n_steps={"steps5": 5, "steps20": 20}.get(tol, 10))
            if tol == "polished":
                for _ in range(5):
                    r = op.internal(u) - load
                    full = np.zeros(op.beam.n_dof)
                    full[op.free] = u
                    u = u - np.linalg.solve(op.beam.tangent(full)[np.ix_(op.free, op.free)], r)
            residuals.append(float(np.linalg.norm(op.internal(u) - load) / np.linalg.norm(load)))
            cols.append(u)
        x = np.column_stack(cols)
        x = x - phi @ (phi.T @ op.M @ x)
        u_, s, _ = np.linalg.svd(x, full_matrices=False)
        for k in range(len(s)):
            psi = u_[:, k]
            beta = (psi @ x) / (psi @ psi)
            out.append({"set": j, "rank": k, "psi": psi, "score": float(psi @ op.K @ psi) * float(np.sum(beta**2)), "sigma_rel": float(s[k] / s[0])})
    return out, residuals


def orthonormal(op, vecs, against):
    b = against
    for v in vecs:
        r = v - b @ (b.T @ op.M @ v)
        n = np.sqrt(r @ op.M @ r)
        if n / np.sqrt(v @ op.M @ v) > D.KEEP_TOL:
            b = np.column_stack([b, r / n])
    return b


def bases_for(op, cands):
    top = sorted([c for c in cands if c["rank"] < 2], key=lambda c: -c["score"])
    base = orthonormal(op, [c["psi"] for c in top], op.phi)
    assert base.shape[1] == 9, base.shape
    return D.nested(op, base, cands)


def angles(op, ref6, a, b):
    """Mass-weighted principal angles (degrees) between span(a) and span(b), both projected out of span(ref6)."""
    def clean(x):
        x = x - ref6 @ (ref6.T @ op.M @ x)
        g = x.T @ op.M @ x
        w, v = np.linalg.eigh(0.5 * (g + g.T))
        return x @ (v / np.sqrt(w))
    qa, qb = clean(a), clean(b)
    s = np.linalg.svd(qa.T @ op.M @ qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1))).tolist()


def init():
    _w["op"] = M.Operators(F.FlatBeam())
    _w["sets"] = dict(np.load(OUT / "robustness_bases.npz"))


def job(item):
    tol, n, seed, name = item
    op = _w["op"]
    b, r = _w["sets"][f"b_{tol}_{n}"], _w["sets"][f"r_{tol}_{n}"]
    m, _, _, _, _ = D.fit(op, b, r, seed)
    ref = np.load(S3.OUT / "reference" / f"{name}_k3.npz")["q"][:, M.S0.COLS]
    u0, v0 = op.beam.case_state(S3.case(name))
    q0, qd0 = m.initial(u0[op.free], v0[op.free])
    out = m.simulate(q0, qd0, op.beam.lam, F.WINDOW)
    return {"tol": tol, "duals": n, "seed": seed, "case": name, "status": out["status"],
            "own_peak_pct": D.R.own_peak_error_pct(out["q"][:, :3], ref).tolist() if out["status"] == "ok" else None}


def main():
    workers = min(int(sys.argv[1]) if len(sys.argv) > 1 else 5, 5)
    begun = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    op = M.Operators(F.FlatBeam())
    saved = np.load(HERE / "results" / "stage3" / "m2_static" / "data.npz")["basis"]
    record, store, built = {"tolerances": TOLS}, {}, {}
    for tol in TOLS:
        cands, res = candidates(op, tol)
        bases, log = bases_for(op, cands)
        built[tol] = bases
        record[f"{tol}"] = {"residual_max": max(res), "residual_median": float(np.median(res)),
                                "sigma_rel": [[c["set"], c["rank"], c["sigma_rel"]] for c in cands], "extras": log,
                                "six_dual_span_vs_saved_deg": angles(op, op.phi, bases[6][:, 3:], saved[:, 3:])}
        print(f"tol {tol}: residual max {max(res):.1e}, third sigma_rel",
              [f"{c['sigma_rel']:.1e}" for c in cands if c["rank"] == 2], "| sizes", sorted(bases), flush=True)
    ref6 = saved
    orig = built[TOLS[0]]
    for tol in TOLS[1:]:
        b = built[tol]
        entry = record[f"{tol}"]
        if 7 in b and 7 in orig:
            entry["angle_7th_deg"] = angles(op, ref6, orig[7][:, 9:10], b[7][:, 9:10])
        if 8 in b and 8 in orig:
            entry["principal_angles_added_2d_deg"] = angles(op, ref6, orig[8][:, 9:11], b[8][:, 9:11])
        print(f"tol {tol}: 7th-direction angle {entry.get('angle_7th_deg')}, added-2D principal angles {entry.get('principal_angles_added_2d_deg')}", flush=True)
    chosen = {}
    for tol in TOLS:
        rs = {n: D.ranges(op, b) for n, b in built[tol].items()}
        table, ch, _ = D.validate(op, built[tol], rs)
        chosen[tol] = ch
        record[f"{tol}"]["validation"] = table
        record[f"{tol}"]["chosen_duals"] = ch
        for n, b in built[tol].items():
            store[f"b_{tol}_{n}"], store[f"r_{tol}_{n}"] = b, rs[n]
        print(f"tol {tol}: validation", {n: round(v["metric"], 5) for n, v in table.items()},
              "bending", {n: f"{v['median_axial_transverse_membrane_bending'][3]:.1e}" for n, v in table.items()}, "-> chosen", ch, flush=True)
    np.savez(OUT / "robustness_bases.npz", **store)
    items = [(tol, chosen[tol], s, e) for tol in TOLS for s in M.SEEDS for e in ("E5", "E8")]
    with Pool(workers, initializer=init) as pool:
        rows = pool.map(job, items)
    for tol in TOLS:
        rr = [r for r in rows if r["tol"] == tol]
        record[f"{tol}"]["E5_E8"] = {e: {"median": np.median([r["own_peak_pct"] for r in rr if r["case"] == e and r["own_peak_pct"]], axis=0).tolist(),
                                             "failures": sum(r["own_peak_pct"] is None for r in rr if r["case"] == e)} for e in ("E5", "E8")}
        print(f"tol {tol} ({chosen[tol]} duals):", {e: np.round(v["median"], 3).tolist() for e, v in record[f"{tol}"]["E5_E8"].items()})
    record["rows"] = rows
    (OUT / "robustness_duals.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"done in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
