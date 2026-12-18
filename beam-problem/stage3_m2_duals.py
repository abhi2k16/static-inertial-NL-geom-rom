"""Static-only development test (9 Dec 2026, defined before scoring): does a larger static dual budget recover the missing direction?

    python stage3_m2_duals.py [workers<=5]

1. Candidates: the dual-mode construction of rom_engine (Kim et al. 2013 style; dominant mode 1; amplitudes 0.1/0.5/1.0 x thickness;
   loads alpha K (phi_1 + phi_j)/2 for j = modes 1, 3, 5; responses made M-orthogonal to the modes; SVD per load set), reimplemented here
   so that the third singular vector of each set is available (3 per set instead of 2). Nested bases: the static-only M2 basis (6 duals)
   plus the extra candidates in descending energy score, each M-orthogonalized against the current basis (kept if its residual mass norm
   exceeds 1e-3) -> 7, 8, 9 duals where supported. No mode-7 or dynamic information is used.
2. Ranges of new coordinates by the static rule (1.2 x largest content of the 30 S0 condensed states, seed 1); samples 2 x terms per seed,
   seeds 1-5; cubic force, ridge 1e-8 (as static-only M2).
3. Static validation (chooses the budget; fixed before transient scoring): 20 held-out condensed static states (seed 2: bending
   coordinates prescribed, rest relaxed, same energy envelope). For each basis and seed, the reduced static state (bending prescribed,
   duals from the fitted model's dual equilibrium, Newton from zero) is compared with the FE state: relative RMS error of the axial and of
   the transverse displacement field and max-norm relative error of element membrane strain and surface bending strain. Metric = median
   over states and seeds of the largest of the four. Rule: start at 6 duals; add the next while it lowers the metric by at least 10%.
4. Transient scoring of all sizes on E1-E16 (seeds 1-5) against the Stage 3 references; the 6-dual results are the saved static-only M2.
Outputs: results/stage3/m2_duals/validation.json (written before scoring) and results/stage3/m2_duals.json.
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
import stage1 as S1
import stage3 as S3
import stage3_m2 as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "stage3" / "m2_duals"
KEEP_TOL, IMPROVE = 1e-3, 0.10
N_VALID, VALID_SEED = 20, 2
_w = {}


# ---------------------------------------------------------------- 1. candidates and nested bases
def candidates(op):
    phi = op.phi
    alphas = [a * F.THICK / np.abs(phi[:, 0]).max() for a in M.AMPLITUDES]
    out, solves = [], 0
    for j in range(3):
        shape = op.K @ (0.5 * (phi[:, 0] + phi[:, j]))
        x = np.column_stack([op.beam.static_load(a * shape) for a in alphas])
        solves += len(alphas)
        x = x - phi @ (phi.T @ op.M @ x)
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        for k in range(len(s)):
            if s[k] <= 1e-10 * s[0]:
                continue
            psi = u[:, k]
            beta = (psi @ x) / (psi @ psi)
            out.append({"set": j, "rank": k, "psi": psi, "score": float(psi @ op.K @ psi) * float(np.sum(beta**2)), "sigma_rel": float(s[k] / s[0])})
    return out, solves


def nested(op, base, cands):
    extra = sorted([c for c in cands if c["rank"] == 2], key=lambda c: -c["score"])
    bases, log, b = {6: base}, [], base
    for c in extra:
        r = c["psi"] - b @ (b.T @ op.M @ c["psi"])
        norm = float(np.sqrt(r @ op.M @ r) / np.sqrt(c["psi"] @ op.M @ c["psi"]))
        log.append({"set": c["set"], "score": c["score"], "sigma_rel": c["sigma_rel"], "residual_norm": norm, "kept": norm > KEEP_TOL})
        if norm > KEEP_TOL:
            b = np.column_stack([b, r / np.sqrt(r @ op.M @ r)])
            bases[b.shape[1] - 3] = b
    return bases, log


def span_check(op, base, cands):
    """Do the top-2 candidates per set span the saved 6 duals (reimplementation check)?"""
    top = np.column_stack([c["psi"] for c in cands if c["rank"] < 2])
    top = top - op.phi @ (op.phi.T @ op.M @ top)
    q, _ = np.linalg.qr(np.linalg.cholesky(op.M).T @ top)
    d = np.linalg.cholesky(op.M).T @ base[:, 3:]
    return float(np.linalg.norm(d - q @ (q.T @ d)) / np.linalg.norm(d))


# ---------------------------------------------------------------- 2. data and models
def ranges(op, b):
    data = R.condensation_samples(op.beam, S1.N_STATIC, S1.SEED, S1.ENERGY)
    return np.r_[M.FACTOR * np.sqrt(2 * S1.ENERGY / op.beam.lam), M.FACTOR * np.abs(data["u"] @ (op.M @ b)).max(axis=0)[3:]]


def fit(op, b, r, seed):
    q, theta, cpu = M.samples(op, b, r, "small", seed)
    force = R.Polynomial(r, M.DEGREES).fit(q, theta, M.RIDGE)
    c, k = b.T @ op.C @ b, b.T @ op.K @ b
    m = R.Reduced("M2", b, op.M, lambda x, v: -(c @ v) - k @ x - force(x), lambda x, v: x @ b.T)
    return m, force, k, cpu, len(q)


# ---------------------------------------------------------------- 3. static validation
def element_strains(op, u_free):
    u = np.zeros(op.beam.n_dof)
    u[op.free] = u_free
    n = u.reshape(-1, 3)
    le = F.LENGTH / F.N_ELEMENTS
    d = np.diff(n, axis=0)
    dx, dy = le + d[:, 0], d[:, 1]
    rot = np.arctan2(dy, dx)
    left, right = n[:-1, 2] - rot, n[1:, 2] - rot
    return (np.hypot(dx, dy) - le) / le, (right - left) / le * F.THICK / 2


def static_errors(op, b, force, k, qb, u_ref, r):
    kd = k[3:, 3:]
    d = np.zeros(b.shape[1] - 3)
    h = 1e-6 * r[3:]
    for _ in range(40):
        g = kd @ d + force(np.r_[qb, d])[3:]
        jac = np.column_stack([(kd @ (d + hh * e) + force(np.r_[qb, d + hh * e])[3:] - g) / hh for hh, e in zip(h, np.eye(len(d)))])
        step = np.linalg.solve(jac, -g)
        d += step
        if np.all(np.abs(step) < 1e-10 * r[3:]):
            break
    else:
        return [float("nan")] * 4   # static_rule.md Section 5: a non-converged solve is a failure (the size is not added)
    u = b @ np.r_[qb, d]
    axial, trans = op.free % 3 == 0, op.free % 3 == 1
    e_ax = np.sqrt(np.mean((u[axial] - u_ref[axial])**2)) / np.sqrt(np.mean(u_ref[axial]**2))
    e_tr = np.sqrt(np.mean((u[trans] - u_ref[trans])**2)) / np.sqrt(np.mean(u_ref[trans]**2))
    (m1, b1), (m0, b0) = element_strains(op, u), element_strains(op, u_ref)
    e_m = np.abs(m1 - m0).max() / np.abs(m0).max()
    e_b = np.abs(b1 - b0).max() / np.abs(b0).max()
    return [float(e_ax), float(e_tr), float(e_m), float(e_b)]


def validate(op, bases, rs):
    held = R.condensation_samples(op.beam, N_VALID, VALID_SEED, S1.ENERGY)
    table = {}
    for n, b in bases.items():
        per = []
        for s in M.SEEDS:
            _, force, k, _, _ = fit(op, b, rs[n], s)
            per += [static_errors(op, b, force, k, qb, ur, rs[n]) for qb, ur in zip(held["q"], held["u"])]
        per = np.array(per)
        table[n] = {"median_axial_transverse_membrane_bending": np.median(per, axis=0).tolist(),
                    "metric": float(np.median(per.max(axis=1)))}
    chosen = 6
    while chosen + 1 in table and table[chosen + 1]["metric"] <= (1 - IMPROVE) * table[chosen]["metric"]:
        chosen += 1
    return table, chosen, N_VALID


# ---------------------------------------------------------------- 4. transient scoring
def init():
    op = M.Operators(F.FlatBeam())
    d = np.load(OUT / "bases.npz")
    sizes = [int(k[1:]) for k in d.files if k.startswith("b")]
    _w.update(op=op, models={(n, s): fit(op, d[f"b{n}"], d[f"r{n}"], s) for n in sizes for s in M.SEEDS})


def job(item):
    n, seed, name = item
    op = _w["op"]
    m, _, _, sample_cpu, n_samples = _w["models"][(n, seed)]
    ref = np.load(S3.OUT / "reference" / f"{name}_k3.npz")["q"][:, S0.COLS]
    case = S3.case(name)
    u0, v0 = op.beam.case_state(case)
    q0, qd0 = m.initial(u0[op.free], v0[op.free])
    cpu = time.process_time()
    out = m.simulate(q0, qd0, op.beam.lam, F.WINDOW)
    row = {"duals": n, "seed": seed, "case": name, "status": out["status"], "run_cpu_s": time.process_time() - cpu,
           "sample_cpu_s": sample_cpu, "samples": n_samples}
    if out["status"] == "ok":
        q3 = out["q"][:, :3]
        row["own_peak_pct"] = R.own_peak_error_pct(q3, ref).tolist()
        row["common_scale_pct"] = R.common_scale_error_pct(q3, ref, op.beam.lam, case["level"] * F.E0).tolist()
    return row


def main():
    workers = min(int(sys.argv[1]) if len(sys.argv) > 1 else 5, 5)
    begun = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    op = M.Operators(F.FlatBeam())
    base = np.load(HERE / "results" / "stage3" / "m2_static" / "data.npz")["basis"]
    cpu = time.process_time()
    cands, solves = candidates(op)
    check = span_check(op, base, cands)
    bases, log = nested(op, base, cands)
    rs = {n: ranges(op, b) for n, b in bases.items()}
    build_cpu = time.process_time() - cpu
    print("reimplementation span check (0 = same 6 duals):", f"{check:.2e}", "| extra candidates:", json.dumps(log), flush=True)
    table, chosen, nv = validate(op, bases, rs)
    validation = {"span_check": check, "candidates": log, "dual_solves": solves, "build_cpu_s": build_cpu, "validation": table,
                  "chosen_duals": chosen, "rule": f"add while metric falls by >= {IMPROVE:.0%}", "held_out_states": nv}
    (OUT / "validation.json").write_text(json.dumps(validation, indent=1), encoding="utf-8")
    print("static validation:", json.dumps({n: round(v["metric"], 5) for n, v in table.items()}), "-> chosen", chosen, "duals", flush=True)
    np.savez(OUT / "bases.npz", **{f"b{n}": b for n, b in bases.items() if n > 6}, **{f"r{n}": rs[n] for n in bases if n > 6})
    sizes = [n for n in bases if n > 6]
    items = [(n, s, e) for n in sizes for s in M.SEEDS for e in S3.EVALUATION]
    rows = []
    with Pool(workers, initializer=init) as pool:
        for i, row in enumerate(pool.imap_unordered(job, items), 1):
            rows.append(row)
            if i % 20 == 0:
                print(f"[{i}/{len(items)}] {time.time() - begun:.0f} s", flush=True)
    six = [dict(r, duals=6, own_peak_pct=r["errors"]) for r in json.loads((HERE / "results" / "stage3" / "m2_static.json").read_text())["rows"]
           if r["budget"] == "small" and r["case"].startswith("E")]
    summary = {}
    for n in [6] + sizes:
        rs_n = six if n == 6 else [r for r in rows if r["duals"] == n]
        med = {e: np.median([r["own_peak_pct"] for r in rs_n if r["case"] == e and r.get("own_peak_pct")], axis=0).tolist() for e in S3.EVALUATION}
        summary[n] = {"median_below_1pct": sum(max(v) < M.TOL for v in med.values()),
                      "all_seeds_below_1pct": sum(all(r.get("own_peak_pct") and max(r["own_peak_pct"]) < M.TOL for r in rs_n if r["case"] == e)
                                                  for e in S3.EVALUATION),
                      "failures": sum(r["status"] != "ok" for r in rs_n), "E5": med["E5"], "E8": med["E8"],
                      "worst_median": max(max(v) for v in med.values()),
                      "prediction_h": sum(np.median([r["run_cpu_s"] for r in rs_n if r["case"] == e]) for e in S3.EVALUATION) / 3600}
        if n > 6:
            summary[n]["E5_E8_common_scale"] = {e: np.median([r["common_scale_pct"] for r in rs_n if r["case"] == e], axis=0).tolist()
                                                for e in ("E5", "E8")}
    record = {"validation": validation, "summary": summary, "rows": rows}
    (HERE / "results" / "stage3" / "m2_duals.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for n, v in summary.items():
        print(n, "duals:", f"{v['median_below_1pct']}/16 median, {v['all_seeds_below_1pct']}/16 all seeds, failures {v['failures']}, "
              f"E5 {np.round(v['E5'], 3)}, E8 {np.round(v['E8'], 3)}, worst {v['worst_median']:.3f}, predictions {v['prediction_h']:.3f} h")
    print(f"done in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
