"""Static rule v2 for the shallow panel (protocol_panel2.md Section 2; rule_v2_draft.md): condensed modal basis with strain-ranked
enrichment, a library-only stopping metric and an exact cubic restoring force by enforced displacements. Static and linear FE operations
only; never reads a transient reference.

    python rule_v2.py build <model_dir>            -> <model_dir>/v2_{B64,A56-or-size}... : models for the primary (B) and secondary (A)
                                                     stopping criteria (+ .json with sizes, metrics, costs)
    python rule_v2.py check <model_dir> <pre_dir>  rebuild check against a pre-freeze build (stop on failure)
    python rule_v2.py predict <model_dir> <set>    -> results/panel/<set>/pred/pred_v2{B,A}_<case>.npz (+ .json); refuses to overwrite

Steps (fixed):
 1. FE modes 1-200 of (K, M) on the free DOFs (shift-invert at 0), mass-normalized, sign: largest entry positive.
 2. Exact linear gradient g of the output (top-surface patch e_yy, linear part) on the strain-patch DOFs.
 3. Library: unit-resultant pressure on every 1/6- and 1/12-panel cell not overlapping the strain patch (175 cells); u_l = K^-1 p_l,
    normalized to unit strain energy. Contributions A_il = (g . phi_i)(phi_i' M u_l).
 4. Ranking of modes 41-200 by sqrt(sum_l A_il^2) (all 175 cells).
 5. Sizes 40 + k, k = 0, 4, 8, ..., 160. Metric per 1/6 cell (35 cells): m_l = 100 sqrt(sum_{omitted i} A_il^2) / max(D_l, 0.1 median D),
    D_l = sqrt(sum_i A_il^2). Primary (B): smallest size with 90th percentile (numpy linear interpolation) of m_l <= 2%. Secondary (A):
    smallest size with median m_l <= 1%. Neither met by size 200: that criterion yields no model (reported as failure).
 6. Basis: full free-DOF vectors of modes 1-40 and the first k ranked modes; condensed_rom.Condensed keeps their transverse parts,
    M_tt-orthonormalized in order (threshold 1e-3); in-plane field slaved exactly; M_red = I + Z' M_aa Z.
 7. Restoring force F(eta) = T' f_t(a*(T eta), T eta), exactly cubic; coefficients by enforced displacements in scaled coordinates
    eta = a xi, a_i = 1.2 sqrt(2 x 1.5 E0 / K_red,ii): F(+-e_i); F(e_i+e_j), F(-e_i-e_j), F(e_i-e_j); F(e_i+e_j+e_k); linear part K_red.
    Acceptance: held-out relative error <= 1e-9 on 200 states xi uniform in [-1, 1] (seed 101), else stop.
 8. Prediction: eta0 = T' M_tt t0 (transverse part of the shared start state), zero velocity; rule_panel.simulate (DOP853, rtol 1e-10,
    runaway guard on the 10 lowest reduced modes, evaluation cap); outputs from the exactly condensed field at every 15.625 us step.
Costs (process CPU): shared steps 1-5 charged to both models; basis, cubic and validation to each; per prediction run + recovery.
"""
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

import check_transient as ct
from check_transient import H
import condensed_rom as cr
import panel_arms as pa
import panel_cases as pc
import rule_panel as rp
from panel_fast import factor
from startstate_check import load_of

N_MODES, N_BASE, BLOCK = 200, 40, 4
P90_B, MEDIAN_A = 2.0, 1.0
HELDOUT_TOL = 1e-9
LABELS = ("B", "A")                    # B primary, A secondary
FREEZE_DIRS = {"models2"}
FREEZE_SETS = {"fresh2"}


def guard(path_or_set):
    if Path(str(path_or_set)).name in FREEZE_DIRS or str(path_or_set) in FREEZE_SETS:
        import freeze_panel2
        freeze_panel2.require()


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def library_boxes():
    return [b for n in (6, 12) for i in range(n) for j in range(n)
            for b in [(i / n, (i + 1) / n, j / n, (j + 1) / n)] if not overlaps(b, ct.STR)]


def strain_mask(p):
    return np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])


def strain_gradient(p, mask):
    nodes = np.unique(np.concatenate([np.asarray(c) for c, m in zip(p.s.mesh.elements, mask) if m]))
    pos = {d: i for i, d in enumerate(p.f)}
    idx = np.array([pos[d] for d in (5 * nodes[:, None] + np.arange(5)).ravel() if d in pos])
    U = np.zeros((len(idx), p.asm.n))
    U[np.arange(len(idx)), p.f[idx]] = 1.0
    g = np.zeros(len(p.f))
    g[idx] = 0.5 * (p.asm.surface_strain(U, mask, H)[:, 1] - p.asm.surface_strain(-U, mask, H)[:, 1])
    return g


def select(p):
    """Steps 1-5. Returns modes, ranking, metric table and the chosen sizes."""
    c0 = time.process_time()
    mask = strain_mask(p)
    g = strain_gradient(p, mask)
    lam, phi = eigsh(p.K, k=N_MODES, M=p.M, sigma=0.0, which="LM")
    o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
    phi = phi * np.sign(phi[np.abs(phi).argmax(axis=0), np.arange(N_MODES)])
    boxes = library_boxes()
    U = factor(p.K).solve(np.column_stack([load_of(p.s, [b])[p.f] for b in boxes]))
    U = U / np.sqrt(np.einsum("ij,ij->j", U, np.asarray(p.K @ U)))
    A = (g @ phi)[:, None] * (phi.T @ np.asarray(p.M @ U))
    rank = N_BASE + np.argsort(-np.sqrt((A[N_BASE:] ** 2).sum(axis=1)), kind="stable")
    sixth = np.array([np.isclose(b[1] - b[0], 1 / 6) for b in boxes])
    A6 = A[:, sixth]
    D = np.sqrt((A6 ** 2).sum(axis=0))
    D = np.maximum(D, 0.1 * np.median(D))
    table, size = [], {"B": None, "A": None}
    for k in range(0, N_MODES - N_BASE + 1, BLOCK):
        keep = np.r_[np.arange(N_BASE), rank[:k]]
        miss = np.setdiff1d(np.arange(N_MODES), keep)
        m = 100 * np.sqrt((A6[miss] ** 2).sum(axis=0)) / D
        row = {"size": N_BASE + k, "p90": float(np.percentile(m, 90)), "median": float(np.median(m)), "max": float(m.max())}
        table.append(row)
        if size["B"] is None and row["p90"] <= P90_B:
            size["B"] = N_BASE + k
        if size["A"] is None and row["median"] <= MEDIAN_A:
            size["A"] = N_BASE + k
    return {"lam": lam, "phi": phi, "g": g, "rank": rank, "table": table, "size": size, "n_library": len(boxes),
            "cpu_s": time.process_time() - c0}


def cubic(cm, n):
    E0 = rp.e0()
    a = 1.2 * np.sqrt(2 * 1.5 * E0 / np.diag(cm.K_red))
    Ap = cm.K_red * a[None, :]
    F = lambda xi: cm.force(a * xi)
    E = np.eye(n)
    Bd, Cd = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        fp, fm = F(E[i]), F(-E[i])
        Bd[:, i], Cd[:, i] = 0.5 * (fp + fm), 0.5 * (fp - fm) - Ap[:, i]
    single = lambda i, s: Ap[:, i] * s + Bd[:, i] * s**2 + Cd[:, i] * s**3
    pairs = list(combinations(range(n), 2))
    Bp, Ciij, Cijj = (np.zeros((n, len(pairs))) for _ in range(3))
    for m, (i, j) in enumerate(pairs):
        R = lambda s, t: F(s * E[i] + t * E[j]) - single(i, s) - single(j, t)
        rpp, rmm, rpm = R(1, 1), R(-1, -1), R(1, -1)
        Bp[:, m] = 0.5 * (rpp + rmm)
        S, Dd = 0.5 * (rpp - rmm), rpm + Bp[:, m]
        Cijj[:, m], Ciij[:, m] = 0.5 * (S + Dd), 0.5 * (S - Dd)
    pidx = {pr: m for m, pr in enumerate(pairs)}
    pp = lambda i, j: Bp[:, pidx[(i, j)]] + Ciij[:, pidx[(i, j)]] + Cijj[:, pidx[(i, j)]]
    triples = list(combinations(range(n), 3))
    Ct = np.zeros((n, len(triples)))
    for m, (i, j, k) in enumerate(triples):
        Ct[:, m] = F(E[i] + E[j] + E[k]) - single(i, 1) - single(j, 1) - single(k, 1) - pp(i, j) - pp(i, k) - pp(j, k)
    pi, pj = np.array([i for i, _ in pairs], int), np.array([j for _, j in pairs], int)
    t3 = np.array(triples, int).reshape(-1, 3)
    return dict(a=a, A=Ap,
                I2=np.r_[np.arange(n), pi], J2=np.r_[np.arange(n), pj], B=np.hstack([Bd, Bp]),
                I3=np.r_[np.arange(n), pi, pi, t3[:, 0]], J3=np.r_[np.arange(n), pi, pj, t3[:, 1]], K3=np.r_[np.arange(n), pj, pj, t3[:, 2]],
                C=np.hstack([Cd, Ciij, Cijj, Ct]))


class Poly:
    def __init__(self, d):
        self.a, self.A, self.B, self.C = d["a"], d["A"], d["B"], d["C"]
        self.I2, self.J2, self.I3, self.J3, self.K3 = d["I2"], d["J2"], d["I3"], d["J3"], d["K3"]

    def __call__(self, eta):
        x = eta / self.a
        return self.A @ x + self.B @ (x[self.I2] * x[self.J2]) + self.C @ (x[self.I3] * x[self.J3] * x[self.K3])


def heldout(cm, poly, n, seed=101, count=200):
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(count):
        eta = poly.a * (2 * rng.random(n) - 1)
        f = cm.force(eta)
        errs.append(float(np.linalg.norm(poly(eta) - f) / np.linalg.norm(f)))
    return max(errs)


def build(model_dir):
    model_dir = Path(model_dir)
    guard(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    p = rp.Panel()
    sel = select(p)
    print("sizes", sel["size"], "selection CPU", round(sel["cpu_s"], 1), flush=True)
    for label in LABELS:
        size = sel["size"][label]
        rec = {"label": label, "criterion": "p90 <= 2%" if label == "B" else "median <= 1%", "size": size,
               "metric_table": sel["table"], "n_library": sel["n_library"], "cpu_s": {"selection_shared": sel["cpu_s"]}}
        if size is None:
            rec["status"] = "no model: criterion not met by 200 modes"
            (model_dir / f"v2{label}_model.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
            print(json.dumps({k: v for k, v in rec.items() if k != "metric_table"}), flush=True)
            continue
        c = time.process_time()
        modes_used = np.r_[np.arange(N_BASE), sel["rank"][:size - N_BASE]]
        basis = sel["phi"][:, modes_used]
        cm = cr.Condensed(p, basis)
        n = cm.T.shape[1]
        if n != size:
            raise SystemExit(f"{label}: {size - n} basis vectors dropped by orthonormalization")
        rec["cpu_s"]["basis"] = time.process_time() - c
        c = time.process_time()
        coef = cubic(cm, n)
        rec["cpu_s"]["cubic"] = time.process_time() - c
        c = time.process_time()
        err = heldout(cm, Poly(coef), n)
        rec["cpu_s"]["validation"] = time.process_time() - c
        rec["heldout_rel_max"] = err
        if err > HELDOUT_TOL:
            raise SystemExit(f"{label}: held-out error {err:.2e} above {HELDOUT_TOL}")
        rec["cpu_s"]["offline_total"] = sum(rec["cpu_s"].values())
        rec.update(status="ok", modes_used=(modes_used + 1).tolist(), terms=int(coef["B"].shape[1] + coef["C"].shape[1]),
                   max_reduced_hz=float(np.sqrt(eigh(cm.K_red, np.eye(n) + cm.M_inplane, eigvals_only=True).max()) / 2 / np.pi))
        np.savez(model_dir / f"v2{label}_model.npz", basis=basis, T=cm.T, M_red=np.eye(n) + cm.M_inplane, K_red=cm.K_red, **coef)
        (model_dir / f"v2{label}_model.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in rec.items() if k not in ("metric_table", "modes_used")}), flush=True)


def check(model_dir, pre_dir):
    """Rebuild check (stop on failure): same sizes and modes; T, M_red, coefficients and held-out force against the pre-freeze build."""
    model_dir, pre_dir = Path(model_dir), Path(pre_dir)
    p = rp.Panel()
    out = {}
    for label in LABELS:
        a, b = json.loads((model_dir / f"v2{label}_model.json").read_text()), json.loads((pre_dir / f"v2{label}_model.json").read_text())
        if a["size"] != b["size"] or a.get("modes_used") != b.get("modes_used"):
            raise SystemExit(f"{label}: size or modes differ ({a['size']} vs {b['size']})")
        if a["size"] is None:
            out[label] = "no model in both"
            continue
        da, db = np.load(model_dir / f"v2{label}_model.npz"), np.load(pre_dir / f"v2{label}_model.npz")
        rel = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))
        r = {"T": rel(da["T"], db["T"]), "M_red": rel(da["M_red"], db["M_red"]), "B": rel(da["B"], db["B"]), "C": rel(da["C"], db["C"])}
        cm = cr.Condensed(p, da["basis"])
        rng = np.random.default_rng(202)
        pa_, pb_ = Poly(da), Poly(db)
        r["force"] = max(float(np.linalg.norm(pa_(e) - pb_(e)) / np.linalg.norm(pb_(e)))
                         for e in (da["a"] * (2 * rng.random(cm.T.shape[1]) - 1) for _ in range(100)))
        ok = r["T"] <= 1e-8 and r["M_red"] <= 1e-8 and r["B"] <= 1e-6 and r["C"] <= 1e-6 and r["force"] <= 1e-8
        out[label] = {**r, "pass": ok}
        if not ok:
            raise SystemExit(f"{label}: rebuild check failed {r}")
    (model_dir / "rebuild_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out), flush=True)


def predict(model_dir, which):
    model_dir = Path(model_dir)
    guard(which)
    p = rp.Panel()
    mask = strain_mask(p)
    states, meta = pc.load(which)
    out = pc.set_dir(which) / "pred"
    out.mkdir(parents=True, exist_ok=True)
    for label in LABELS:
        if not (model_dir / f"v2{label}_model.npz").exists():
            continue
        d = np.load(model_dir / f"v2{label}_model.npz")
        cm = cr.Condensed(p, d["basis"])
        if np.abs(cm.T - d["T"]).max() > 1e-10:
            raise SystemExit(f"{label}: basis reconstruction differs from the saved model")
        poly = Poly(d)
        M_red = d["M_red"]
        Minv = np.linalg.inv(M_red)
        lam_all, V = eigh(d["K_red"], M_red)
        lam, P10 = lam_all[:rp.M_RET], V[:, :rp.M_RET].T @ M_red

        def guard10(x, v):
            xi, vi = P10 @ x, P10 @ v
            return 0.5 * (vi @ vi + lam @ xi**2)

        for case in meta["cases"]:
            stem = out / f"pred_v2{label}_{case}"
            if stem.with_suffix(".npz").exists():
                raise SystemExit(f"{stem}.npz exists")
            q0 = cm.T.T @ (cm.Mtt @ states[case][p.f][cm.it])
            c = time.process_time()
            res = rp.simulate(lambda x, v: -(Minv @ poly(x)), q0, np.zeros_like(q0), lam, 20e-3, guard=guard10)
            rec = {"model": f"v2{label}", "case": case, "status": res["status"], "evaluations": res["evaluations"]}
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
    if cmd == "build":
        build(sys.argv[2])
    elif cmd == "check":
        check(sys.argv[2], sys.argv[3])
    else:
        predict(sys.argv[2], sys.argv[3])
