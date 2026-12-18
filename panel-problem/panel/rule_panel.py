"""static_rule.md ported to the panel (protocol_panel.md Section 2), built in small steps on development data only.

    python rule_panel.py candidates   -> results/panel/rule_dev/candidates.npz/.json   (step 1)

Step 1. Retained modes: lowest M_RET = 10 linear modes of the 48 x 48 panel (mass-normalized, largest entry positive). Dominant mode 1;
amplitudes a = 0.1, 0.5, 1.0 x h; alpha = a / max |w-component of phi_1|. For each retained j: loads alpha K0 (phi_1 + phi_j) / 2, static
solves (load control, 10 equal steps, Newton with the convergence test of fea_engine.solve_nonlinear_static: |R| < tol |F_step| or
|R| < tol, tol 1e-6, max_iter 40; plain Newton, no fallback: a non-converged solve raises and is recorded). Modal part removed
(X <- X - Phi Phi' M X); SVD per load set; every left singular vector with s_k > 1e-10 s_0 is a candidate; score
E = (psi' K0 psi) sum beta_s^2, beta_s = psi' x_s / (psi' psi).
"""
import json
import sys
import time

import numpy as np
from scipy.sparse.linalg import eigsh

import check_transient as ct
from check_transient import H
from check_batch import build
from panel_fast import Assembler, factor

OUT = ct.OUT / "rule_dev"
N, M_RET = 48, 10
AMPLITUDES = (0.1, 0.5, 1.0)


class Panel:
    def __init__(self):
        s = build(N, sparse=True)
        self.s, self.asm = s, Assembler(s, ct.D)
        self.f = self.asm.free
        self.M, self.K = self.asm.M, self.asm.tangent(np.zeros(self.asm.n))
        lam, phi = eigsh(self.K, k=M_RET, M=self.M, sigma=0.0, which="LM")
        o = np.argsort(lam)
        lam, phi = lam[o], phi[:, o]
        self.lam = lam
        self.phi = phi * np.sign(phi[np.abs(phi).argmax(axis=0), np.arange(M_RET)])
        self.w_free = (self.f % 5) == 2                     # free DOFs that are w

    def full(self, u_free):
        u = np.zeros(self.asm.n)
        u[self.f] = u_free
        return u

    def internal(self, u_free):
        return self.asm.force(self.full(u_free))[self.f]

    def static_load(self, load, n_steps=10, tol=1e-6, max_iter=40):
        u = np.zeros(len(self.f))
        for k in range(1, n_steps + 1):
            F = load * k / n_steps
            ref = max(np.linalg.norm(F), 1e-30)
            for it in range(max_iter):
                R = F - self.internal(u)
                Rn = np.linalg.norm(R)
                if Rn < tol * ref or Rn < tol:
                    break
                u = u + factor(self.asm.tangent(self.full(u))).solve(R)
            else:
                raise RuntimeError(f"static solve not converged at step {k} (|R|/ref = {Rn / ref:.2e})")
        return u, float(np.linalg.norm(load - self.internal(u)) / np.linalg.norm(load))


def candidates(p):
    phi = p.phi
    alphas = [a * H / np.abs(phi[p.w_free, 0]).max() for a in AMPLITUDES]
    out, solves, cpu = [], [], time.process_time()
    for j in range(M_RET):
        shape = p.K @ (0.5 * (phi[:, 0] + phi[:, j]))
        cols = []
        for a in alphas:
            c = time.process_time()
            u, res = p.static_load(a * shape)
            solves.append({"set": j, "alpha": a, "residual_rel": res, "cpu_s": time.process_time() - c,
                           "max_w_over_h": float(np.abs(u[p.w_free]).max() / H)})
            cols.append(u)
        x = np.column_stack(cols)
        x = x - phi @ (phi.T @ (p.M @ x))
        uu, s, _ = np.linalg.svd(x, full_matrices=False)
        for k in range(len(s)):
            if s[k] <= 1e-10 * s[0]:
                continue
            psi = uu[:, k]
            beta = (psi @ x) / (psi @ psi)
            out.append({"set": j, "rank": k, "psi": psi, "score": float(psi @ (p.K @ psi)) * float(np.sum(beta**2)),
                        "sigma_rel": float(s[k] / s[0])})
        print(f"set {j}: sigma_rel {[round(c['sigma_rel'], 8) for c in out if c['set'] == j]}", flush=True)
    return out, solves, time.process_time() - cpu


def step_candidates():
    OUT.mkdir(parents=True, exist_ok=True)
    p = Panel()
    cands, solves, cpu = candidates(p)
    np.savez(OUT / "candidates.npz", psi=np.column_stack([c["psi"] for c in cands]), phi=p.phi, lam=p.lam)
    rec = {"setup": __doc__, "modal_hz": (np.sqrt(p.lam) / 2 / np.pi).tolist(), "solves": solves, "cpu_s": cpu,
           "candidates": [{k: v for k, v in c.items() if k != "psi"} for c in cands]}
    (OUT / "candidates.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({"n_candidates": len(cands), "cpu_s": cpu, "max_residual": max(x["residual_rel"] for x in solves),
                      "max_w_over_h": max(x["max_w_over_h"] for x in solves)}), flush=True)


KEEP_TOL = 1e-3


def append(M, b, vecs, log=None):
    """static_rule.md Section 3: M-orthogonalize each vector against the current basis, keep it if the residual mass norm exceeds
    KEEP_TOL of the candidate's, normalize."""
    for v in vecs:
        r = v - b @ (b.T @ (M @ v))
        rn, vn = np.sqrt(r @ (M @ r)), np.sqrt(v @ (M @ v))
        kept = rn / vn > KEEP_TOL
        if log is not None:
            log.append({"residual_norm": float(rn / vn), "kept": bool(kept)})
        if kept:
            b = np.column_stack([b, r / rn])
    return b


def step_basis():
    """Step 2. Base: rank-0 and rank-1 candidates by descending score; extensions: rank-2 candidates by descending score, nested."""
    d = np.load(OUT / "candidates.npz")
    info = json.loads((OUT / "candidates.json").read_text())["candidates"]
    p = Panel()
    assert np.allclose(np.abs(np.sum(p.phi * d["phi"], axis=0)), np.linalg.norm(p.phi, axis=0)**2, rtol=1e-6), "modes changed"
    psi = d["psi"]
    order = sorted([i for i, c in enumerate(info) if c["rank"] < 2], key=lambda i: -info[i]["score"])
    log_base, log_ext = [], []
    base = append(p.M, p.phi, [psi[:, i] for i in order], log_base)
    bases = {base.shape[1] - M_RET: base}
    b = base
    for i in sorted([i for i, c in enumerate(info) if c["rank"] == 2], key=lambda i: -info[i]["score"]):
        n_before = b.shape[1]
        b = append(p.M, b, [psi[:, i]], log_ext)
        log_ext[-1].update(set=info[i]["set"], score=info[i]["score"])
        if b.shape[1] > n_before:
            bases[b.shape[1] - M_RET] = b
    ortho = {n: float(np.abs(bb.T @ (p.M @ bb) - np.eye(bb.shape[1])).max()) for n, bb in bases.items()}
    np.savez(OUT / "bases.npz", **{f"b{n}": bb for n, bb in bases.items()})
    rec = {"base_order": [{"set": info[i]["set"], "rank": info[i]["rank"], "score": info[i]["score"], **lg} for i, lg in zip(order, log_base)],
           "extensions": log_ext, "sizes_duals": sorted(bases), "orthonormality_max_dev": ortho}
    (OUT / "bases.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({"sizes_duals": sorted(bases), "orthonormality_max_dev": ortho,
                      "base_min_residual": min(x["residual_norm"] for x in log_base),
                      "ext_residuals": [round(x["residual_norm"], 4) for x in log_ext]}), flush=True)


FACTOR, N_STATIC, RANGE_SEED = 1.2, 30, 1


def e0():
    return json.loads((ct.OUT / "preflight.json").read_text())["E0_J"]


def condensed(p, q, steps=8, max_iter=60):
    """Port of FlatBeam.condensed: static state with the retained modal coordinates prescribed (rest relaxes):
    F_int(u) = M Phi g, Phi' M u = q. Same load fractions, tolerances (1e-9) and row scaling; bordered system by sparse LU."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    L = p.M @ p.phi
    Ls = sp.csr_matrix(L)
    n, m = L.shape
    absK = abs(p.K)
    g, u = np.zeros(m), p.phi @ (q / steps)
    iters = 0
    for fraction in [s / steps for s in range(1, steps + 1)]:
        target = q * fraction
        for _ in range(max_iter):
            r_f, r_q = p.internal(u) - L @ g, L.T @ u - target
            scale = max(np.linalg.norm(absK @ np.abs(u) + np.abs(L) @ np.abs(g)), 1e-30)
            e_f, e_q = np.linalg.norm(r_f) / scale, np.linalg.norm(r_q) / max(np.linalg.norm(target), 1e-30)
            if e_f < 1e-9 and e_q < 1e-9:
                break
            # Newton step of the bordered system [[K, -L], [L', 0]] by block elimination (same step as the beam's direct solve):
            # du = K^-1 (-r_f + L dg), (L' K^-1 L) dg = -r_q - L' K^-1 (-r_f). Fallback: row-scaled bordered sparse LU if the symmetric
            # factorization of K is not accurate (relative solve residual above 1e-8).
            Kt = p.asm.tangent(p.full(u))
            step = None
            try:
                lu = factor(Kt)
                rhs = np.column_stack([-r_f, L])
                sol = lu.solve(rhs)
                if np.linalg.norm(Kt @ sol - rhs) <= 1e-8 * np.linalg.norm(rhs):
                    a, Z = sol[:, 0], sol[:, 1:]
                    dg = np.linalg.solve(L.T @ Z, -r_q - L.T @ a)
                    step = np.r_[a + Z @ dg, dg]
            except RuntimeError:
                pass
            if step is None:
                J = sp.bmat([[Kt, -Ls], [Ls.T, None]], format="csr")
                row = 1.0 / np.maximum(abs(J).max(axis=1).toarray().ravel(), 1e-300)
                step = spla.splu((sp.diags(row) @ J).tocsc()).solve(-np.r_[r_f, r_q] * row)
                p.fallbacks = getattr(p, "fallbacks", 0) + 1
            u, g = u + step[:n], g + step[n:]
            iters += 1
        else:
            raise RuntimeError(f"condensed state did not converge ({e_f:.1e}, {e_q:.1e}) at fraction {fraction}")
    return u, g, iters


def condensation_samples(p, n, seed, energy, factor=FACTOR, log=None):
    """Port of rom.condensation_samples: uniform in the ellipsoid sum lambda_i q_i^2 / 2 <= factor^2 energy (rejection from the cube)."""
    rng = np.random.default_rng(seed)
    radius = factor * np.sqrt(2 * energy)
    qs, us = [], []
    while len(qs) < n:
        z = rng.uniform(-1, 1, M_RET)
        if z @ z > 1:
            continue
        qi = z * radius / np.sqrt(p.lam)
        c = time.process_time()
        ui, _, it = condensed(p, qi)
        if log is not None:
            log.append({"energy_ratio": float(0.5 * p.lam @ qi**2 / energy), "newton_iters": it, "cpu_s": time.process_time() - c,
                        "max_w_over_h": float(np.abs(ui[p.w_free]).max() / H)})
            print(json.dumps(log[-1]), flush=True)
        qs.append(qi)
        us.append(ui)
    return np.array(qs), np.array(us)


def step_states():
    """Step 3. One test state, then the 30 range states (seed 1, energy 1.5 E0) and the ranges of every nested basis."""
    p = Panel()
    E = 1.5 * e0()
    # test: a single state at 80% of the envelope radius along mode 1 + mode 2 (checks the solver and the prescribed coordinates)
    q = np.zeros(M_RET); q[0], q[1] = 0.8 * FACTOR * np.sqrt(2 * E / p.lam[0]) / np.sqrt(2), 0.8 * FACTOR * np.sqrt(2 * E / p.lam[1]) / np.sqrt(2)
    c = time.process_time()
    u, g, it = condensed(p, q)
    test = {"prescribed_error": float(np.abs(p.phi.T @ (p.M @ u) - q).max() / np.abs(q).max()), "newton_iters": it,
            "cpu_s": time.process_time() - c, "max_w_over_h": float(np.abs(u[p.w_free]).max() / H)}
    print("test", json.dumps(test), flush=True)
    log = []
    c = time.process_time()
    qs, us = condensation_samples(p, N_STATIC, RANGE_SEED, E, log=log)
    cpu = time.process_time() - c
    bases = np.load(OUT / "bases.npz")
    mode_r = FACTOR * np.sqrt(2 * E / p.lam)
    ranges = {k: np.r_[mode_r, FACTOR * np.abs(us @ (p.M @ bases[k])).max(axis=0)[M_RET:]] for k in bases.files}
    np.savez(OUT / "states.npz", q=qs, u=us, **{f"r_{k}": v for k, v in ranges.items()})
    rec = {"E0_J": e0(), "energy_J": E, "test": test, "states": log, "cpu_s": cpu, "lu_fallbacks": getattr(p, "fallbacks", 0),
           "mode_ranges": mode_r.tolist(), "dual_ranges_base": ranges["b20"][M_RET:].tolist()}
    (OUT / "states.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({"cpu_s": cpu, "iters_mean": float(np.mean([x["newton_iters"] for x in log])),
                      "max_w_over_h": max(x["max_w_over_h"] for x in log)}), flush=True)


DEGREES, RIDGE = (2, 3), 1e-8


def rom_module():
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import rom
    return rom


def samples(p, b, r, seed, n=None):
    """static_rule.md Section 4: n = 2 x (monomials of degrees 2 and 3 in r coordinates); q = (2 U - 1) x ranges, U from
    default_rng(seed).random((n, r)); theta = B' f_int(B q) - q (B' K B)."""
    R = rom_module()
    if n is None:
        n = 2 * sum(len(i) for i in R.monomial_index(b.shape[1], DEGREES))
    q = (2 * np.random.default_rng(seed).random((n, b.shape[1])) - 1) * r
    kb = b.T @ (p.K @ b)
    theta = np.array([b.T @ p.internal(b @ x) for x in q]) - q @ kb
    return q, theta


def step_fit(n_duals=20, seed=1):
    """Step 4. Samples and one seed-1 fit at the base size; held-out check on 1000 extra samples (seed 101, not part of the rule):
    relative RMS error of the fitted cubic force, and of the total reduced internal force B' f_int(B q)."""
    import psutil
    R = rom_module()
    p = Panel()
    b = np.load(OUT / "bases.npz")[f"b{n_duals}"]
    r = np.load(OUT / "states.npz")[f"r_b{n_duals}"]
    c = time.process_time(); q, theta = samples(p, b, r, seed); sample_cpu = time.process_time() - c
    c = time.process_time(); force = R.Polynomial(r, DEGREES).fit(q, theta, RIDGE); fit_cpu = time.process_time() - c
    qh, th = samples(p, b, r, 101, n=1000)
    pred = force(qh)
    kb = b.T @ (p.K @ b)
    total = th + qh @ kb
    rel = lambda e, ref: float(np.sqrt(np.mean(e**2)) / np.sqrt(np.mean(ref**2)))
    per_coord = np.sqrt(np.mean((pred - th)**2, axis=0)) / np.sqrt(np.mean(th**2, axis=0))
    train = rel(force(q[:2000]) - theta[:2000], theta[:2000])
    rec = {"n_duals": n_duals, "coordinates": int(b.shape[1]), "terms": force.n_terms, "samples": len(q), "sample_cpu_s": sample_cpu,
           "fit_cpu_s": fit_cpu, "peak_working_set_GB": psutil.Process().memory_info().peak_wset / 1e9,
           "train_rel_rms_nonlinear": train, "heldout_rel_rms_nonlinear": rel(pred - th, th),
           "heldout_rel_rms_total_force": rel(pred - th, total), "heldout_worst_coordinate_nonlinear": float(per_coord.max()),
           "heldout_per_coordinate_nonlinear": per_coord.tolist()}
    np.savez(OUT / f"fit_b{n_duals}_s{seed}.npz", coefficients=force.coefficients, scale=force.scale)
    (OUT / f"fit_b{n_duals}_s{seed}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "heldout_per_coordinate_nonlinear"}), flush=True)


def simulate(acc, q0, v0, lam, duration, guard=None):
    """rom.Reduced.simulate with the runaway guard on the M_RET retained modes (the beam's code hard-codes its 3): DOP853, rtol 1e-10,
    atol scaled by the start state, stop if the retained-mode energy exceeds 10 x the start value, evaluation cap."""
    from scipy.integrate import solve_ivp
    R = rom_module()
    r, count, k = len(q0), [0], M_RET
    if guard is None:                     # Arm A: the first M_RET coordinates are the retained FE modes
        def guard(x, v):
            return 0.5 * (v[:k] @ v[:k] + lam @ x[:k]**2)
    start_energy = guard(q0, v0)

    def rhs(t, y):
        count[0] += 1
        if count[0] > R.EVALUATION_CAP:
            raise OverflowError("evaluation cap")
        return np.concatenate([y[r:], acc(y[:r], y[r:])])

    def runaway(t, y):
        return 10 * start_energy - guard(y[:r], y[r:])

    runaway.terminal = True
    times = np.arange(round(duration / R.OUTPUT_STEP) + 1) * R.OUTPUT_STEP
    scale_q = max(np.linalg.norm(q0), 1e-8)
    scale_v = max(np.linalg.norm(v0), scale_q * np.sqrt(lam[0]))
    atol = np.r_[np.full(r, R.RTOL * scale_q), np.full(r, R.RTOL * scale_v)]
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            out = solve_ivp(rhs, (0.0, times[-1]), np.r_[q0, v0], method="DOP853", t_eval=times, rtol=R.RTOL, atol=atol, events=runaway)
    except (OverflowError, FloatingPointError, ValueError) as exc:
        return {"status": f"failed: {exc}", "evaluations": count[0]}
    if out.status != 0 or len(out.t) != len(times) or not np.all(np.isfinite(out.y)):
        return {"status": "failed: " + ("energy above 10 times start" if out.status == 1 else out.message), "evaluations": count[0]}
    return {"status": "ok", "t": out.t, "q": out.y[:r].T, "evaluations": count[0]}


def step_run(n_duals=20, seed=1, window_ms=20.0):
    """Step 5. Reduced run of the development release (development preload, 1.0 h), 20 ms, seed-1 model at the base size; strain from
    u = B q with the reference's surface-strain recovery. Error against the existing 48 x 48 development reference (qualify
    release_n48_k2: dt 3.9 us): own-peak RMS of the top-surface e_yy (primary output of the protocol), also e_xx, g_xy, center deflection and
    the first six modal coordinates; the projection error of the start state (t = 0) separately."""
    R = rom_module()
    p = Panel()
    b = np.load(OUT / "bases.npz")[f"b{n_duals}"]
    d = np.load(OUT / f"fit_b{n_duals}_s{seed}.npz")
    force = R.Polynomial(d["scale"], DEGREES, d["coefficients"])
    kb = b.T @ (p.K @ b)
    g = ct.patch_load(p.s)
    from panel_fast import preload
    u0, _ = preload(p.asm, g, g, H)
    q0 = (p.M @ b).T @ u0[p.f]
    c = time.process_time()
    out = simulate(lambda x, v: -(kb @ x) - force(x), q0, np.zeros_like(q0), p.lam, window_ms * 1e-3)
    run_cpu = time.process_time() - c
    rec = {"n_duals": n_duals, "seed": seed, "status": out["status"], "evaluations": out["evaluations"], "run_cpu_s": run_cpu,
           "dual_hz_range": [float(x) for x in np.sqrt(np.sort(np.diag(kb)[M_RET:])[[0, -1]]) / 2 / np.pi]}
    if out["status"] == "ok":
        ref = np.load(ct.OUT / "qualify" / "release_n48_k2.npz")
        m = len(out["t"])
        assert np.allclose(ref["t"][:m], out["t"])
        U = np.zeros((m, p.asm.n)); U[:, p.f] = out["q"] @ b.T
        mask = np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])
        eps = p.asm.surface_strain(U, mask, H)
        center = int(np.argmin(np.hypot(p.s.mesh.nodes[:, 0] - ct.LX / 2, p.s.mesh.nodes[:, 1] - ct.LY / 2)))
        own = lambda a, r_: float(100 * np.sqrt(np.mean((a - r_)**2)) / np.abs(r_).max())
        rec.update({"e_yy_pct": own(eps[:, 1], ref["strain"][:m, 1]), "e_xx_pct": own(eps[:, 0], ref["strain"][:m, 0]),
                    "g_xy_pct": own(eps[:, 2], ref["strain"][:m, 2]), "center_pct": own(-U[:, 5 * center + 2], ref["center"][:m]),
                    "modal_pct": [own(out["q"][:, i], ref["q"][:m, i]) for i in range(6)],
                    "start_e_yy_pct_of_peak": float(100 * (eps[0, 1] - ref["strain"][0, 1]) / np.abs(ref["strain"][:m, 1]).max()),
                    "start_projection_rel": float(np.sqrt((u0[p.f] - b @ q0) @ (p.M @ (u0[p.f] - b @ q0)) / (u0[p.f] @ (p.M @ u0[p.f]))))})
        np.savez(OUT / f"run_dev_b{n_duals}_s{seed}.npz", t=out["t"], q=out["q"], strain=eps)
    (OUT / f"run_dev_b{n_duals}_s{seed}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


# ================================================================ Arm B (load-aware static library; development, 10 Dec 2026)
# Only the source of the static shapes changes: 10 load sets = 5 library patches x 2 signs (Arm A: mode 1 paired with 10 modes), each at
# linear patch-averaged deflections a = 0.1, 0.5, 1.0 x h (Arm A: modal response amplitudes 0.1, 0.5, 1.0 x h). Everything after the
# snapshots (modal part removed, SVD per set, score, base/extension order, ranges, fit, static validation) is Arm A's code unchanged.
# Library footprints: 1/3-panel patches at the four corners (offset 1/12 from the edges) and the center; none equals a release footprint
# (R1-R16) or the development patch, so the development release is outside the library.
OUT_B = ct.OUT / "rule_dev_B"
LIBRARY = {"LL": (1 / 12, 5 / 12, 1 / 12, 5 / 12), "LR": (7 / 12, 11 / 12, 1 / 12, 5 / 12), "UL": (1 / 12, 5 / 12, 7 / 12, 11 / 12),
           "UR": (7 / 12, 11 / 12, 7 / 12, 11 / 12), "C": (1 / 3, 2 / 3, 1 / 3, 2 / 3)}


def library_sets(p):
    from startstate_check import load_of
    from panel_fast import factor as fac
    lu = fac(p.K)
    sets = []
    for name, box in LIBRARY.items():
        g = load_of(p.s, [box])[p.f]
        unit = g @ lu.solve(g)                       # linear patch-averaged downward deflection per unit load factor
        for sign in (+1, -1):
            sets.append({"name": f"{name}{'+' if sign > 0 else '-'}", "loads": [sign * a * H / unit * g for a in AMPLITUDES]})
    return sets


def candidates_from(p, sets):
    phi = p.phi
    out, solves, cpu = [], [], time.process_time()
    for j, st in enumerate(sets):
        cols = []
        for load in st["loads"]:
            c = time.process_time()
            u, res = p.static_load(load)
            solves.append({"set": st["name"], "residual_rel": res, "cpu_s": time.process_time() - c,
                           "max_w_over_h": float(np.abs(u[p.w_free]).max() / H)})
            cols.append(u)
        x = np.column_stack(cols)
        x = x - phi @ (phi.T @ (p.M @ x))
        uu, s, _ = np.linalg.svd(x, full_matrices=False)
        for k in range(len(s)):
            if s[k] <= 1e-10 * s[0]:
                continue
            psi = uu[:, k]
            beta = (psi @ x) / (psi @ psi)
            out.append({"set": j, "set_name": st["name"], "rank": k, "psi": psi,
                        "score": float(psi @ (p.K @ psi)) * float(np.sum(beta**2)), "sigma_rel": float(s[k] / s[0])})
    return out, solves, time.process_time() - cpu


def nested_from(p, cands):
    order = sorted([i for i, c in enumerate(cands) if c["rank"] < 2], key=lambda i: -cands[i]["score"])
    log_base, log_ext = [], []
    base = append(p.M, p.phi, [cands[i]["psi"] for i in order], log_base)
    bases, b = {base.shape[1] - M_RET: base}, base
    for i in sorted([i for i, c in enumerate(cands) if c["rank"] == 2], key=lambda i: -cands[i]["score"]):
        n0 = b.shape[1]
        b = append(p.M, b, [cands[i]["psi"]], log_ext)
        if b.shape[1] > n0:
            bases[b.shape[1] - M_RET] = b
    return bases, log_base, log_ext


def start_strain_check(p, bases):
    """Projected e_yy of the development start state at release, relative to the FE value and to the 20 ms reference peak."""
    from panel_fast import preload
    g = ct.patch_load(p.s)
    u0, _ = preload(p.asm, g, g, H)
    mask = np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])

    def eyy(uf):
        u = np.zeros(p.asm.n); u[p.f] = uf
        return float(p.asm.surface_strain(u, mask, H)[1])
    ref = np.load(ct.OUT / "qualify" / "release_n48_k2.npz")
    peak = float(np.abs(ref["strain"][:1281, 1]).max())
    e_fe = eyy(u0[p.f])
    out = {"fe_e_yy": e_fe}
    for n, b in sorted(bases.items()):
        up = b @ ((p.M @ b).T @ u0[p.f])
        e = eyy(up)
        out[f"{n}_duals"] = {"rel_to_static": (e - e_fe) / abs(e_fe), "pct_of_window_peak": 100 * (e - e_fe) / peak,
                             "mass_residual": float(np.sqrt((u0[p.f] - up) @ (p.M @ (u0[p.f] - up)) / (u0[p.f] @ (p.M @ u0[p.f]))))}
    return out


def step_b_basis():
    OUT_B.mkdir(parents=True, exist_ok=True)
    p = Panel()
    cands, solves, cpu = candidates_from(p, library_sets(p))
    bases, log_base, log_ext = nested_from(p, cands)
    np.savez(OUT_B / "bases.npz", **{f"b{n}": bb for n, bb in bases.items()})
    chk = start_strain_check(p, bases)
    a_bases = {int(k[1:]): v for k, v in np.load(OUT / "bases.npz").items()}
    chk_a = start_strain_check(p, a_bases)
    rec = {"library": LIBRARY, "solves": solves, "cpu_s": cpu, "candidates": [{k: v for k, v in c.items() if k != "psi"} for c in cands],
           "base_log": log_base, "extension_log": log_ext, "sizes_duals": sorted(bases), "start_strain_B": chk, "start_strain_A": chk_a}
    (OUT_B / "bases.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({"n_candidates": len(cands), "sizes": sorted(bases), "cpu_s": cpu,
                      "max_residual": max(x["residual_rel"] for x in solves), "max_w_over_h": max(x["max_w_over_h"] for x in solves)}))
    for lab, c in (("A", chk_a), ("B", chk)):
        print(lab, {k: (round(v["pct_of_window_peak"], 2), round(v["rel_to_static"], 3)) for k, v in c.items() if k != "fe_e_yy"}, flush=True)


if __name__ == "__main__":
    {"candidates": step_candidates, "basis": step_basis, "states": step_states, "fit": step_fit, "run": step_run,
     "b_basis": step_b_basis}[sys.argv[1]]()


# ================================================================ Arm A step 6: static validation (static_rule.md Section 5) on the panel
N_VALID, VALID_SEED, IMPROVE = 20, 2, 0.10
SEEDS = (1, 2, 3, 4, 5)


def fit_force(p, b, r, seed):
    R = rom_module()
    c = time.process_time()
    q, theta = samples(p, b, r, seed)
    force = R.Polynomial(r, DEGREES).fit(q, theta, RIDGE)
    return force, time.process_time() - c


def static_errors(p, b, force, kb, qb, u_ref, r):
    """Port of stage3_m2_duals.static_errors: retained coordinates prescribed, duals from the fitted model's dual equilibrium (Newton from
    zero, forward-difference Jacobian with step 1e-6 x range, at most 40 iterations, stop when every step < 1e-10 x range); NaN if not
    converged. Errors vs the FE state: relative RMS of the in-plane (u, v) and of the w field, max-norm relative error of membrane strain
    and of surface bending strain over all element Gauss points."""
    m = M_RET
    kd, rd = kb[m:, m:], r[m:]
    d = np.zeros(b.shape[1] - m)
    h = 1e-6 * rd
    for _ in range(40):
        g = kd @ d + force(np.r_[qb, d])[m:]
        jac = np.column_stack([(kd @ (d + hh * e) + force(np.r_[qb, d + hh * e])[m:] - g) / hh for hh, e in zip(h, np.eye(len(d)))])
        step = np.linalg.solve(jac, -g)
        d += step
        if np.all(np.abs(step) < 1e-10 * rd):
            break
    else:
        return [float("nan")] * 4
    u = b @ np.r_[qb, d]
    comp = p.f % 5
    ip, w = comp < 2, comp == 2
    rms = lambda a, ref: float(np.sqrt(np.mean((a - ref)**2)) / np.sqrt(np.mean(ref**2)))
    (m1, b1), (m0, b0) = p.asm.gauss_strains(p.full(u), H), p.asm.gauss_strains(p.full(u_ref), H)
    return [rms(u[ip], u_ref[ip]), rms(u[w], u_ref[w]), float(np.abs(m1 - m0).max() / np.abs(m0).max()),
            float(np.abs(b1 - b0).max() / np.abs(b0).max())]


def validate(p, bases, ranges, held, seeds=SEEDS, log=None):
    """static_rule.md Section 5 stopping rule, evaluating sizes lazily: start at the base, add the next size only while its metric is
    <= 0.90 x the current; a NaN (non-converged dual solve) for the candidate size means it is not added."""
    sizes = sorted(bases)
    table, cpu = {}, {"fits": 0.0, "validation": 0.0}

    def metric(n):
        b, r = bases[n], ranges[n]
        kb = b.T @ (p.K @ b)
        per = []
        for sd in seeds:
            force, c_fit = fit_force(p, b, r, sd)
            cpu["fits"] += c_fit
            c = time.process_time()
            per += [static_errors(p, b, force, kb, qb, ur, r) for qb, ur in zip(held["q"], held["u"])]
            cpu["validation"] += time.process_time() - c
        per = np.array(per)
        row = {"median_inplane_w_membrane_bending": np.median(per, axis=0).tolist(), "metric": float(np.median(per.max(axis=1))),
               "any_nan": bool(np.isnan(per).any())}
        if log is not None:
            log(n, row)
        return row

    chosen = sizes[0]
    table[chosen] = metric(chosen)
    for n in sizes[1:]:
        table[n] = metric(n)
        if table[n]["any_nan"] or not table[n]["metric"] <= (1 - IMPROVE) * table[chosen]["metric"]:
            break
        chosen = n
    return table, chosen, cpu
