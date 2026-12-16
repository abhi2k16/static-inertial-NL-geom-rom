"""Matched seven-dual study (protocol_matched7_draft.md, Draft 2): shared A7 serialization, the C7 correction and its calibration.

Development code, not frozen. Nothing here reads an FE decay response; `calibrate` takes the FE histories as an argument.

A7  the seed-s model of Arm A (static_rule.md, seven duals), rebuilt from results/matched7/A7_seed<s>.npz only, so A7 and C7 share the
    serialized bytes. Acceleration = -(c v) - k x - force(x), x = (x1, x3, x5, d1..d7).
C7  A7 plus the conservative increment  Delta U = sum_i theta_i lambda_i x_i^4 / (4 r_i^2)  on the three bending coordinates:
    acceleration_C7 = acceleration_A7 - theta_i lambda_i x_i^3 / r_i^2  (rows 1-3; zero for the dual rows).
"""
import hashlib
import time
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import rom as R
import stage3_m2 as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "matched7"
LIMIT, STEP, RIDGE_B = 0.01, 1e-5, 1e-6      # authority limit on |theta|_inf, Jacobian step, ridge on b (protocol section 3)


def sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def shared_hashes(op):
    return {"mass": sha(op.M), "damping": sha(op.C), "stiffness": sha(op.K)}


def save_a7(seed, op, basis, ranges, force, directory=None):
    c, k = basis.T @ op.C @ basis, basis.T @ op.K @ basis
    path = (directory or OUT) / f"A7_seed{seed}.npz"
    np.savez(path, basis=basis, ranges=ranges, coefficients=force.coefficients, degrees=np.array(M.DEGREES), c=c, k=k)
    return path, sha(basis, ranges, force.coefficients, c, k)


def load_a7(seed, op, directory=None):
    d = np.load((directory or OUT) / f"A7_seed{seed}.npz")
    b, r, c, k = d["basis"], d["ranges"], d["c"], d["k"]
    force = R.Polynomial(r, [int(x) for x in d["degrees"]], d["coefficients"])
    model = R.Reduced("A7", b, op.M, lambda x, v: -(c @ v) - k @ x - force(x), lambda x, v: x @ b.T)
    model.parts = {"ranges": r, "basis": b}
    return model


def increment_force(x, theta, lam, r):
    f = np.zeros_like(x)
    f[:3] = theta * lam * x[:3]**3 / r[:3]**2
    return f


def increment_potential(x, theta, lam, r):
    return float(np.sum(theta * lam * x[:3]**4 / (4 * r[:3]**2)))


def make_c7(a7, theta, lam, op):
    theta, r, base = np.asarray(theta, float), a7.parts["ranges"], a7.acceleration
    model = R.Reduced("C7", a7.basis, op.M, lambda x, v: base(x, v) - increment_force(x, theta, lam, r), a7.field)
    model.parts = dict(a7.parts, theta=theta)
    return model


def run(model, beam, case, window):
    u0, v0 = beam.case_state(case)
    q0, qd0 = model.initial(u0[beam.free], v0[beam.free])
    cpu = time.process_time()
    out = model.simulate(q0, qd0, beam.lam, window)
    out["cpu_s"] = time.process_time() - cpu
    return out


def residual(q_model, q_fe):
    """Protocol section 3 step 1: displacement residuals of modes 1, 3, 5, each divided by its FE peak, stacked, divided by sqrt(3N)."""
    n = len(q_fe)
    assert q_model.shape[0] == n, "time grids differ"
    peak = np.abs(q_fe[:, :3]).max(axis=0)
    if not np.all(peak > 0):
        raise ValueError("zero FE peak")
    return ((q_model[:, :3] - q_fe[:, :3]) / peak / np.sqrt(3 * n)).ravel()


def own_peak_pct(q_model, q_fe):
    return 100 * np.sqrt(np.mean((q_model[:, :3] - q_fe[:, :3])**2, axis=0)) / np.abs(q_fe[:, :3]).max(axis=0)


def score_value(status, errors, weak=None):
    """Failed runs score infinity (protocol section 7); otherwise the largest own-peak error in percent over the non-weak modes."""
    if status != "ok":
        return np.inf
    errors = np.asarray(errors)
    return float(errors.max() if weak is None else errors[~np.asarray(weak)].max())


def calibrate(a7, case, q_fe, window, beam, op):
    """One deterministic calibration (protocol section 3, steps 1-3): eight rollouts of the ten-coordinate model."""
    lam, cpu, runs = beam.lam, 0.0, []

    def rollout(theta):
        nonlocal cpu
        out = run(make_c7(a7, theta, lam, op), beam, case, window)
        cpu += out["cpu_s"]
        runs.append(out["status"])
        if out["status"] != "ok":
            raise RuntimeError(out["status"])
        return out["q"]

    try:
        q0 = rollout(np.zeros(3))
        r0 = residual(q0, q_fe)
        cols = []
        for i in range(3):
            e = np.zeros(3)
            e[i] = STEP
            cols.append((residual(rollout(e), q_fe) - residual(rollout(-e), q_fe)) / (2 * STEP))
        jac = np.column_stack(cols)
        aug = np.vstack([jac, np.sqrt(RIDGE_B) * np.eye(3)])
        b = np.linalg.lstsq(aug, np.r_[-r0, np.zeros(3)], rcond=None)[0]
        scaled = jac / np.linalg.norm(jac, axis=0)
        sv = np.linalg.svd(scaled, compute_uv=False)
        info = {"b": b.tolist(), "b_inf": float(np.abs(b).max()), "scaled_singular_values": sv.tolist(), "condition": float(sv[0] / sv[-1]),
                "jacobian_column_norms": np.linalg.norm(jac, axis=0).tolist(), "residual_norm_before": float(np.linalg.norm(r0)),
                "linear_prediction_after": float(np.linalg.norm(r0 + jac @ b)), "own_peak_pct_before": own_peak_pct(q0, q_fe).tolist(), "cpu_s": cpu}
        if np.abs(b).max() > LIMIT:
            return dict(info, status="limit", theta=None)
        q1 = rollout(b)
        return dict(info, status="ok", theta=b.tolist(), residual_norm_after=float(np.linalg.norm(residual(q1, q_fe))),
                    own_peak_pct_after=own_peak_pct(q1, q_fe).tolist(), cpu_s=cpu)
    except (RuntimeError, ValueError) as exc:
        return {"status": f"failed: {exc}", "theta": None, "cpu_s": cpu, "rollouts": runs}
