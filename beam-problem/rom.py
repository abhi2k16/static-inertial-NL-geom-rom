"""Reduced models (copied from the curved-beam pilot's rom.py and adapted: M1 implicit condensation added; trajectory columns selectable).

M3 (polynomial regression of the modal acceleration on modal displacement and velocity, with a
polynomial displacement map) and M0 (linear modes). Written for this study; the formulation follows the published benchmark description.

M3, given training releases (S1-S3 coordinates q, velocities v at the output step, and full fields every 4th output step):
- samples every `every` output steps, from max(2, skip/dt) to the third-last step; accelerations by the fourth-order central difference of v;
- x = [q, v] scaled by the largest |q_i| and |v_i| of the samples (the fit's own scale);
- acceleration = polynomial of degrees 1..degree in the scaled x; displacement map u_free = polynomial of degrees 1..3 in the scaled x;
- monomials with repetition; columns normalized to unit RMS; ridge added as sqrt(ridge * N) times the identity rows; least squares.
Integration: DOP853, rtol 1e-10, absolute tolerances from the start state, stop when the S1-S3 modal energy exceeds 10 times its start value.
"""
import itertools
import time

import numpy as np
from scipy.integrate import solve_ivp

OUTPUT_STEP = 1.0 / 64000.0
EVALUATION_CAP = 3_000_000
RTOL = 1e-10
MAP_DEGREE = 3
EVERY = 4


def monomial_index(n, degrees):
    return [np.array(list(itertools.combinations_with_replacement(range(n), d)), dtype=int) for d in degrees]


def monomials(x, index):
    if x.ndim == 1:
        return np.concatenate([x[i].prod(axis=1) for i in index])
    return np.concatenate([x[:, i].prod(axis=2) for i in index], axis=1)


class Polynomial:
    def __init__(self, scale, degrees, coefficients=None):
        self.scale, self.degrees = np.asarray(scale, float), list(degrees)
        self.index = monomial_index(len(self.scale), self.degrees)
        self.coefficients = coefficients

    @property
    def n_terms(self):
        return sum(len(i) for i in self.index)

    def fit(self, x, y, ridge):
        a = monomials(x / self.scale, self.index)
        norm = np.sqrt(np.mean(a**2, axis=0))
        norm[norm == 0] = 1.0
        a = a / norm
        if ridge > 0:
            a = np.vstack([a, np.sqrt(ridge * len(x)) * np.eye(a.shape[1])])
            y = np.vstack([y, np.zeros((a.shape[1], y.shape[1]))])
        solution = np.linalg.lstsq(a, y, rcond=None)[0]
        self.coefficients = solution / norm[:, None]
        return self

    def __call__(self, x):
        return monomials(x / self.scale, self.index) @ self.coefficients


def samples(releases, skip, every=EVERY, dt=OUTPUT_STEP):
    """Training samples from releases given as dicts with q, qdot (every output step) and u (every 4th output step, full DOFs)."""
    q, v, a, u = [], [], [], []
    for d in releases:
        qm, vm = d["q"], d["qdot"]
        acc = (-vm[4:] + 8 * vm[3:-1] - 8 * vm[1:-3] + vm[:-4]) / (12 * dt)
        idx = np.arange(0, len(qm), every)
        idx = idx[(idx >= max(2, round(skip / dt))) & (idx < len(qm) - 2)]
        q.append(qm[idx])
        v.append(vm[idx])
        a.append(acc[idx - 2])
        u.append(d["u"][idx // 4])
    return np.vstack(q), np.vstack(v), np.vstack(a), np.vstack(u)


class Reduced:
    def __init__(self, name, basis_free, mass_free, acceleration, field):
        self.name, self.basis, self.acceleration, self.field = name, basis_free, acceleration, field
        self.projector = mass_free @ basis_free

    def initial(self, u_free, v_free):
        return u_free @ self.projector, v_free @ self.projector

    def simulate(self, q0, v0, lam, duration, dt=OUTPUT_STEP):
        r, count = len(q0), [0]
        start_energy = 0.5 * (v0[:3] @ v0[:3] + lam @ q0[:3]**2)

        def rhs(t, y):
            count[0] += 1
            if count[0] > EVALUATION_CAP:
                raise OverflowError("evaluation cap")
            return np.concatenate([y[r:], self.acceleration(y[:r], y[r:])])

        def runaway(t, y):
            return 10 * start_energy - 0.5 * (y[r:r + 3] @ y[r:r + 3] + lam @ y[:3]**2)

        runaway.terminal = True
        times = np.arange(round(duration / dt) + 1) * dt
        scale_q = max(np.linalg.norm(q0), 1e-8)
        scale_v = max(np.linalg.norm(v0), scale_q * np.sqrt(lam[0]))
        atol = np.r_[np.full(r, RTOL * scale_q), np.full(r, RTOL * scale_v)]
        begun = time.perf_counter()
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                out = solve_ivp(rhs, (0.0, times[-1]), np.r_[q0, v0], method="DOP853", t_eval=times, rtol=RTOL, atol=atol, events=runaway)
        except (OverflowError, FloatingPointError, ValueError) as exc:
            return {"status": f"failed: {exc}", "evaluations": count[0], "seconds": time.perf_counter() - begun}
        if out.status != 0 or len(out.t) != len(times) or not np.all(np.isfinite(out.y)):
            reason = "energy above 10 times start" if out.status == 1 else out.message
            return {"status": f"failed: {reason}", "evaluations": count[0], "seconds": time.perf_counter() - begun}
        return {"status": "ok", "q": out.y[:r].T, "v": out.y[r:].T, "evaluations": count[0], "seconds": time.perf_counter() - begun}


def fit_m3(releases, basis_free, mass_free, free, degree, skip, ridge):
    q, v, a, u = samples(releases, skip)
    scale = np.r_[np.abs(q).max(axis=0), np.abs(v).max(axis=0)]
    x = np.hstack([q, v])
    dynamics = Polynomial(scale, range(1, degree + 1)).fit(x, a, ridge)
    mapping = Polynomial(scale, range(1, MAP_DEGREE + 1)).fit(x, u[:, free], 0.0)
    model = Reduced("M3", basis_free, mass_free, lambda q_, v_: dynamics(np.concatenate([q_, v_])),
                    lambda q_, v_: mapping(np.hstack([q_, v_])))
    model.parts, model.training_states = {"dynamics": dynamics, "map": mapping}, x
    return model


def own_peak_error_pct(predicted, reference):
    """Per-mode RMS error over the window divided by the reference's own peak, in percent."""
    return 100 * np.sqrt(np.mean((predicted - reference)**2, axis=0)) / np.max(np.abs(reference), axis=0)


def common_scale_error_pct(predicted, reference, lam, level):
    return 100 * np.sqrt(lam) * np.sqrt(np.mean((predicted - reference)**2, axis=0)) / np.sqrt(2 * level)


# ---------------------------------------------------------------- M1: implicit condensation from applied modal loads (archived style)
def load_limits(beam, ranges):
    """Modal load amplitude at which each retained mode, loaded alone (load M phi_i f), reaches its range (augmented Newton)."""
    free = beam.free
    limits = []
    for i, target in enumerate(ranges):
        shape = (beam.M @ beam.phi[:, i])[free]
        u, f = beam.phi[free, i] * target, beam.lam[i] * target
        n = len(u)
        for _ in range(60):
            full = np.zeros(beam.n_dof)
            full[free] = u
            r1 = beam.internal_force(full)[free] - shape * f
            r2 = shape @ u - target
            if np.linalg.norm(r1) < 1e-6 * np.linalg.norm(shape * f) and abs(r2) < 1e-9 * target:
                break
            jac = np.zeros((n + 1, n + 1))
            jac[:n, :n] = beam.tangent(full)[np.ix_(free, free)]
            jac[:n, n], jac[n, :n] = -shape, shape
            row = 1.0 / np.abs(jac).max(axis=1)
            step = np.linalg.solve(jac * row[:, None], -np.r_[r1, r2] * row)
            u, f = u + step[:n], f + step[n]
        else:
            raise RuntimeError(f"load limit for mode {i} did not converge")
        limits.append(abs(f))
    return np.array(limits)


def m1_static_data(beam, n_samples, seed, limits):
    """Static solves under modal loads M phi f, f from a Latin hypercube in [-limits, limits]."""
    from scipy.stats import qmc
    free = beam.free
    loads = (2 * qmc.LatinHypercube(d=3, seed=seed).random(n_samples) - 1) * limits
    mass_phi = beam.M[np.ix_(free, free)] @ beam.phi[free]
    u = np.array([beam.static_load(mass_phi @ f) for f in loads])
    q = u @ mass_phi
    theta = np.array([beam.phi[free].T @ beam.internal_force(_full(beam, x))[free] for x in u]) - q * beam.lam
    return {"q": q, "theta": theta, "u": u, "loads": loads}


def _full(beam, u_free):
    out = np.zeros(beam.n_dof)
    out[beam.free] = u_free
    return out


def fit_m1(beam, data, ranges, ridge, force_degrees=(2, 3), expansion_degrees=(2, 3)):
    free = beam.free
    force = Polynomial(ranges, force_degrees).fit(data["q"], data["theta"], ridge)
    expansion = Polynomial(ranges, expansion_degrees).fit(data["q"], data["u"] - data["q"] @ beam.phi[free].T, 0.0)
    c, lam = beam.phi[free].T @ beam.C[np.ix_(free, free)] @ beam.phi[free], beam.lam
    model = Reduced("M1", beam.phi[free], beam.M[np.ix_(free, free)], lambda q, v: -(c @ v) - lam * q - force(q),
                    lambda q, v: q @ beam.phi[free].T + expansion(q))
    model.parts = {"force": force, "expansion": expansion}
    return model


def m0(beam):
    free = beam.free
    c, lam = beam.phi[free].T @ beam.C[np.ix_(free, free)] @ beam.phi[free], beam.lam
    return Reduced("M0", beam.phi[free], beam.M[np.ix_(free, free)], lambda q, v: -(c @ v) - lam * q, lambda q, v: q @ beam.phi[free].T)


# ---------------------------------------------------------------- polynomial derivatives (for the condensed-inertia model)
def polynomial_jet(poly, q):
    """Value, Jacobian (n_out x d) and Hessian (n_out x d x d) of a Polynomial with respect to its raw input q."""
    x = np.asarray(q, float) / poly.scale
    d = len(x)
    values, first, second = [], [], []
    for block in poly.index:
        t, deg = block.shape
        xv = x[block]                                    # t x deg
        values.append(xv.prod(axis=1))
        g = np.zeros((t, d))
        h = np.zeros((t, d, d))
        rows = np.arange(t)
        for p in range(deg):
            others = np.prod(np.delete(xv, p, axis=1), axis=1) if deg > 1 else np.ones(t)
            np.add.at(g, (rows, block[:, p]), others)
            for r in range(deg):
                if r == p:
                    continue
                rest = np.prod(np.delete(xv, [p, r], axis=1), axis=1) if deg > 2 else np.ones(t)
                np.add.at(h, (rows, block[:, p], block[:, r]), rest)
        first.append(g)
        second.append(h)
    feat, dfeat, d2feat = np.concatenate(values), np.concatenate(first), np.concatenate(second)
    c = poly.coefficients                                # terms x n_out
    value = feat @ c
    jac = (dfeat.T @ c).T / poly.scale                   # n_out x d
    hess = np.einsum("tn,tjk->njk", c, d2feat) / np.outer(poly.scale, poly.scale)
    return value, jac, hess


# ---------------------------------------------------------------- static condensation model (S0) and its inertia-aware form (S0 + I)
def condensation_samples(beam, n, seed, energy, factor=1.2):
    """n static solves at uniformly random states inside sum lambda_i q_i^2 / 2 <= factor^2 * energy (prescribed q, the rest relaxes)."""
    rng = np.random.default_rng(seed)
    radius = factor * np.sqrt(2 * energy)
    q, g, u = [], [], []
    while len(q) < n:
        z = rng.uniform(-1, 1, 3)
        if z @ z > 1:
            continue
        qi = z * radius / np.sqrt(beam.lam)
        ui, gi = beam.condensed(qi)
        q.append(qi)
        g.append(gi)
        u.append(ui[beam.free])
    return {"q": np.array(q), "g": np.array(g), "u": np.array(u)}


def merge_samples(a, b):
    return {k: np.vstack([a[k], b[k]]) for k in a}


class Condensation:
    """Static condensation ROM: restoring force lambda q + N(q) (N: degree 2-3) and map u(q) (degree 1-3) from static solves.
    inertia=False: q'' = -c q' - lambda q - N(q)            (S0; unit modal mass)
    inertia=True:  J'MJ q'' + J'M H[q', q'] = -c q' - lambda q - N(q)   (S0 + I; Lagrange's equations on the fitted map)"""

    def __init__(self, beam, data, energy, force_degrees=(2, 3), map_degrees=(1, 2, 3), linear_map=False):
        free = beam.free
        self.beam, self.scale = beam, np.sqrt(2 * energy / beam.lam)
        self.lam = beam.lam
        self.c = beam.phi[free].T @ beam.C[np.ix_(free, free)] @ beam.phi[free]
        self.mass = beam.M[np.ix_(free, free)]
        self.basis = beam.phi[free]
        self.force = Polynomial(self.scale, force_degrees).fit(data["q"], data["g"] - data["q"] * beam.lam, 0.0)
        if linear_map:
            self.map = Polynomial(self.scale, (1,), np.diag(self.scale) @ self.basis.T)
        else:
            self.map = Polynomial(self.scale, map_degrees).fit(data["q"], data["u"], 0.0)
        self.min_mass_eigenvalue = np.inf

    def acceleration_static(self, q, v):
        return -(self.c @ v) - self.lam * q - self.force(q)

    def acceleration_inertia(self, q, v):
        _, jac, hess = polynomial_jet(self.map, q)
        mj = self.mass @ jac
        mass = jac.T @ mj
        self.min_mass_eigenvalue = min(self.min_mass_eigenvalue, float(np.linalg.eigvalsh(mass)[0]))
        rhs = -(self.c @ v) - self.lam * q - self.force(q) - mj.T @ np.einsum("njk,j,k->n", hess, v, v)
        return np.linalg.solve(mass, rhs)

    def model(self, inertia):
        accel = self.acceleration_inertia if inertia else self.acceleration_static
        return Reduced("S0+I" if inertia else "S0", self.basis, self.mass, accel, lambda q, v: self.map(q))


# ---------------------------------------------------------------- frequency and envelope measures
def mean_transient_frequency(x, dt=OUTPUT_STEP):
    """Mean frequency from upward zero crossings (linear interpolation); None with fewer than 4 crossings."""
    j = np.flatnonzero((x[:-1] <= 0) & (x[1:] > 0))
    if len(j) < 4:
        return None
    t = dt * (j - x[j] / (x[j + 1] - x[j]))
    return (len(t) - 1) / (t[-1] - t[0])


def frequency_error_pct(predicted, reference):
    out = []
    for i in range(reference.shape[1]):
        f_ref, f = mean_transient_frequency(reference[:, i]), mean_transient_frequency(predicted[:, i])
        out.append(None if f_ref is None or f is None else float(100 * (f / f_ref - 1)))
    return out


def envelope_error_pct(predicted, reference):
    from scipy.signal import hilbert
    a, b = np.abs(hilbert(predicted, axis=0)), np.abs(hilbert(reference, axis=0))
    return (100 * np.sqrt(np.mean((a - b)**2, axis=0)) / np.abs(reference).max(axis=0)).tolist()


# ---------------------------------------------------------------- dynamic discrepancy increment (D)
def discrepancy_samples(releases, base_acceleration, skip=0.0):
    """FE samples (q, q', a_FE) every 4th output step and the base model's acceleration at the same states."""
    q, v, a, _ = samples(releases, skip)
    base = np.array([base_acceleration(qi, vi) for qi, vi in zip(q, v)])
    return np.hstack([q, v]), a - base


def fit_discrepancy(x, target, ridge, degrees=(1, 2, 3)):
    scale = np.abs(x).max(axis=0)
    return Polynomial(scale, degrees).fit(x, target, ridge)


def loro_ridge(groups, ridges, degrees=(1, 2, 3)):
    """Leave-one-release-out choice of ridge: groups = [(x, target), ...]; score = mean squared held-out error relative to the target's."""
    scores = {}
    for ridge in ridges:
        err = []
        for i, (x_out, t_out) in enumerate(groups):
            x_in = np.vstack([g[0] for j, g in enumerate(groups) if j != i])
            t_in = np.vstack([g[1] for j, g in enumerate(groups) if j != i])
            p = fit_discrepancy(x_in, t_in, ridge, degrees)
            err.append(np.mean((p(x_out) - t_out)**2) / np.mean(t_out**2))
        scores[ridge] = float(np.mean(err))
    return min(scores, key=scores.get), scores


def corrected_model(base, correction, name):
    model = Reduced.__new__(Reduced)
    model.name, model.basis, model.projector, model.field = name, base.basis, base.projector, base.field
    model.acceleration = lambda q, v: base.acceleration(q, v) + correction(np.concatenate([q, v]))
    return model
