"""Self-contained full-order model of the clamped-clamped flat beam used in this study.

Written for this study (adapted from the curved-beam pilot's beam.py); no earlier project code is imported. The finite element engine
`fea_engine` (commit 25705ea; https://github.com/abhi2k16/fea-rom-computation-suite) does assembly, modal analysis, Newmark time stepping and
load-controlled static solves.

Beam: 40 corotational Euler-Bernoulli elements, 3 DOF per node, both ends clamped. Retained modes: bending modes 1, 3, 5 (the first five modes
alternate symmetric / antisymmetric), mass-normalized, sign positive at midspan (symmetric) or the left quarter span (antisymmetric).
Rayleigh damping 0.5% at modes 1 and 3, with frequencies from Euler-Bernoulli theory so that the coefficients do not depend on the mesh.
"""
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import time

import numpy as np

_blas = np.eye(200)
_blas @ _blas   # load the BLAS runtime before fea_engine imports torch, which otherwise aborts on a duplicate OpenMP library

from fea_engine import elements as fe_elements
from fea_engine import geometry as fe_geometry
from fea_engine.damping import RayleighDamping
from fea_engine.nonlinear_solver import solve_nonlinear_static, solve_nonlinear_transient
from fea_engine.solver import FESystem

LENGTH, WIDTH, THICK = 0.2286, 0.0127, 0.000787
YOUNG, DENSITY = 204.8e9, 7870.0
AREA, INERTIA = WIDTH * THICK, WIDTH * THICK**3 / 12.0
MATERIAL = (YOUNG, AREA, INERTIA)
N_ELEMENTS = 40
E0 = 0.530e-3                    # J
MODES = (1, 3, 5)                # retained bending modes, 1-based
OUTPUT_STEP = 1.0 / 64000.0      # s
WINDOW, TRAIN_WINDOW = 0.08, 0.4
ZETA = 0.005
_BETA_L = np.array([4.730040744862704, 7.853204624095838, 10.995607838001671, 14.137165491257464, 17.278759657399480])
THEORY_HZ = _BETA_L**2 * np.sqrt(YOUNG * INERTIA / (DENSITY * AREA * LENGTH**4)) / (2 * np.pi)
_W1, _W3 = 2 * np.pi * THEORY_HZ[[0, 2]]
ALPHA, BETA = 2 * ZETA * _W1 * _W3 / (_W1 + _W3), 2 * ZETA / (_W1 + _W3)


class FlatBeam:
    def __init__(self, damped=True):
        mesh = fe_geometry.generate_mesh(dim=1, L=LENGTH, n=N_ELEMENTS)
        n_node = len(mesh.nodes)
        system = FESystem(mesh, fe_elements.Beam2DCorotational())
        system.assemble_stiffness(MATERIAL)
        system.assemble_mass(DENSITY * AREA)
        system.assemble_damping(RayleighDamping(alpha=ALPHA if damped else 0.0, beta=BETA if damped else 0.0))
        system.fix_dofs([0, n_node - 1], [0, 1, 2])
        self.system, self.n_dof = system, system.n_dof
        self.free = np.asarray(system.free_dofs)
        self.M, self.C = np.asarray(system.M), np.asarray(system.C)
        self.mid, self.quarter = 3 * (N_ELEMENTS // 2) + 1, 3 * (N_ELEMENTS // 4) + 1
        frequencies, shapes = system.solve_modal(n_modes=5)
        shapes = np.asarray(shapes)[:, :5].copy()
        for k in range(5):
            shapes[:, k] /= np.sqrt(shapes[:, k] @ self.M @ shapes[:, k])
            shapes[:, k] *= np.sign(shapes[self.mid if k % 2 == 0 else self.quarter, k])
        self.frequencies, self.shapes = np.asarray(frequencies[:5]), shapes
        index = [m - 1 for m in MODES]
        self.phi = shapes[:, index]
        self.lam = (2 * np.pi * self.frequencies[index])**2
        self.K = self.tangent(np.zeros(self.n_dof))

    # ---- energy and forces ----
    def strain_energy(self, u):
        nodal = np.atleast_2d(u).reshape(len(np.atleast_2d(u)), -1, 3)
        le = LENGTH / N_ELEMENTS
        delta = np.diff(nodal, axis=1)
        dx, dy = le + delta[..., 0], delta[..., 1]
        rotation = np.arctan2(dy, dx)
        left, right = nodal[:, :-1, 2] - rotation, nodal[:, 1:, 2] - rotation
        return (0.5 * YOUNG * AREA / le * (np.hypot(dx, dy) - le)**2
                + 2 * YOUNG * INERTIA / le * (left**2 + left * right + right**2)).sum(axis=1)

    def internal_force(self, u):
        return np.asarray(self.system.assemble_internal_force(u, MATERIAL))

    def tangent(self, u):
        return np.asarray(self.system.assemble_tangent_stiffness(u, MATERIAL))

    # ---- static states ----
    def static_load(self, load_free, n_steps=10, tol=1e-6, max_iter=40):
        """Load-controlled static solution (fea_engine), returned on the free DOFs."""
        self.system.F = np.zeros(self.n_dof)
        self.system.F[self.free] = load_free
        _, history = solve_nonlinear_static(self.system, MATERIAL, n_steps=n_steps, tol=tol, max_iter=max_iter)
        return history[-1, self.free]

    def condensed(self, q, guess=None, steps=8, max_iter=60):
        """Static state with prescribed coordinates q of the retained modes (everything else relaxes): F_int(u) = M phi g, phi' M u = q.
        Residual measured against |K0||u| + |M phi||g|. Returns the full u and the modal load g."""
        free, load = self.free, (self.M @ self.phi)[self.free]
        n, m = len(free), self.phi.shape[1]
        q = np.asarray(q, float)
        abs_k = np.abs(self.K[np.ix_(free, free)])
        g = np.zeros(m)
        fractions = [s / steps for s in range(1, steps + 1)] if guess is None else [1.0]
        u = self.phi @ (q * fractions[0]) if guess is None else guess.copy()
        for fraction in fractions:
            target = q * fraction
            for _ in range(max_iter):
                internal = self.internal_force(u)[free]
                r_f, r_q = internal - load @ g, load.T @ u[free] - target
                scale = max(np.linalg.norm(abs_k @ np.abs(u[free]) + np.abs(load) @ np.abs(g)), 1e-30)
                e_f, e_q = np.linalg.norm(r_f) / scale, np.linalg.norm(r_q) / max(np.linalg.norm(target), 1e-30)
                if e_f < 1e-9 and e_q < 1e-9:
                    break
                jac = np.zeros((n + m, n + m))
                jac[:n, :n] = self.tangent(u)[np.ix_(free, free)]
                jac[:n, n:], jac[n:, :n] = -load, load.T
                row = 1.0 / np.maximum(np.abs(jac).max(axis=1), 1e-300)
                step = np.linalg.solve(jac * row[:, None], -np.r_[r_f, r_q] * row)
                u[free] += step[:n]
                g = g + step[n:]
            else:
                raise RuntimeError(f"condensed state did not converge ({e_f:.1e}, {e_q:.1e}) at fraction {fraction}")
        return u, g

    def start_state(self, shares, signs, level, steps=6, max_iter=60):
        """Static equilibrium under modal loads M phi f with linear modal energy shares `shares`, signs `signs` and strain energy `level`."""
        shares, signs = np.asarray(shares, float), np.asarray(signs, float)
        assert abs(shares.sum() - 1) < 1e-12
        d = signs * np.sqrt(shares / self.lam)
        free, load = self.free, (self.M @ self.phi)[self.free]
        n, m = len(free), 3
        k = np.sqrt(2 * level / steps)
        u, f = self.phi @ (k * d), self.lam * k * d
        for step in range(1, steps + 1):
            energy = level * step / steps
            if step > 1:
                factor = np.sqrt(step / (step - 1))
                u, f, k = u * factor, f * factor, k * factor
            for _ in range(max_iter):
                internal = self.internal_force(u)[free]
                r1, r2, r3 = internal - load @ f, load.T @ u[free] - k * d, self.strain_energy(u)[0] - energy
                e1 = np.linalg.norm(r1) / max(np.linalg.norm(load @ f), 1e-30)
                e2, e3 = np.linalg.norm(r2) / np.linalg.norm(k * d), abs(r3) / energy
                if e1 < 1e-6 and e2 < 1e-9 and e3 < 1e-9:
                    break
                jac = np.zeros((n + m + 1, n + m + 1))
                jac[:n, :n] = self.tangent(u)[np.ix_(free, free)]
                jac[:n, n:n + m], jac[n:n + m, :n] = -load, load.T
                jac[n:n + m, -1], jac[-1, :n] = -d, internal
                row = 1.0 / np.maximum(np.abs(jac).max(axis=1), 1e-300)
                delta = np.linalg.solve(jac * row[:, None], -np.r_[r1, r2, r3] * row)
                u[free] += delta[:n]
                f, k = f + delta[n:n + m], k + delta[-1]
            else:
                raise RuntimeError(f"start state did not converge at energy step {step}")
        return u

    def case_state(self, case):
        """Start displacement and velocity of a case dict: shares, signs, level (E0 units) and optional velocity part."""
        u = self.start_state(case["shares"], case["signs"], case["level"] * E0)
        v = np.zeros(self.n_dof)
        if case.get("velocity"):
            vel = case["velocity"]
            qdot = np.asarray(vel["signs"]) * np.sqrt(2 * vel["level"] * E0 * np.asarray(vel["shares"]))
            v = self.phi @ qdot
        return u, v

    def release(self, u0, v0, duration, dt, tol=1e-5):
        """Newmark average acceleration; velocity from v[n+1] = 2 (u[n+1] - u[n]) / dt - v[n]. Returns t, u, v, seconds."""
        class NoLoad:
            def force_at(self, t, n_dof, nodes_per_node):
                return np.zeros(n_dof)

        begun = time.perf_counter()
        t, u = solve_nonlinear_transient(self.system, MATERIAL, NoLoad(), duration, dt, beta=0.25, gamma=0.5, u0=u0, v0=v0, tol=tol, max_iter=40)
        v = np.empty_like(u)
        v[0] = v0
        rate = 2.0 * np.diff(u, axis=0) / dt
        for n in range(len(rate)):
            v[n + 1] = rate[n] - v[n]
        return t, u, v, time.perf_counter() - begun
