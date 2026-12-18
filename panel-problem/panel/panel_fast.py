"""Study-local fast assembly and Newmark driver for Quad4Marguerre panels (fea_engine pinned, not modified).

FESystem's own batched path rejects this element (its geometry precompute refuses elements that override stiffness()), so the
batched kernels of marguerre.py are scattered here: internal force by bincount over the element DOF map, tangent into a CSR
pattern on the free DOFs built once (np.unique over (row, column) keys; afterwards one bincount per assembly).

newmark(): Newmark average acceleration with full Newton (tangent refactored every iteration, SuperLU), the same residual,
predictor (d_trial = d_old), reference scale (max(|F_ext|, |R0|)) and convergence test (|R| < tol * ref or |R| < tol) as
fea_engine.solve_nonlinear_transient's plain-Newton mode; no damping, no external load (free release). It has no trust-region or
line-search fallback: a step that does not converge raises. Velocity and acceleration are returned as well.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from marguerre import Quad4Marguerre


class Assembler:
    def __init__(self, s, D, element=None):
        self.el = element or Quad4Marguerre()
        self.D = D
        self.n = s.n_dof
        conn = np.asarray(s.mesh.elements)
        self.coords = np.asarray(s.mesh.nodes, float)[conn]                     # (E, 4, 3)
        self.dofs = (5 * conn[:, :, None] + np.arange(5)).reshape(len(conn), 20)
        self.free = np.asarray(s.free_dofs)
        loc = -np.ones(self.n, int)
        loc[self.free] = np.arange(len(self.free))
        r = loc[self.dofs][:, :, None].repeat(20, 2)
        c = loc[self.dofs][:, None, :].repeat(20, 1)
        keep = (r >= 0) & (c >= 0)
        nf = len(self.free)
        keys = (r * nf + c)[keep]
        uniq, self._pos = np.unique(keys, return_inverse=True)
        self._keep = keep
        rows = uniq // nf
        self._indices = (uniq % nf).astype(np.int32)
        self._indptr = np.searchsorted(rows, np.arange(nf + 1)).astype(np.int32)
        self._nnz, self.nf = len(uniq), nf
        Mfull = sp.csr_matrix(s.M)
        self.M = Mfull[self.free][:, self.free].tocsr()

    def force(self, u):
        fe = self.el.internal_force_batch(self.coords, u[self.dofs], self.D)
        return np.bincount(self.dofs.ravel(), weights=fe.ravel(), minlength=self.n)

    def tangent(self, u):
        ke = self.el.tangent_stiffness_batch(self.coords, u[self.dofs], self.D)
        data = np.bincount(self._pos, weights=ke[self._keep], minlength=self._nnz)
        return sp.csr_matrix((data, self._indices, self._indptr), shape=(self.nf, self.nf))

    def surface_strain(self, u, mask, h):
        """Area-weighted (2x2 Gauss) average over the elements in `mask` of the top-surface strain (e_xx, e_yy, g_xy) at z = +h/2,
        e(z) = e_membrane - z kappa, as Quad4Marguerre.surface_strain_points. u may be (n_dof,) or (n_t, n_dof)."""
        U2 = np.atleast_2d(u)
        coords = self.coords[mask]
        dN, dA, g0, _ = self.el._batch_geometry(coords, self.D[1], self.D[2])
        A_inv = np.linalg.inv(self.D[0])
        out = []
        for uu in U2:
            ue = uu[self.dofs[mask]]
            _, _, _, n, _ = self.el._batch_membrane(coords, ue, self.D)
            em = n @ A_inv.T
            kx = np.einsum("egia,ea->egi", dN, ue[:, 3::5])
            ky = np.einsum("egia,ea->egi", dN, ue[:, 4::5])
            kap = np.stack([kx[..., 0], ky[..., 1], kx[..., 1] + ky[..., 0]], -1)
            top = em - 0.5 * h * kap
            out.append(np.einsum("egk,eg->k", top, dA) / dA.sum())
        out = np.array(out)
        return out[0] if np.ndim(u) == 1 else out

    def gauss_strains(self, u, h):
        """Membrane strain (e_xx, e_yy, g_xy) and surface bending strain (h/2) kappa at every element Gauss point, each (E, G, 3)."""
        ue = u[self.dofs]
        dN, dA, g0, _ = self.el._batch_geometry(self.coords, self.D[1], self.D[2])
        _, _, _, n, _ = self.el._batch_membrane(self.coords, ue, self.D)
        em = n @ np.linalg.inv(self.D[0]).T
        kx = np.einsum("egia,ea->egi", dN, ue[:, 3::5])
        ky = np.einsum("egia,ea->egi", dN, ue[:, 4::5])
        return em, 0.5 * h * np.stack([kx[..., 0], ky[..., 1], kx[..., 1] + ky[..., 0]], -1)

    def strain_energy(self, u):
        A = self.D[0]
        dN, dA, kp, n, B = self.el._batch_membrane(self.coords, u[self.dofs], self.D)
        eps = n @ np.linalg.inv(A).T
        pd = u[self.dofs][:, self.el._PD]
        return float(0.5 * np.einsum("egk,egk,eg->", eps, n, dA) + 0.5 * np.einsum("ei,eij,ej->", pd, kp, pd))


LU_OPTS = dict(permc_spec="MMD_ATA", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))   # K_eff is symmetric


def factor(K):
    return spla.splu(K.tocsc(), **LU_OPTS)


def newmark(asm, T, dt, u0, v0=None, tol=1e-8, max_iter=40, beta=0.25, gamma=0.5, record_every=1, callback=None, newton="full"):
    """Free release (F_ext = 0, C = 0). Returns t, U, Vel (full vectors at every `record_every`-th step) and Newton counts.
    callback(step, t, u_full, v_full) is called at recorded steps (after convergence).
    newton="full": tangent refactored every iteration (as fea_engine). "modified": factor once per step at the start state and
    reuse it; refactor at the current iterate whenever an iteration reduces |R| by less than a factor 4. Same convergence test."""
    f, M = asm.free, asm.M
    n_steps = int(round(T / dt))
    a0c, a2c, a3c = 1 / (beta * dt**2), 1 / (beta * dt), 1 / (2 * beta) - 1
    a6c, a7c, a1c = dt * (1 - gamma), dt * gamma, gamma / (beta * dt)
    u = np.asarray(u0, float).copy()
    d = u[f].copy()
    v = np.zeros(len(f)) if v0 is None else np.asarray(v0, float)[f].copy()
    a = spla.spsolve(M.tocsc(), -asm.force(u)[f])
    t_out, U, Vel, iters = [0.0], [u.copy()], [_full(asm, v)], []
    if callback:
        callback(0, 0.0, u, U[-1])
    for step in range(n_steps):
        d_pred = a0c * d + a2c * v + a3c * a
        v_pred = v + a6c * a

        def residual(dv):
            u[f] = dv
            return M @ (a0c * dv - d_pred) + asm.force(u)[f]
        dn = d.copy()
        R = residual(dn)
        ref = max(np.linalg.norm(R), 1e-30)
        lu, prev = None, None
        for it in range(max_iter):
            Rn = np.linalg.norm(R)
            if Rn < tol * ref or Rn < tol:
                break
            if newton == "full" or lu is None or (prev is not None and Rn > 0.25 * prev):
                lu = factor(asm.tangent(u) + a0c * M)
            prev = Rn
            dn = dn + lu.solve(-R)
            R = residual(dn)
        else:
            raise RuntimeError(f"Newmark step {step} did not converge (|R| = {np.linalg.norm(R):.3e}, ref {ref:.3e})")
        iters.append(it)
        a_new = a0c * dn - d_pred
        v = v_pred - a7c * d_pred + a1c * dn          # = v_old + dt ((1 - gamma) a_old + gamma a_new)
        d, a = dn, a_new
        if (step + 1) % record_every == 0:
            t_out.append((step + 1) * dt)
            U.append(u.copy())
            Vel.append(_full(asm, v))
            if callback:
                callback(step + 1, t_out[-1], u, Vel[-1])
    return np.array(t_out), np.array(U), np.array(Vel), np.array(iters)


def preload(asm, g, cvec, target, n_inc=10, tol=1e-7, max_iter=60, history=None):
    """Displacement control as check_transient.preload: find (u, p) with F_int(u) = p g and cvec . u = target, in n_inc equal
    increments of target; same convergence test (|r1| < tol max(1, |p|), |r2| < 1e-14). The bordered Newton system
    [[K, -g], [c^T, 0]] is solved by two solves with one factorization of K."""
    f = asm.free
    u, p = np.zeros(asm.n), 0.0
    gf, cf = g[f], cvec[f]
    for t in np.linspace(1 / n_inc, 1.0, n_inc) * target:
        for it in range(max_iter):
            r1 = asm.force(u)[f] - p * gf
            r2 = cvec @ u - t
            if np.linalg.norm(r1) < tol * max(1.0, abs(p)) and abs(r2) < 1e-14:
                break
            lu = factor(asm.tangent(u))
            a, b = lu.solve(-r1), lu.solve(gf)
            dp = (-r2 - cf @ a) / (cf @ b)
            u[f] += a + b * dp
            p += dp
        else:
            raise RuntimeError("preload did not converge")
        if history is not None:
            history.append(p)
    return u, p


def _full(asm, vf):
    out = np.zeros(asm.n)
    out[asm.free] = vf
    return out
