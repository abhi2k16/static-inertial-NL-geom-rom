"""Checkpoint 2 for Quad4Marguerre: curved strip vs corotational curved beam, and membrane locking under refinement (no transients).

    python check_strip.py      -> results/panel/check_strip.json

Comparable models (fixed before running): circular-arc reference with rise 4t at midspan (the curved-beam benchmark's geometry), L, b, t,
E, rho of that benchmark, nu = 0 (plate and beam theories then coincide: no anticlastic bending, membrane E t, bending E t^3/12 per width).
Both ends clamped in every DOF; strip lateral edges free. Load: beam -> one nodal force at midspan; strip -> consistent line load across
the width at x = L/2 (weights 1/4, 1/2, 1/4 for two elements across), same resultant, zero moment about the centerline.
Meshes: strip nx = 20, 40, 80 (2 across); beam 40, 80, 160 elements (reference). Outputs: first three bending modes (frequency, centerline
MAC with the 160-element beam), linear central deflection and membrane share of strain energy, and the nonlinear load at matched center
deflections +/-(0.5, 1, 1.5, 2) t (displacement control by an augmented Newton solve; negative = toward the arch base).
"""
import json
from pathlib import Path

import numpy as np

from marguerre import Quad4Marguerre, U, V, W
from fea_engine import Material, D_mindlin_plate, D_plane_stress, FESystem
from fea_engine import elements as fe_elements
from fea_engine.mesh import Mesh, rectangle_mesh

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "panel"
L, B, T = 0.2286, 0.0127, 0.000787
E, RHO, NU = 204.8e9, 7870.0, 0.0
RISE = 4.0 * T
MAT = Material(E=E, nu=NU, rho=RHO)
A_M = T * D_plane_stress(MAT)
DB, DS = D_mindlin_plate(MAT, T)
D = (A_M, DB, DS)
TARGETS = [s * k * T for s in (1, -1) for k in (0.5, 1.0, 1.5, 2.0)]


def arc(x):
    a = L / 2
    r = (a**2 + RISE**2) / (2 * RISE)
    return np.sqrt(r**2 - (x - a)**2) - (r - RISE)


# ---------------------------------------------------------------- models
class Beam:
    def __init__(self, n):
        x = np.linspace(0, L, n + 1)
        mesh = Mesh(np.column_stack([x, arc(x)]), np.array([[i, i + 1] for i in range(n)]), dim=2)
        s = FESystem(mesh, fe_elements.Beam2DCorotational(), sparse=False)
        s.assemble_stiffness((E, B * T, B * T**3 / 12))
        s.assemble_mass(RHO * B * T)
        s.fix_dofs([0, n], [0, 1, 2])
        self.s, self.x, self.mat = s, x, (E, B * T, B * T**3 / 12)
        self.free = np.asarray(s.free_dofs)
        self.n_dof = s.n_dof
        self.center = 3 * (n // 2) + 1
        self.load = np.zeros(self.n_dof)
        self.load[self.center] = 1.0
        self.constraint = self.load.copy()

    def force(self, u):
        return np.asarray(self.s.assemble_internal_force(u, self.mat))

    def tangent(self, u):
        return np.asarray(self.s.assemble_tangent_stiffness(u, self.mat))

    def transverse(self, phi):
        return phi[1::3]

    def energies(self, u):
        """(membrane, total) strain energy of the corotational beam (stretch and end-rotation parts)."""
        n = (self.x + u[0::3]), (arc(self.x) + u[1::3])
        x0, y0 = self.x, arc(self.x)
        le0 = np.hypot(np.diff(x0), np.diff(y0))
        dx, dy = np.diff(n[0]), np.diff(n[1])
        le = np.hypot(dx, dy)
        rot = np.arctan2(dy, dx) - np.arctan2(np.diff(y0), np.diff(x0))
        left, right = u[2::3][:-1] - rot, u[2::3][1:] - rot
        mem = 0.5 * E * B * T / le0 * (le - le0)**2
        ben = 2 * E * B * T**3 / 12 / le0 * (left**2 + left * right + right**2)
        return float(mem.sum()), float(mem.sum() + ben.sum())


class Strip:
    def __init__(self, nx, ny=2):
        m2 = rectangle_mesh(L, B, nx, ny)
        xy = m2.nodes
        mesh = Mesh(np.column_stack([xy, arc(xy[:, 0])]), m2.elements, dim=3)
        s = FESystem(mesh, Quad4Marguerre(), sparse=False)
        s.assemble_stiffness(D)
        s.assemble_mass(np.diag([RHO * T] * 3 + [RHO * T**3 / 12] * 2))
        ends = np.where((xy[:, 0] < 1e-12) | (xy[:, 0] > L - 1e-12))[0]
        s.fix_dofs(ends, [0, 1, 2, 3, 4])
        self.s, self.xy, self.n_dof = s, xy, s.n_dof
        self.free = np.asarray(s.free_dofs)
        line = np.where(np.abs(xy[:, 0] - L / 2) < 1e-12)[0]
        line = line[np.argsort(xy[line, 1])]
        weights = np.ones(len(line)); weights[0] = weights[-1] = 0.5
        weights /= weights.sum()
        self.load = np.zeros(self.n_dof)
        self.load[5 * line + W] = weights
        self.constraint = self.load.copy()          # center deflection = weighted mean over the line
        self.mid = np.where(np.abs(xy[:, 1] - B / 2) < 1e-12)[0]
        self.mid = self.mid[np.argsort(xy[self.mid, 0])]
        self.el = Quad4Marguerre()

    def force(self, u):
        return np.asarray(self.s.assemble_internal_force(u, D))

    def tangent(self, u):
        return np.asarray(self.s.assemble_tangent_stiffness(u, D))

    def transverse(self, phi):
        return phi[5 * self.mid + W]

    def energies(self, u):
        mem = tot = 0.0
        for conn in self.s.mesh.elements:
            coords = self.s.mesh.nodes[conn]
            ue = np.concatenate([u[5 * n:5 * n + 5] for n in conn])
            e_tot = self.el.strain_energy(coords, ue, D)
            kp, pd = self.el._bending_block(coords, DB, DS)
            tot += e_tot
            mem += e_tot - 0.5 * ue[pd] @ kp @ ue[pd]
        return float(mem), float(tot)


# ---------------------------------------------------------------- analyses
def modes(model, n=8):
    K = model.tangent(np.zeros(model.n_dof))[np.ix_(model.free, model.free)]
    M = np.asarray(model.s.M)[np.ix_(model.free, model.free)]
    lam, vec = np.linalg.eig(np.linalg.solve(M, K))
    order = np.argsort(lam.real)
    lam, vec = lam.real[order][:n], vec.real[:, order][:, :n]
    full = np.zeros((model.n_dof, n))
    full[model.free] = vec
    return np.sqrt(lam) / (2 * np.pi), full


def linear(model):
    K = model.tangent(np.zeros(model.n_dof))[np.ix_(model.free, model.free)]
    u = np.zeros(model.n_dof)
    u[model.free] = np.linalg.solve(K, -model.load[model.free])     # unit load toward the arch base
    w_c = model.constraint @ u
    small = u * (1e-3 * T / abs(w_c))
    mem, tot = model.energies(small)
    return float(-1.0 / w_c), mem / tot                              # linear stiffness (N/m), membrane share


def path(model):
    """Load at prescribed center deflections (augmented Newton: unknowns u_free and load factor p)."""
    f, c, g = model.free, model.constraint, model.load
    u, p, out = np.zeros(model.n_dof), 0.0, {}
    for sign in (1, -1):
        u, p = np.zeros(model.n_dof), 0.0
        for target in sorted([t for t in TARGETS if np.sign(t) == sign], key=abs):
            for sub in np.linspace(c @ u, target, 5)[1:]:
                for it in range(60):
                    r1 = model.force(u)[f] - p * g[f]
                    r2 = c @ u - sub
                    if np.linalg.norm(r1) < 1e-6 * max(1.0, abs(p)) and abs(r2) < 1e-12 * T:   # roundoff floor about 3e-8 relative
                        break
                    n = len(f)
                    J = np.zeros((n + 1, n + 1))
                    J[:n, :n] = model.tangent(u)[np.ix_(f, f)]
                    J[:n, n] = -g[f]
                    J[n, :n] = c[f]
                    d = np.linalg.solve(J, -np.r_[r1, r2])
                    u[f] += d[:n]
                    p += d[n]
                else:
                    raise RuntimeError(f"no convergence at center deflection {sub:.3e}")
            out[f"{target / T:+.1f}t"] = float(p)
    return out


def mac(a, b):
    return float((a @ b)**2 / ((a @ a) * (b @ b)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    record = {"setup": __doc__, "beam": {}, "strip": {}}
    ref = Beam(160)
    fb, pb = modes(ref)
    x_ref = ref.x
    for n in (40, 80, 160):
        bm = ref if n == 160 else Beam(n)
        fq, _ = modes(bm)
        k, share = linear(bm)
        record["beam"][n] = {"freq_hz": fq[:6].tolist(), "linear_stiffness": k, "membrane_share": share, "path": path(bm)}
        print(f"beam {n}: f {np.round(fq[:4], 2)}, k {k:.4e}, membrane share {share:.4f}", flush=True)
    bending_ref = [i for i in range(8) if np.abs(ref.transverse(pb[:, i])).max() > 0][:3]
    for nx in (20, 40, 80):
        st = Strip(nx)
        fq, ph = modes(st)
        rows = []
        for i in bending_ref:
            wb = np.interp(st.xy[st.mid, 0], x_ref, ref.transverse(pb[:, i]))
            m = [mac(wb, st.transverse(ph[:, j])) for j in range(8)]
            j = int(np.argmax(m))
            rows.append({"beam_mode": i + 1, "beam_hz": float(fb[i]), "strip_mode": j + 1, "strip_hz": float(fq[j]),
                         "ratio": float(fq[j] / fb[i]), "mac": m[j]})
        k, share = linear(st)
        record["strip"][nx] = {"modes": rows, "linear_stiffness": k, "membrane_share": share, "path": path(st)}
        print(f"strip {nx}: modes {[(r['strip_mode'], round(r['ratio'], 4), round(r['mac'], 4)) for r in rows]}, "
              f"k ratio {k / record['beam'][160]['linear_stiffness']:.4f}, membrane share {share:.4f}", flush=True)
    pb160 = record["beam"][160]["path"]
    for nx, v in record["strip"].items():
        v["path_ratio_vs_beam160"] = {key: v["path"][key] / pb160[key] for key in pb160}
        print(f"strip {nx} path ratio", {k: round(r, 4) for k, r in v["path_ratio_vs_beam160"].items()})
    (OUT / "check_strip_mitc4.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
