"""Exploratory beam forcing from rest. Run with the project's FE Python environment."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import json
import argparse
from pathlib import Path
import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
import flatbeam as F
import stage3_m2 as M
import stage3_m2_duals as D

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "forced_pilot"
CYCLES = 160


@njit
def beam_force(x, stable_extension=False):
    """Straight mesh specialization of Beam2DCorotational.internal_force."""
    u = np.zeros(len(x) + 6)
    u[3:-3] = x
    f = np.zeros_like(u)
    le = F.LENGTH / F.N_ELEMENTS
    for j in range(0, len(u) - 3, 3):
        dx = le + u[j+3] - u[j]
        dy = u[j+4] - u[j+1]
        length = np.hypot(dx, dy)
        angle = np.arctan2(dy, dx)
        a, b = u[j+2] - angle, u[j+5] - angle
        left = F.YOUNG * F.INERTIA / le * (4*a + 2*b)
        right = F.YOUNG * F.INERTIA / le * (2*a + 4*b)
        extension = length-le
        if stable_extension:
            du = u[j+3] - u[j]
            extension = (du*(2*le+du) + dy*dy)/(length+le)
        axial = F.YOUNG * F.AREA * extension / le
        shear = (left+right) / length
        fx = (dx*axial + dy*shear) / length
        fy = (dy*axial - dx*shear) / length
        f[j] -= fx
        f[j+1] -= fy
        f[j+2] += left
        f[j+3] += fx
        f[j+4] += fy
        f[j+5] += right
    return f[3:-3]


def integrate(m, c, k, internal, load, observe, frequency, steps):
    """Average-acceleration Newmark, modified Newton, smoothly ramped sine load."""
    dt = 1 / (frequency * steps)
    a_scale, v_scale = 4 / dt**2, 2 / dt
    factor = cho_factor(k + a_scale*m + v_scale*c)
    x = np.zeros(len(load))
    v, a = x.copy(), x.copy()
    history = np.zeros((CYCLES*steps+1, observe.shape[1]))
    for i in range(1, len(history)):
        cycle = i / steps
        ramp = (1 - np.cos(np.pi * min(1, cycle/20))) / 2
        force = ramp * np.sin(2*np.pi*cycle) * load
        pred = x + dt*v + dt**2*a/4
        vel = v + dt*a/2
        x = pred.copy()
        for _ in range(35):
            a = a_scale * (x-pred)
            v = vel + dt*a/2
            residual = force - internal(x) - m@a - c@v
            if np.linalg.norm(residual, np.inf) < 2e-8:
                break
            x += cho_solve(factor, residual, check_finite=False)
        else:
            raise RuntimeError(f"Newmark did not converge at cycle {cycle}")
        history[i] = x @ observe
    return history


def harmonic(q, steps, harmonic_order, end_cycle, window=10):
    stop = end_cycle*steps
    sample = np.arange(stop-window*steps, stop)
    return 2*np.mean(q[sample] * np.exp(-2j*np.pi*harmonic_order*sample/steps))


def metrics(q, steps):
    result = {}
    for label, col, order in (("drive", 1, 1), ("receiver", 2, 3)):
        amplitudes = [harmonic(q[:, col], steps, order, n) for n in (10, 40, 140, 150, 160)]
        final = amplitudes[-1]
        result[label] = dict(amplitude=abs(final), phase_deg=np.angle(final, deg=True),
                              first_ten_amplitude=abs(amplitudes[0]),
                              cycle40_amplitude=abs(amplitudes[1]),
                              last_window_change_pct=100*abs(final-amplitudes[-2])/abs(final))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine-aligned", action="store_true",
                        help="Run the aligned point at 512 and 1024 steps per cycle.")
    refine = parser.parse_args().refine_aligned
    OUT.mkdir(exist_ok=True)
    beam = F.FlatBeam()
    op = M.Operators(beam)
    basis = np.load(ROOT / "results/prospective/predictions/A_basis.npz")
    b = basis["b"]
    assert b.shape[1] == 10 and np.allclose(b.T@op.M@b, np.eye(10), atol=1e-8)
    _, poly, kr, _, _ = D.fit(op, b, basis["r"], 1)
    proj = op.M @ op.phi
    test = b @ (basis["r"] * np.random.default_rng(12).uniform(-0.4, 0.4, 10))
    force_rel = np.linalg.norm(beam_force(test)-op.internal(test))/np.linalg.norm(op.internal(test))
    assert force_rel < 1e-8
    f3, f5 = beam.frequencies[[2,4]]
    cases = [("native_drive", f3, 1., 1.), ("aligned_half", f5/3, 1., 0.5),
             ("aligned", f5/3, 1., 1.), ("detuned_low", f5/3, 0.95, 1.),
             ("detuned_high", f5/3, 1.05, 1.)]
    report = dict(native_hz=[f3,f5], modal_load=(op.phi.T@proj[:,1]).tolist(),
                  fe_force_check=force_rel, cycles=CYCLES, cases={})
    for name, frequency, ratio, strength in cases:
        if refine and name != "aligned":
            continue
        omega = 2*np.pi*frequency
        # Set the same target linear mode-3 amplitude in both frequency configurations.
        modal_force = strength * 0.45*np.sqrt(2*F.E0/beam.lam[1])*abs(
            beam.lam[1] - omega**2 + 1j*omega*(F.ALPHA+F.BETA*beam.lam[1]))
        p = proj[:,1] * modal_force
        r5 = proj[:,2]
        delta = (ratio**2-1)*beam.lam[2]
        shift = delta*np.outer(r5,r5)
        shift_r = b.T@shift@b
        entry = dict(drive_hz=frequency, receiver_frequency_factor=ratio, modal_force=modal_force)
        for steps in ((512, 1024) if refine else (128, 256)):
            fe = integrate(op.M, op.C, op.K+shift, lambda x: beam_force(x)+r5*(delta*(r5@x)),
                           p, proj, frequency, steps)
            rom = integrate(np.eye(10), b.T@op.C@b, kr+shift_r, lambda x: (kr+shift_r)@x+poly(x),
                            b.T@p, b.T@proj, frequency, steps)
            entry[str(steps)] = dict(FE=metrics(fe, steps), ROM=metrics(rom, steps))
            if steps == 256:
                np.savez_compressed(OUT / (name+".npz"), time=np.arange(len(fe))/(frequency*steps),
                                    fe=fe, rom=rom)
        report["cases"][name] = entry
        print(name, entry[str(steps)], flush=True)
    filename = "aligned_refinement.json" if refine else "summary.json"
    (OUT/filename).write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
