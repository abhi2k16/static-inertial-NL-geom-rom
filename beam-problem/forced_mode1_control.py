"""Paired-force and exact Galerkin controls for the aligned beam pilot.

Run once per load with `python forced_mode1_control.py aligned_half` or
`python forced_mode1_control.py aligned`. The 256-step FE and fitted histories
come from forced_pilot.py. Finer FE references and fitted histories are rerun.
The stable expression for axial extension avoids cancellation under projection.
NPZ arrays are mass-normalized mode-1 displacements at uniform drive phases,
including the initial state and the end of cycle 160.
"""
import argparse
import json
import forced_pilot as P
import numpy as np


def internal(x):
    return P.beam_force(x, stable_extension=True)


def paired(q, b, op, fit):
    # Reflect transverse displacement and rotation, preserving axial displacement.
    sign = np.where(op.free % 3 == 0, 1., -1.)
    mproj = b.T @ op.M
    phi = op.phi[:, 0]
    direction = mproj @ phi
    rows = []
    for x in q:
        u = b @ x
        mirrored = sign * u
        y = mproj @ mirrored
        defect = mirrored - b @ y
        base = phi @ internal(u)
        physical = phi @ internal(mirrored)
        projected = phi @ internal(b @ y)
        rows.append([base, physical, projected, direction @ fit(x), direction @ fit(y),
                     np.sqrt((defect @ op.M @ defect)/(u @ op.M @ u))])
    arr = np.array(rows)
    base, physical, projected, fitted, fitted_mirror, defect = arr.T
    scale = max(abs(base))
    result = {"mode1_peak_force": scale, "max_relative_reflection_projection_loss": max(defect)}
    for label, even in (("physical", (base+physical)/2), ("projected", (base+projected)/2),
                        ("fitted", (fitted+fitted_mirror)/2),
                        ("fit_minus_exact", (fitted+fitted_mirror-base-projected)/2)):
        result[label] = {"mean_even_force": np.mean(even),
                         "max_even_pct_peak": 100*max(abs(even))/scale}
    return result


def score(q, fe, steps):
    err = q-fe
    peak = max(abs(fe))
    late = slice(-10*steps-1, -1)
    return {"history_error_pct": 100*max(abs(err))/peak,
            "signed_offset_pct": 100*np.mean(err[late])/peak,
            "signed_offset": np.mean(err[late]), "FE_peak": peak, "FE_mean": np.mean(fe[late])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["aligned_half", "aligned"])
    case = parser.parse_args().case
    out = P.OUT / "mode1_control"
    out.mkdir(exist_ok=True)
    beam = P.F.FlatBeam()
    op = P.M.Operators(beam)
    basis = np.load(P.ROOT / "results/prospective/predictions/A_basis.npz")
    b = basis["b"]
    _, poly, kr, _, _ = P.D.fit(op, b, basis["r"], 1)
    fit = lambda q: kr @ q + poly(q)
    exact = lambda q: b.T @ internal(b @ q)
    proj = op.M @ op.phi
    spec = json.loads((P.OUT/"summary.json").read_text())["cases"][case]
    frequency = spec["drive_hz"]
    load = proj[:, 1]*spec["modal_force"]
    reduced = np.eye(b.shape[1]), b.T @ op.C @ b, kr
    report = {}
    for steps in (256, 512, 1024):
        coords = P.integrate(*reduced, exact, b.T @ load, reduced[0], frequency, steps)
        exact_q = coords @ (b.T @ proj[:, 0])
        if steps == 256:
            archive = np.load(P.OUT / (case+".npz"))
            fe, fitted = archive["fe"][:, 0], archive["rom"][:, 0]
        else:
            fe = P.integrate(op.M, op.C, op.K, internal, load, proj[:, :1], frequency, steps)[:, 0]
            fitted = P.integrate(*reduced, fit, b.T @ load, b.T @ proj[:, :1], frequency, steps)[:, 0]
        row = {"exact": score(exact_q, fe, steps), "fitted": score(fitted, fe, steps),
               "paired": paired(coords[-10*steps-1:-1:steps//32], b, op, fit)}
        if steps > 256:
            row["FE_refinement"] = score(prev_fe, fe[::2], steps//2)
        prev_fe = fe
        report[str(steps)] = row
        np.savez_compressed(out/f"{case}_{steps}.npz", fe=fe, fitted=fitted, exact=exact_q)
        (out/f"{case}.json").write_text(json.dumps(report, indent=2)+"\n")
        print(case, steps, row["exact"], row["fitted"], flush=True)


if __name__ == "__main__":
    main()
