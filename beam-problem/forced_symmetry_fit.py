"""Fit a reflection-equivariant static polynomial and replay the aligned loads."""
import json
import forced_pilot as P
from forced_mode1_control import score
import numpy as np


def fit_polynomial(q, labels, scale, parity):
    polynomial = P.M.R.Polynomial(scale, P.M.DEGREES)
    design = P.M.R.monomials(q / scale, polynomial.index)
    monomial_parity = np.concatenate([parity[index].prod(axis=1) for index in polynomial.index])
    coefficients = np.zeros((polynomial.n_terms, len(parity)))
    for sign in (-1, 1):
        terms = monomial_parity == sign
        outputs = parity == sign
        columns = design[:, terms]
        norm = np.sqrt(np.mean(columns**2, axis=0))
        norm[norm == 0] = 1
        penalty = np.sqrt(P.M.RIDGE * len(q)) * np.eye(len(norm))
        system = np.vstack((columns / norm, penalty))
        targets = np.vstack((labels[:, outputs], np.zeros((len(norm), outputs.sum()))))
        solution = np.linalg.lstsq(system, targets, rcond=None)[0]
        coefficients[np.ix_(terms, outputs)] = solution / norm[:, None]
    polynomial.coefficients = coefficients
    return polynomial


def main():
    beam = P.F.FlatBeam()
    op = P.M.Operators(beam)
    basis = np.load(P.ROOT / "results/prospective/predictions/A_basis.npz")
    b, scale = basis["b"], basis["r"]
    reflection = np.where(op.free % 3 == 0, 1., -1.)
    projected = b.T @ op.M @ (reflection[:, None] * b)
    eigenvalues, rotation = np.linalg.eigh((projected + projected.T) / 2)
    parity = np.where(eigenvalues < 0, -1, 1)
    rb = b @ rotation
    mismatch = reflection[:, None] * rb - rb * parity
    reflection_loss = np.sqrt(np.trace(mismatch.T @ op.M @ mismatch))
    # Round the compressed reflection to an involution in the unchanged subspace.
    assert np.max(1 - abs(eigenvalues)) < 0.01, eigenvalues
    q, labels, _ = P.M.samples(op, b, scale, "small", 1)
    stiffness = rb.T @ op.K @ rb
    same_parity = parity[:, None] == parity
    symmetric_stiffness = np.where(same_parity, stiffness, 0)
    z = q @ rotation
    adjusted_labels = labels @ rotation + z @ (stiffness - symmetric_stiffness)
    poly = fit_polynomial(z, adjusted_labels, np.sqrt((scale**2) @ (rotation**2)), parity)

    def restoring_force(x):
        return symmetric_stiffness @ x + poly(x)

    predicted = np.array([restoring_force(x) for x in z])
    reflected = np.array([restoring_force(x * parity) for x in z])
    parity_error = np.max(abs(reflected - predicted * parity))
    assert parity_error < 1e-10 * np.max(abs(predicted))
    projected_modes = rb.T @ op.M @ op.phi
    damping = rb.T @ op.C @ rb
    specs = json.loads((P.OUT / "summary.json").read_text())["cases"]
    controls = P.OUT / "mode1_control"
    report = {"static_sample_count": len(q), "reflection_loss_mass_frobenius": reflection_loss,
              "reduced_reflection_eigenvalues": eigenvalues.tolist(), "parity": parity.tolist(),
              "maximum_force_parity_residual": parity_error,
              "linear_stiffness_relative_adjustment": np.linalg.norm(stiffness-symmetric_stiffness) / np.linalg.norm(stiffness),
              "cases": {}}
    for name in ("aligned_half", "aligned"):
        case = specs[name]
        baseline = json.loads((controls / f"{name}.json").read_text())
        rows = report["cases"][name] = {}
        for steps in (256, 512, 1024):
            history = P.integrate(np.eye(len(parity)), damping, symmetric_stiffness,
                                  restoring_force, projected_modes[:, 1] * case["modal_force"],
                                  projected_modes, case["drive_hz"], steps)
            with np.load(controls / f"{name}_{steps}.npz") as reference:
                fe = reference["fe"]
            rows[str(steps)] = {"symmetry_fit": score(history[:, 0], fe, steps),
                                "original_fit": baseline[str(steps)]["fitted"],
                                "exact_force": baseline[str(steps)]["exact"]}
            np.savez_compressed(controls / f"{name}_symmetry_{steps}.npz", rom=history)
            print(name, steps, rows[str(steps)]["symmetry_fit"], flush=True)
            (controls / "symmetry_fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
