"""Post-hoc, exploratory (13 Dec 2026): what the M2 + P4 correction was asked to fit (stage3_m2_hybrid.py, unchanged).

    python posthoc_hybrid.py

For the P4 samples and each seed's M2, the label a_FE - a_M2 is formed with projected FE duals and with M2's static dual equilibrium, and
with a_FE taken (i) from fourth-order differences, as run, and (ii) from the FE force at the saved field, -c q' - Phi' f(u). Reported:
label size, the part of the label a degree 1-3 polynomial in the six bending coordinates does not reproduce on its own training samples,
and the label power above 3 kHz. Output: results/posthoc/hybrid.json.
"""
import json
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import rom as R
import stage1 as S1
import stage3_m2 as M
import stage3_m2_hybrid as H

HERE = Path(__file__).resolve().parent
SPLIT_HZ = 3000.0


def rms(x):
    return np.sqrt(np.mean(x**2, axis=0))


def high_fraction(x):
    power = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0))**2
    f = np.fft.rfftfreq(len(x), R.EVERY * R.OUTPUT_STEP)
    return power[f > SPLIT_HZ].sum(axis=0) / power.sum(axis=0)


def main():
    op = M.Operators(F.FlatBeam())
    d = np.load(H.DATA)
    b, r = d["basis"], d["ranges"]
    p = S1.purchased(H.PURCHASE, op.beam)
    qb, vb, a_fd, u = R.samples([p], 0.0)
    damping = op.phi.T @ op.C @ op.phi
    a_force = np.array([-(damping @ v) - op.phi.T @ op.internal(x) for x, v in zip(u, vb)])
    projected = u @ (op.M @ b)
    v9 = np.hstack([vb, np.zeros((len(vb), b.shape[1] - 3))])
    record = {"difference_vs_force_acceleration_rel": (rms(a_fd - a_force) / rms(a_force)).tolist(), "seeds": {}}
    for seed in M.SEEDS:
        q, theta = d[f"q_{H.BUDGET}_{seed}"], d[f"theta_{H.BUDGET}_{seed}"]
        base, _ = M.model(op, b, r, q, theta)
        out = {}
        for tag in ("projected", "equilibrium"):
            q9 = projected.copy()
            if tag == "equilibrium":
                q9[:, 3:], _ = H.dual_equilibrium(op, b, r, q, theta, q9[:, :3], q9[:, 3:])
            m2 = np.array([base.acceleration(x, v)[:3] for x, v in zip(q9, v9)])
            x = np.hstack([q9[:, :3], vb])
            for source, a in (("differences", a_fd), ("force", a_force)):
                label = a - m2
                fit = R.fit_discrepancy(x, label, S1.FIRST_RIDGE)
                out[f"{tag} | {source}"] = {"label_over_a": (rms(label) / rms(a)).tolist(),
                                           "unfitted_fraction": (rms(label - fit(x)) / rms(label)).tolist(),
                                           "label_power_above_3kHz": high_fraction(label).tolist()}
        record["seeds"][seed] = out
    out_dir = HERE / "results" / "posthoc"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hybrid.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print("FD vs force acceleration", record["difference_vs_force_acceleration_rel"])
    for k, v in record["seeds"][1].items():
        print(k, {n: [float(f"{t:.3g}") for t in x] for n, x in v.items()})


if __name__ == "__main__":
    main()
