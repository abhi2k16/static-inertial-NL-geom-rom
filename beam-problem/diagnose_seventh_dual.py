"""Geometry of the two directions that remove the E5/E8 misses (post hoc, 11 Dec 2026; no FE time integration, no new static solve).

    python diagnose_seventh_dual.py

Compares (a) the direction that exact mode 7 adds to the six-dual M2 basis (static-range variant, results/stage3/m2_static/data.npz) with
(b) the seventh dual chosen by the static validation rule (results/stage3/m2_duals/bases.npz, b7 column 9). Both are mass-normalized after
M-orthogonalization against the nine-coordinate basis. Reported per direction: mass shares of axial, transverse and rotational DOFs (diagonal
blocks of M over the direction's mass), Rayleigh frequency sqrt(x'Kx / x'Mx) / 2 pi, and the mass-weighted cosine between the two.
Outputs results/diagnosis/seventh_dual.json and .npz (the free-DOF vectors, for the paper figure).
"""
import json
from pathlib import Path

import numpy as np
import scipy.linalg as sl

import flatbeam as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "diagnosis"


def main():
    beam = F.FlatBeam()
    free = beam.free
    M, K = beam.M[np.ix_(free, free)], beam.K[np.ix_(free, free)]
    w, v = sl.eigh(K, M, subset_by_index=[0, 7])
    phi7 = v[:, 6] / np.sqrt(v[:, 6] @ M @ v[:, 6])
    b9 = np.load(HERE / "results" / "stage3" / "m2_static" / "data.npz")["basis"]
    b7 = np.load(HERE / "results" / "stage3" / "m2_duals" / "bases.npz")["b7"]
    assert np.allclose(b7[:, :9], b9)
    kind = np.array([i % 3 for i in free])

    def added(x):
        x = x - b9 @ (b9.T @ M @ x)
        return x / np.sqrt(x @ M @ x)

    def describe(x):
        shares = [float(x[kind == t] @ M[np.ix_(kind == t, kind == t)] @ x[kind == t]) for t in (0, 1, 2)]
        return {"mass_share_axial_transverse_rotation": shares, "rayleigh_khz": float(np.sqrt(x @ K @ x) / (2 * np.pi) / 1e3)}

    mode7_dir, dual7 = added(phi7), added(b7[:, 9])
    record = {
        "mode7_hz": float(np.sqrt(w[6]) / (2 * np.pi)),
        "mode7_added_direction": describe(mode7_dir),
        "seventh_dual": describe(dual7),
        "cosine_between": float(abs(mode7_dir @ M @ dual7)),
        "seventh_dual_overlap_with_mode7": float(abs(phi7 @ M @ dual7)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "seventh_dual.json").write_text(json.dumps(record, indent=2) + "\n")
    np.savez(OUT / "seventh_dual.npz", free=free, phi7=phi7, mode7_dir=mode7_dir, dual7=dual7, modes=v[:, :7])
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
