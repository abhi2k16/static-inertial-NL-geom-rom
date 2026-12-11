"""Time-step gate on the check release (protocol_panel.md Section 6). Reads only that release's references.

    python panel_r4_gate.py <set> <case> <k_coarse> <k_fine>   -> results/panel/<set>/reference/gate_<case>_k<kc>_k<kf>.json

Compared outputs: top-surface patch e_yy and the coordinates of FE modes 1-6 (the six lowest linear modes of the 48 x 48 model, as stored
in the reference files). Own-peak RMS difference with the finer step as reference, on the common 15.625 us grid (the grids must be equal).
A modal coordinate is weak if sqrt(lambda_i) x its peak < 1e-3 of the largest such value (excluded from the gate, listed). Gate: e_yy and
every non-weak modal coordinate below 0.1%.
"""
import json
import sys

import numpy as np

import panel_cases as pc


def gate(which, case, kc, kf):
    d = pc.set_dir(which) / "reference"
    a, b = np.load(d / f"ref_{case}_k{kc}.npz"), np.load(d / f"ref_{case}_k{kf}.npz")
    if a["t"].shape != b["t"].shape or not np.allclose(a["t"], b["t"], rtol=0, atol=1e-12):
        raise SystemExit("output grids differ")
    own = lambda x, ref: float(100 * np.sqrt(np.mean((x - ref)**2)) / np.abs(ref).max())
    w = np.sqrt(b["lam"]) * np.abs(b["q"]).max(axis=0)
    weak = (w < 1e-3 * w.max()).tolist()
    modal = [own(a["q"][:, i], b["q"][:, i]) for i in range(b["q"].shape[1])]
    e = own(a["strain"][:, 1], b["strain"][:, 1])
    rec = {"case": case, "k_coarse": kc, "k_fine": kf, "e_yy_pct": e, "fe_modes": [1, 2, 3, 4, 5, 6], "modal_pct": modal, "weak": weak,
           "pass": bool(e < 0.1 and all(m < 0.1 for m, wk in zip(modal, weak) if not wk))}
    (d / f"gate_{case}_k{kc}_k{kf}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)
    return rec


if __name__ == "__main__":
    gate(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
