"""Exploratory (post hoc, static and linear, 48 x 48): does the retained size that meets a 1% own-load metric settle as the candidate pool
grows? Same ranking as the load-aware rule (modes 1-40, then largest |A_i|). Run from panel/ with one BLAS thread.
-> results/panel/explore_fresh3/pool_size.json
Also records the static strain captured by the whole pool against the exact linear static solve (no modes), in % of the exact value."""
import json
import numpy as np
from scipy.sparse.linalg import eigsh
import explore_strip_mesh as m
from panel3_set import PAIRS48

N, POOLS = 1200, (200, 300, 400, 600, 800, 1000, 1200)
s, asm, _ = m.setup(48)
f, mask = asm.free, m.mask_of(s, m.ct.STR)
K = asm.tangent(np.zeros(asm.n))
lam, phi = eigsh(K, k=N, M=asm.M, sigma=0.0, which="LM", tol=1e-10)
o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
lin = lambda z: (asm.surface_strain(z, mask, m.ct.H)[..., 1] - asm.surface_strain(-z, mask, m.ct.H)[..., 1]) / 2
G = np.empty(N)
for i in range(0, N, 50):
    z = np.zeros((min(50, N - i), asm.n)); z[:, f] = phi[:, i:i + 50].T
    G[i:i + 50] = lin(z)
lu, out = m.factor(K), {"hz": {str(P): float(np.sqrt(lam[P - 1]) / 2 / np.pi) for P in POOLS}}
old = np.load(m.OUT / "linear_48.npz")["A"]
for first, boxes, _, group in PAIRS48:
    p = m.load_of(s, [tuple(x / 48 for x in b) for b in boxes])[f]
    u = np.zeros(asm.n); u[f] = lu.solve(p)
    exact, A = float(lin(u)), G * (phi.T @ p) / lam
    if first in (33, 37):
        assert np.allclose(np.abs(A[:400]), np.abs(old[:, (33, 37).index(first)]), rtol=1e-5, atol=1e-12)
    rows = {}
    for P in POOLS:
        a = np.abs(A[:P]); order = np.r_[np.arange(40), 40 + np.argsort(-a[40:], kind="stable")]
        e = 100 * np.sqrt(np.maximum(0, 1 - np.cumsum(A[order]**2) / np.sum(A[:P]**2)))
        rows[P] = {"size_1pct": max(40, int(np.argmax(e <= 1) + 1)), "metric_L64": float(e[63]), "metric_L96": float(e[95]),
                   "pool_static_error_pct": float(100 * abs(A[:P].sum() / exact - 1)),
                   "outside_pool_pct": float(100 * np.sqrt(np.sum(A[P:]**2) / np.sum(A**2)))}
    out[f"R{first}"] = {"group": group, "pools": rows}
    print(f"R{first}", group, "| size", [rows[P]["size_1pct"] for P in POOLS], "| L64", [round(rows[P]["metric_L64"], 2) for P in POOLS],
          "| L96", [round(rows[P]["metric_L96"], 2) for P in POOLS], "| outside", [round(rows[P]["outside_pool_pct"], 2) for P in POOLS],
          "| static", [round(rows[P]["pool_static_error_pct"], 2) for P in POOLS], flush=True)
(m.OUT.parent / "pool_size.json").write_text(json.dumps(out, indent=1))
