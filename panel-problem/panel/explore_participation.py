"""Post hoc comparison on Set III. Run from panel/ with one BLAS thread.
Only a linear eigensolve and saved modal sums. No nonlinear simulations.
"""
import json
import numpy as np
from scipy.sparse.linalg import eigsh
import explore_strip_mesh as mesh
from panel3_set import PAIRS48

def main():
    path = mesh.OUT.parent / "screen_mesh"
    s, asm, _ = mesh.setup(48)
    f = asm.free
    K = asm.tangent(np.zeros(asm.n))
    lam, phi = eigsh(K, k=200, M=asm.M, sigma=0., which="LM", ncv=300,
                     v0=np.random.default_rng(31).normal(size=len(f)), tol=1e-10)
    idx = lam.argsort()
    lam, phi = lam[idx], phi[:, idx]
    np.testing.assert_allclose(phi.T @ (asm.M @ phi), np.eye(200), atol=1e-8)
    mode_norm = np.linalg.norm(phi, axis=0)
    mask = mesh.mask_of(s, mesh.ct.STR)
    gphi = np.zeros(200)
    for j in range(0, 200, 8):
        z = np.zeros((8, asm.n))
        z[:, f] = phi[:, j:j+8].T
        gphi[j:j+8] = (asm.surface_strain(z, mask, mesh.ct.H)[:,1] -
                        asm.surface_strain(-z, mask, mesh.ct.H)[:,1])/2
    out = dict(exploratory=True, mesh=48, pool=200, fixed=40, additional=24,
               normalization="SI nodal displacements and rotations, mass normalized",
               regions={})
    for first, boxes, _, _ in PAIRS48:
        name = f"R{first}"
        load = mesh.load_of(s, [tuple(x/48 for x in b) for b in boxes])[f]
        q = (phi.T @ load)/lam
        with np.load(path / f"A_48_{name}.npz") as d:
            A, l = d["A"], d["lam"]
            np.testing.assert_allclose(lam, l[:200], rtol=1e-7)
            np.testing.assert_allclose(gphi*q, A[:200], rtol=1e-5, atol=abs(A).max()*1e-8)
            original = np.flatnonzero(d["load_aware"])
        C = np.cos(np.outer(mesh.t, np.sqrt(l[:200])))
        full = C @ A[:200]
        stats = {}
        for tag, score in dict(smpf=abs(q)*mode_norm, amplitude=abs(q), strain=abs(gphi*q)).items():
            selected = 40 + np.argsort(-score[40:], kind="stable")[:24]
            keep = np.r_[np.arange(40),selected]
            if tag=="strain":
                np.testing.assert_array_equal(np.sort(keep),original)
            miss = np.ones(400, bool)
            miss[keep] = False
            e = C @ (A[:200]*miss[:200])
            def metric(n):
                return 100*np.linalg.norm(A[:n]*miss[:n])/np.linalg.norm(A[:n])
            stats[tag] = dict(additional_modes=(selected+1).tolist(), indicator=metric(200),
                              relative_to_400=metric(400), rms_share=100*np.linalg.norm(e)/np.linalg.norm(full),
                              peak_scaled=100*np.sqrt(np.mean(e**2))/abs(full).max())
        out["regions"][name] = stats
        print(name,*(f"{d['indicator']:.3f}/{d['peak_scaled']:.3f}" for d in stats.values()))
    for k in ['smpf','amplitude','strain']:
        print(k, {key:float(np.median([d[k][key] for d in out['regions'].values()]))
                  for key in ['indicator','rms_share','peak_scaled','relative_to_400']})
    (path/'participation_comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__ == "__main__":
    main()

