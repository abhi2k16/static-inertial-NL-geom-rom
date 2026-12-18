"""Exploratory follow-up to explore_strip_mesh.py (post hoc; reads fresh3 only). Run from panel/ with one BLAS thread.

    python explore_strip_mesh_check.py force   96 x 96 equilibria at the 48 x 48 resultant (instead of equal energy) -> strip_mesh/force_96.json
    python explore_strip_mesh_check.py run144  same statics and 400 linear modes as explore_strip_mesh.run on 144 x 144 -> strip_mesh/*_144.*
    python explore_strip_mesh_check.py split   amplitude / frequency split of the linear differences -> strip_mesh/split.json
"""
import json
import sys
import numpy as np
import panel_fast
import explore_strip_mesh as m

OUT = m.OUT


def wide():
    """panel_fast.Assembler builds (row * nf + column) keys in numpy's default int (32 bit on Windows), which overflows for nf > 46,340
    (48 x 48: 11,045 and 96 x 96: 45,125 are safe; 144 x 144: 102,245 is not). The frozen file is not edited: only this process gets
    64-bit indices. Checked on 48 x 48: identical matrix."""
    _, a, _ = m.setup(48)
    k0 = a.tangent(np.zeros(a.n))
    panel_fast.int = np.int64
    _, b, _ = m.setup(48)
    k1 = b.tangent(np.zeros(b.n))
    assert (k0.data == k1.data).all() and (k0.indices == k1.indices).all() and (k0.indptr == k1.indptr).all()
    print("64-bit index check: 48 x 48 matrix identical", flush=True)


def force():
    s, asm, _ = m.setup(96)
    mask, f, K, rows = m.mask_of(s, m.ct.STR), asm.free, asm.tangent(np.zeros(asm.n)), {}
    c48, c96 = (json.loads((OUT / f"statics_{n}.json").read_text()) for n in (48, 96))
    for name in m.cases:
        g = m.load_of(s, [tuple(b) for b in m.meta["cases"][name]["boxes"]])
        p = c48[name]["resultant_N"]
        u = np.zeros(asm.n)
        u[f] = m.factor(K).solve(g[f]) * c96[name]["resultant_N"]
        for lev in np.linspace(c96[name]["resultant_N"], p, 3):
            for _ in range(30):
                r = asm.force(u)[f] - lev * g[f]
                if np.linalg.norm(r) < 1e-8 * lev:
                    break
                u[f] -= m.factor(asm.tangent(u)).solve(r)
            else:
                raise RuntimeError(name)
        e = float(asm.surface_strain(u, mask, m.ct.H)[1] * 1e6)
        rows[name] = {"resultant_N": p, "strain_96_equal_force": e, "strain_96_equal_energy": c96[name]["static_microstrain"],
                      "strain_48": c48[name]["static_microstrain"], "diff_equal_force_pct": 100 * abs(c48[name]["static_microstrain"] / e - 1)}
        print(name, rows[name], flush=True)
    (OUT / "force_96.json").write_text(json.dumps(rows, indent=1))


def split():
    err = lambda x, y: float(100 * np.sqrt(np.mean((x - y)**2)) / np.abs(y).max())
    d = {n: np.load(OUT / f"linear_{n}.npz") for n in (48, 96, 144) if (OUT / f"linear_{n}.npz").exists()}
    h = lambda w, a, r=400: np.cos(2 * np.pi * np.outer(m.t, d[w]["hz"][:r])) @ d[a]["A"][:r, j] * 1e6
    res = {}
    for a, b in ((48, 96), (96, 144), (48, 144)):
        if b not in d:
            continue
        for j, name in enumerate(m.cases):
            ref = h(b, b)
            # index pairing of modes is only meaningful at low index, so the mixed histories use the first 40 modes
            res[f"{a}v{b} {name}"] = {"total": err(h(a, a), ref),
                                      "first40_total": err(h(a, a, 40), h(b, b, 40)),
                                      "first40_frequency_only": err(h(a, b, 40), h(b, b, 40)),
                                      "first40_amplitude_only": err(h(b, a, 40), h(b, b, 40))}
            print(f"{a}v{b}", name, res[f"{a}v{b} {name}"])
    n = sorted(d)
    for i in (0, 5, 11, 24, 39, 99, 199, 319, 399):
        f = [d[k]["hz"][i] for k in n]
        print("mode index", i + 1, [round(x, 2) for x in f], "ratio (48-96)/(96-144)", round((f[0] - f[1]) / (f[1] - f[2]), 2) if len(f) > 2 else "")
    (OUT / "split.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"force": force, "run144": lambda: (wide(), m.run(144)), "split": split}[sys.argv[1]]()
