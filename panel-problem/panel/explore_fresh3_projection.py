"""Exploratory, post hoc (16 Dec 2026): static representation error of candidate bases on the R33-R48 FE states. No ROM fit, no scoring.

The k = 6 references saved the full FE displacement at t = 0, 2.5, ..., 20 ms (start state + segment checkpoints). Each state is
projected onto a basis exactly as a prediction's initial state is (transverse mass projection, condensed in-plane field); the patch
e_yy of the projected state minus that of the FE state is the part of the error the basis alone causes. The actual L64 and V96
prediction errors at the same instants are listed next to it. All in % of the FE full-history peak e_yy.
Writes results/panel/explore_fresh3/projection.json. Run from panel/: python explore_fresh3_projection.py
"""
import json

import numpy as np

import condensed_rom as cr
import panel_arms as pa
import panel_cases as pc
import rule_v3 as v

CASES = [f"R{i}" for i in range(33, 49)]
D = pc.set_dir("fresh3")


def main():
    p = v.rp.Panel()
    mask = v.rv.strain_mask(p)
    g = v.rv.strain_gradient(p, mask)
    lam, phi = v.rv.eigsh(p.K, k=400, M=p.M, sigma=0., which="LM", v0=np.random.default_rng(31).normal(size=len(g)))
    o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
    xy = p.s.mesh.nodes
    xs, ys = np.unique(np.round(xy[:, 0], 9)), np.unique(np.round(xy[:, 1], 9))
    ix, iy = np.searchsorted(xs, np.round(xy[:, 0], 9)), np.searchsorted(ys, np.round(xy[:, 1], 9))
    waves = {}
    for m in (64, 200, 250, 252, 258, 320, 353, 354, 400):
        U = np.zeros(p.asm.n); U[p.f] = phi[:, m - 1]
        W = np.zeros((len(xs), len(ys))); W[ix, iy] = U[2::5]
        half = lambda a: int(1 + np.median([(np.diff(np.sign(r[np.abs(r) > 0.05 * np.abs(r).max()])) != 0).sum()
                                           for r in a if np.abs(r).max() > 0.3 * np.abs(a).max()]))
        waves[m] = {"half_waves_x": half(W.T), "half_waves_y": half(W), "hz": float(np.sqrt(lam[m - 1]) / 2 / np.pi)}
    print(json.dumps(waves), flush=True)
    states, _ = pc.load("fresh3")
    base40 = np.arange(40)
    Vset = v.v_modes_used()
    V96set = np.array(json.loads((v.MODELS3 / "V96_model.json").read_text())["modes_used"]) - 1
    out, cache = {}, {}

    def cond(keep):
        key = tuple(keep)
        if key not in cache:
            cache[key] = cr.Condensed(p, phi[:, keep])
        return cache[key]

    for foot, boxes in v.footprints().items():
        a = v.own_amplitudes(p, dict(g=g, phi=phi), boxes)
        rk = lambda n, r: np.r_[base40, v.aware_rank(a[:n])[:r - 40]]
        sets = {"V64": Vset, "V96": V96set, "L64_200": rk(200, 64), "L64_400": rk(400, 64), "L96_200": rk(200, 96), "L96_400": rk(400, 96),
                "L128_400": rk(400, 128), "all200": np.arange(200), "all400": np.arange(400)}
        for case in (foot, f"R{int(foot[1:]) + 1}"):
            ref = np.load(D / "reference" / f"ref_{case}_k6.npz")["strain"][:, 1]
            peak = np.abs(ref).max()
            U = [states[case]] + [np.load(D / "reference" / "seg" / f"{case}_k6_s{j}_ck.npz")["u"] for j in range(8)]
            X = np.array([u[p.f] for u in U])
            idx = np.arange(0, 1281, 160)
            fe = pa.outputs(p, X, mask)[0][:, 1]
            assert np.abs(fe - ref[idx]).max() < 1e-9 * peak, case
            row = {"proj": {}, "pred": {}}
            for name, keep in sets.items():
                cm = cond(keep)
                assert cm.T.shape[1] == len(keep), (name, cm.T.shape)
                P = np.array([cm.field(cm.T.T @ (cm.Mtt @ x[cm.it])) for x in X])
                row["proj"][name] = (100 * (pa.outputs(p, P, mask)[0][:, 1] - fe) / peak).tolist()
            for arm in ("L", "V96"):
                s = np.load(D / "pred" / f"pred_{arm}_{case}.npz")["strain"][:, 1]
                row["pred"][arm] = (100 * (s[idx] - ref[idx]) / peak).tolist()
            out[case] = row
            rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
            print(case, "rms9", {n: round(rms(e), 2) for n, e in row["proj"].items()}, "| t0", {n: round(e[0], 2) for n, e in row["proj"].items()},
                  "| pred rms9", {n: round(rms(e), 2) for n, e in row["pred"].items()}, "pred t0", round(row["pred"]["L"][0], 2), flush=True)
        for k in [k for k in cache if k not in (tuple(Vset), tuple(V96set), tuple(range(200)), tuple(range(400)))]:
            del cache[k]
    (v.ct.OUT / "explore_fresh3" / "projection.json").write_text(json.dumps(
        {"exploratory": True, "definition": __doc__, "times_ms": [2.5 * i for i in range(9)], "mode_waves": waves, "cases": out}, indent=1))


if __name__ == "__main__":
    main()
