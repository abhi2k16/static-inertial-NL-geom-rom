"""Post hoc linear mode-pool sensitivity on R33-R48. Run from panel/."""
import json
import numpy as np
import rule_v3 as v

def main():
    p = v.rp.Panel()
    g = v.rv.strain_gradient(p, v.rv.strain_mask(p))
    lam, phi = v.rv.eigsh(p.K, k=400, M=p.M, sigma=0., which='LM', v0=np.random.default_rng(31).normal(size=len(g)))
    phi = phi[:, np.argsort(lam)]
    result = {}
    for foot, boxes in v.footprints().items():
        a = v.own_amplitudes(p, dict(g=g, phi=phi), boxes)
        old = np.array(json.loads((v.MODELS3 / f'L_{foot}_model.json').read_text())['modes_used']) - 1
        row = {}
        for n in (200,300,400):
            keep = np.r_[np.arange(40),v.aware_rank(a[:n])[:24]]
            if n == 200:
                assert set(old)==set(keep), foot
            row[n] = dict(original_pct=v.missed_pct(a[:n],old), reranked_pct=v.missed_pct(a[:n],keep),
                          new_modes=(np.setdiff1d(keep,old)+1).tolist(),
                          reranked96_pct=v.missed_pct(a[:n],np.r_[np.arange(40),v.aware_rank(a[:n])[:56]]))
        result[foot]=row
        print(foot,row,flush=True)
    out = v.ct.OUT / 'explore_fresh3'
    out.mkdir(exist_ok=True)
    (out/'pool_sensitivity.json').write_text(json.dumps(dict(exploratory=True,description='Linear omitted strain metric only. No nonlinear refitting or scoring.',footprints=result),indent=2))
if __name__=='__main__':
    main()
