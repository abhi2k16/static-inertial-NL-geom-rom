"""Post-scoring timing (19 Dec 2026): the load solves of the four Set IV regions, which the frozen metrics step did not charge to screening.
Frozen code is called as it is (panel4_run.pool_amplitudes); output results/panel/explore_fresh3/review/set4_screen_time.json."""
import json, time
import numpy as np
import check_transient as ct
import rule_v3 as v
import panel4_run as p4
t0 = time.process_time()
p = v.rp.Panel(); g = v.rv.strain_gradient(p, v.rv.strain_mask(p))
lam, phi = v.rv.eigsh(p.K, k=400, M=p.M, sigma=0., which="LM", v0=np.random.default_rng(31).normal(size=len(g)))
ext = time.process_time() - t0
sel = p4.selection(); per = {}
for r in "ABCD":
    c = time.process_time()
    v.own_amplitudes(p, dict(g=g, phi=phi[:, np.argsort(lam)]), [tuple(x / 48 for x in sel[r]["box48"])])
    per[r] = time.process_time() - c
out = {"extraction_cpu_s": ext, "load_solve_cpu_s": per, "load_solve_total_cpu_s": sum(per.values())}
(ct.OUT / "explore_fresh3" / "review" / "set4_screen_time.json").write_text(json.dumps(out, indent=1)); print(out)
