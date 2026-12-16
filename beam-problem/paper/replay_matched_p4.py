"""Reconstruct P4 curves for plotting from locked parameters. No fitting or timing charges."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import flatbeam as F
import matched7_g as G
import numpy as np


def main():
    k = G.Kind("G")
    k.require()
    G.verify_seal(k)
    beam = F.FlatBeam()
    op = G.M.Operators(beam)
    models, record = G.models(op, beam.lam)
    shares, signs, level = G.S1.PURCHASES["P4"]
    start = dict(shares=shares, signs=(*signs, 1), level=level)
    target = G.S1.purchased("P4", beam)["q"]
    traces = {}
    for arm, stage in zip(G.ARMS, ("before", "after")):
        run = G.X.run(models[arm, 1], beam, start, F.WINDOW)
        assert run["status"] == "ok"
        traces[arm] = run["q"][:, :3]
        errors = G.X.own_peak_pct(traces[arm], target)
        np.testing.assert_allclose(errors, record["seeds"]["1"]["own_peak_pct_" + stage], atol=1e-9, rtol=0)
        print(arm, errors, flush=True)
    np.savez_compressed(HERE / "figures" / "matched_p4_replay.npz", **traces)


if __name__ == "__main__":
    main()
