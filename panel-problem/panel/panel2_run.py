"""Guarded runners for the second panel protocol: frozen first-protocol scripts applied to the set "fresh2" only after panel2.sha256
verifies (protocol_panel2.md Sections 6-7).

    python panel2_run.py reference <case> [k=4]           -> panel_references.main("fresh2", case, k)
    python panel2_run.py gate <case> <k_coarse> <k_fine>  -> panel_r4_gate.gate("fresh2", ...)
    python panel2_run.py baseline <A|B>                   -> panel_arms.predict(arm, results/panel/models, "fresh2")
                                                             (frozen first-protocol models; reported baselines, no decision)
"""
import sys

import freeze_panel2

if __name__ == "__main__":
    freeze_panel2.require()
    if sys.argv[1] == "reference":
        import panel_references
        panel_references.main("fresh2", sys.argv[2], *(int(x) for x in sys.argv[3:4]))
    elif sys.argv[1] == "gate":
        import panel_r4_gate
        panel_r4_gate.gate("fresh2", sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        import check_transient as ct
        import panel_arms
        panel_arms.predict(sys.argv[2], ct.OUT / "models", "fresh2")
