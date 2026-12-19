"""Post-scoring bookkeeping for the manuscript (19 Dec 2026): counts of the Set IV candidate survey by width and indicator. Reads frozen
files only (panel4_select.candidates, the universal modes); writes results/panel/explore_fresh3/review/set4_survey.json. Candidates here
include the broad family that the frozen selection excluded: rectangles w in {2,4,6,10} x h in {2,4,6,10,16}, same exclusions."""
import json
import numpy as np
import check_transient as ct
import explore_review_static as es
import explore_strip_mesh as m
from panel2_set import overlaps
import panel4_select as sel
import panel2_set as p2
from preflight import PAIRS as P1
from panel3_set import PAIRS48


def candidates_all():
    old = {tuple(tuple(round(x * 48) for x in b) for b in boxes) for _, boxes, _ in P1 + p2.PAIRS}
    old |= {tuple(tuple(b) for b in boxes) for _, boxes, _, _ in PAIRS48}
    cells = {(i * 48 // n, (i + 1) * 48 // n, j * 48 // n, (j + 1) * 48 // n) for n in (6, 12) for i in range(n) for j in range(n)}
    out = []
    for w in (2, 4, 6, 10):
        for h in (2, 4, 6, 10, 16):
            for x in range(8, 41 - w, 4):
                for y in range(8, 41 - h, 4):
                    b = (x, x + w, y, y + h)
                    if b in cells or (b,) in old or overlaps(tuple(v / 48 for v in b), ct.STR):
                        continue
                    out.append(b)
    return out


s, asm, lam, phi, G = es.modes(400)
v, _ = es.bases()
keep = np.zeros(400, bool); keep[v] = True
rows = []
for b in candidates_all():
    A = G * (phi.T @ m.load_of(s, [tuple(x / 48 for x in b)])[asm.free]) / lam
    rows.append({"box48": b, "short": min(b[1] - b[0], b[3] - b[2]), "N400": float(100 * np.sqrt((A[~keep] ** 2).sum() / (A ** 2).sum()))})
narrow = [r for r in rows if r["short"] == 2]; broad = [r for r in rows if r["short"] >= 4]
out = {"n_candidates": len(rows), "narrow": len(narrow), "broad": len(broad), "narrow_flagged": sum(r["N400"] > 1 for r in narrow),
       "broad_flagged": sum(r["N400"] > 1 for r in broad), "max_broad_pct": max(r["N400"] for r in broad)}
(ct.OUT / "explore_fresh3" / "review" / "set4_survey.json").write_text(json.dumps(out, indent=1))
print(out)
