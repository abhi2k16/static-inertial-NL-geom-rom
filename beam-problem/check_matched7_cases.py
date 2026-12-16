"""Static feasibility and release-list checks only. No prediction, integration or file writes."""
import ast
import json
from pathlib import Path

import flatbeam as F
import numpy as np

ROOT = Path(__file__).resolve().parent


def existing(filename, key):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8-sig"))
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == key)


def part(shares, signs, level):
    assert len(shares) == len(signs) == 3 and set(signs) <= {"+", "-"}
    assert min(shares) >= 0 and abs(sum(shares) - 1) < 1e-12 and level > 0
    return dict(shares=shares, signs=[1 if c == "+" else -1 for c in signs], level=level)


def case(row):
    assert len(row) in (3, 6)
    result = part(*row[:3])
    if len(row) == 6:
        result["velocity"] = part(*row[3:])
    return result


def main():
    data = json.loads((ROOT / "matched7_cases.json").read_text())
    beam = F.FlatBeam()
    seen = {}
    for source, key in [("stage1.py", "PURCHASES"), ("stage3.py", "EVALUATION"),
                        ("prospective.py", "FRESH")]:
        for name, (shares, signs, level, *velocity) in existing(source, key).items():
            old = dict(shares=shares, signs=tuple(signs[:2]) + (signs[2] if len(signs)==3 else 1,), level=level)
            if velocity and velocity[0]:
                old["velocity"] = dict(zip(("shares", "signs", "level"), velocity[0]))
            seen[name] = beam.case_state(old)
    assert len(seen) == 44
    assert set(data["development"]) == {f"D7{i}" for i in range(1, 5)}
    assert set(data["evaluation"]) == {f"G{i:02}" for i in range(1, 17)}
    errors = []
    for name, row in (data["development"] | data["evaluation"]).items():
        u, v = beam.case_state(case(row))
        target = row[2] + (row[5] if len(row) == 6 else 0)
        assert 1.5 < target <= 2.16
        actual = (beam.strain_energy(u)[0] + 0.5 * v @ (beam.M @ v)) / F.E0
        errors.append(abs(actual / target - 1))
        assert errors[-1] < 1e-6, (name, actual, target)
        for other, (x, y) in seen.items():
            for sign in (-1, 1):
                # Mirrored fields preserve the axial component.
                xx = x.copy()
                xx[1::3] *= sign
                xx[2::3] *= sign
                yy = y.copy()
                yy[1::3] *= sign
                yy[2::3] *= sign
                assert not (np.allclose(xx, u, atol=1e-12) and np.allclose(yy, v, atol=1e-12)), (name, other)
        seen[name] = u, v
    print(f"20 feasible, distinct from one another and 44 prior starts including reflection. Max relative energy error {max(errors):.3g}")


if __name__ == "__main__":
    main()
