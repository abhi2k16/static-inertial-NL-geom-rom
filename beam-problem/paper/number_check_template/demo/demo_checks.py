"""Example checks file for number_check.py. Copy it, change the paths and replace the checks with your own."""
from pathlib import Path
from number_check import num, exact, row, log, sha256, forbidden, load_json, jget

HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE / "demo_manuscript.tex"
R = load_json(HERE / "demo_results.json")

CHECKS = [
    # a number printed with a given number of decimals
    num("static cost (CPU-s)", jget(R, "cost.static"), "cost of 361.1~CPU-s", 1),
    num("calibrated cost (CPU-s)", jget(R, "cost.calibrated"), "16 at 962.4~CPU-s", 1),
    num("cost ratio", jget(R, "cost.static") / jget(R, "cost.calibrated"), "ratio 0.375", 3),
    num("cost multiplier", jget(R, "cost.calibrated") / jget(R, "cost.static"), "raised the cost 2.67-fold", 2),
    num("worst score", jget(R, "score.worst_calibrated"), "was 0.777", 3),
    num("median change (negative)", jget(R, "score.median_gain"), "$-0.012$", 3),
    num("error before (%)", jget(R, "force.error_before_pct"), "from 2.392\\%", 3, number=2.392),
    # a fraction stored in the results but printed as a percent
    num("error after as a percent", jget(R, "force.error_after_fraction"), "to 0.0058\\%", 4, scale=100),
    # booleans, integers and lists
    exact("passes (static, calibrated)", [jget(R, "passes.static"), jget(R, "passes.calibrated")], [16, 16], "all 16 initial conditions"),
    # a table row built from stored values
    row("table row: static", ["Static", f"{jget(R, 'cost.static'):.1f}", f"{jget(R, 'score.worst_static'):.3f}"]),
    row("table row: calibrated", ["Calibrated", f"{jget(R, 'cost.calibrated'):.1f}", f"{jget(R, 'score.worst_calibrated'):.3f}"]),
    # a number that only exists in a log
    log("samples validated", "The 52 samples were validated", HERE / "demo_log.txt"),
    # file hashes against a listing
    sha256("results file unchanged", HERE / "demo_results.json", HERE / "demo_results.sha256"),
    # term register: this word must not appear in the prose (tables are allowed)
    forbidden("old term 'rollout'", r"\brollout", allow_in_tables=True),
    forbidden("old term 'release' as a noun for a case", r"\breleases?\b(?!d)", allow_in_tables=True),
]
