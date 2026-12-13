"""Check that every number written in the report occurs in its source documents.

    python check_numbers.py

Every numeric token of the report's .tex files (decimals, and integers of two or more digits) is looked up in the source corpus: the run
record, the reports, protocols and rule files of the earlier studies, the beam and panel protocols, the panel result summaries and the beam
manuscript (whose numbers are checked against the results files by beam-problem/paper/check_numbers.py). A number is accepted if it occurs in
the corpus in the same form, or in an equivalent form listed in EQUIVALENT (unit or rounding changes made in writing the report, each stated).
Unmatched numbers are printed for review; exit code 1 if any remain.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITA = HERE.parents[1]
SRP = SITA.parent.parent / "Surrogated_ROM_papers"

SOURCES = [SITA / "docs" / "run_sheet.md", SITA / "beam-problem" / "paper" / "manuscript.tex"]
SOURCES += [SITA / "beam-problem" / f for f in ("protocol.md", "rule.md", "stage1_rules.md", "static_rule.md", "protocol_prospective.md",
                                                 "deviations.md")]
SOURCES += [SITA / "panel-problem" / f for f in ("protocol_panel.md", "protocol_panel2.md", "protocol_panel_amendment1.md", "rule_v2_draft.md",
                                                  "README.md", "protocol_panel2_amendment1.md", "protocol_panel2_amendment1a.md")]
SOURCES += sorted((SRP / "reports").glob("Structural ROM*.md")) + [SRP / "reports" / "FE and ROM benchmark feasibility.md",
                                                                   SRP / "reports" / "Training trajectory selection research plan.md"]
SOURCES += [SITA / "panel-problem" / "results" / "panel" / "fresh2" / f for f in ("score.json", "startstates.json", "reference_sensitivity_R20.json",
                                                                              "reference/gate_R20_k4_k5.json", "reference/gate_R20_k5_k6.json")]
SOURCES += [SRP / "goal-oriented-adaptive-structural-roms" / f for f in ("protocol.md", "stage0_report.md")]
SOURCES += [SRP / "training-design-modal-mixture-transfer" / f for f in ("protocol.md", "headroom_rule.md", "interp_check_rule.md",
                                                                         "interp_check_report.md", "deviations.md", "cost_estimate.md")]
SOURCES.append(SITA / "panel-problem/results/panel/fresh2/reference/gate_R20_k4_k5.json")
CORPUS = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in SOURCES)
CORPUS = CORPUS.replace("−", "-").replace("×", "x").replace("µ", "u")

# Report form -> source forms, for numbers rounded or re-expressed in writing the report (reviewed one by one; reason given)
EQUIVALENT = {
    "29.5": ["0.295"],
    "0.0014": ["0.0013931896988017263"],
    "0.0033": ["0.003274390806648573"],
    "0.1410": ["0.1410308191887074"],
}
# Numbers that are not data (dates, section and figure numbers, years, counts written in words elsewhere, unit definitions)
IGNORE = {"2026", "2023", "2004", "24", "27", "29", "30", "03", "04", "06", "07", "08", "09", "10", "11", "12", "100", "99"}


def numbers(text):
    text = re.sub(r"%.*", "", text)                               # LaTeX comments
    text = re.sub(r"\\(label|ref|input|includegraphics|path|cite\w*)\{[^}]*\}", "", text)
    text = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?", "", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    return re.findall(r"(?<![\w.])(\d+\.\d+|\d{2,})(?![\w])", text)


def occurs(tok):
    return re.search(r"(?<![\d.])" + re.escape(tok) + r"(?![\d])", CORPUS) is not None


def _json_floats():
    """All numbers of the JSON result files in SOURCES (data, not prose), for matching rounded values."""
    vals = []
    for s in SOURCES:
        if s.suffix == ".json":
            vals += [float(x) for x in re.findall(r"-?\d+\.\d+(?:[eE][-+]?\d+)?", s.read_text(encoding="utf-8"))]
    return vals


JSON_FLOATS = _json_floats()


def rounds_from_data(tok):
    """True if tok is a correct rounding (to its own number of decimals) of a number in a JSON result file."""
    if "." not in tok:
        return False
    nd = len(tok.split(".")[1])
    return any(f"{v:.{nd}f}" == tok for v in JSON_FLOATS)


def found(tok):
    if occurs(tok) or rounds_from_data(tok):
        return True
    if "." in tok and tok.endswith("0") and occurs(tok.rstrip("0").rstrip(".")):
        return True
    return any(occurs(alt) for alt in EQUIVALENT.get(tok, []))


missing = {}
total = 0
for f in sorted(HERE.glob("s*.tex")) + [HERE / "report.tex"]:
    for tok in numbers(f.read_text(encoding="utf-8")):
        if tok in IGNORE:
            continue
        total += 1
        if not found(tok):
            missing.setdefault(tok, set()).add(f.name)
print(f"{total} numeric tokens checked against {len(SOURCES)} source documents")
for tok, files in sorted(missing.items(), key=lambda kv: float(kv[0])):
    print(f"  NOT FOUND {tok:>10s}  in {', '.join(sorted(files))}")
print(f"{len(missing)} distinct numbers not found")
sys.exit(1 if missing else 0)
