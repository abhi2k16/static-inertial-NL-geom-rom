"""Derive the journal-specific version (Nonlinear Dynamics) from the journal-independent master manuscript.tex.

    python make_submission_nd.py     ->  submission_nd/manuscript_nd.tex

Changes only the formatting: numbered square-bracket citations in order of appearance, keywords, declarations (placeholders, to be
completed by the authors), the graphical abstract at the end, and paths to the shared figures and bibliography. Text, numbers and
results are those of manuscript.tex, so check_numbers.py (which reads manuscript.tex) covers both versions.
"""
from pathlib import Path

base = Path(__file__).resolve().parent
t = (base / "manuscript.tex").read_text(encoding="utf-8")


def rep(a, b):
    global t
    assert t.count(a) == 1, a[:60]
    t = t.replace(a, b)


rep("\\usepackage[authoryear,round]{natbib}", "\\usepackage[numbers,square,sort&compress]{natbib}")
rep("\\graphicspath{{figures/}}", "\\graphicspath{{../figures/}}")
rep("\\bibliographystyle{plainnat}", "\\bibliographystyle{unsrtnat}")
rep("\\begin{document}", "\\def\\doi#1{\\href{https://doi.org/#1}{\\nolinkurl{https://doi.org/#1}}}\n\\begin{document}")
rep("\\bibliography{references}", "\\bibliography{../references}")
rep("\\end{abstract}", "\\end{abstract}\n\n\\noindent\\textbf{Keywords:} nonlinear structural dynamics; reduced-order modeling; geometric nonlinearity; static basis enrichment; trajectory-based calibration; computational cost\n")
rep("\\todo{Repository and archive identifiers.}\n",
    "\\todo{Repository and archive identifiers.}\n\n"
    "\\paragraph{Funding.} \\todo{Funding information, or a statement that no funding was received.}\n\n"
    "\\paragraph{Competing interests.} \\todo{Authors to declare.}\n\n"
    "\\paragraph{Author contributions.} \\todo{Authors to complete.}\n\n"
    "\\paragraph{Use of AI tools.} AI assistance was substantive in this work. Anthropic's Claude (used through the Claude Code tool) and OpenAI's Codex were used to write and run the simulation, analysis and plotting scripts; to check the numerical values in the manuscript against the stored results; to prepare figures, including the graphical abstract; to draft, edit and review the manuscript text and bibliography; and to review drafts. The authors specified each study and decision rule, approved each step, reviewed and verified the computational procedures, numerical results and scientific interpretations, and take full responsibility for the work. \\todo{Authors to verify and adjust this statement before submission.}\n")
rep("\\bibliographystyle{unsrtnat}",
    "\\clearpage\n\\section*{Graphical abstract}\n\\begin{center}\n\\includegraphics[width=\\textwidth]{graphical_abstract.pdf}\n\\end{center}\n\\clearpage\n\n\\bibliographystyle{unsrtnat}")
out = base / "submission_nd"
out.mkdir(exist_ok=True)
(out / "manuscript_nd.tex").write_text(t, encoding="utf-8")
print("wrote", out / "manuscript_nd.tex")
