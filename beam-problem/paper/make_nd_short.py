"""Build a concise ND article and Online Resource 1 from submission_nd.
Run after make_submission_nd.py. Compile both .tex files in submission_nd_short
with latexmk -lualatex. No changes to the full-length sources.
"""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

paper = Path(__file__).resolve().parent
src = (paper / "submission_nd/manuscript_nd.tex").read_text(encoding="utf-8")
out = paper / "submission_nd_short"
out.mkdir(exist_ok=True)


def between(first, last):
    start = src.index(first)
    return src[start:src.index(last, start)]


def replace(text, old, new):
    assert text.count(old) == 1, old[:70]
    return text.replace(old, new, 1)


# Split at section and label anchors rather than line or page numbers.
a = r"\section{Development studies and deviations}"
b = r"\section{Definitions of the initial conditions}"
c = r"\section{Exploratory forced-response pilot}"
table_start = src.rindex(r"\begin{table}", 0, src.index(r"\label{tab:gextrap}"))
status = src[
    src.rindex(r"\begin{table}", 0, src.index(r"\label{tab:status}")):
    src.index(r"\subsection{Failure of the R4")]
development = between(r"\subsection{Failure of the R4", b)
cases = src[src.index(b):table_start]
table = src[table_start:src.index(c)]
pilot = between(c, r"\clearpage")
followup = between("A test of whether training decays help", r"\section{Conclusions}")
tail = src[src.index(r"\clearpage", src.index(c)):]
intro = src[:src.index(a)]
intro = replace(intro, between("The development studies that motivated", r"\subsection{Matched comparison"),
                r"""Appendix~\ref{app:development} summarizes the amendments and deviations.
Table~\ref{tab:status} identifies the role of each analysis.

""")
intro = replace(intro, between("We first discuss what a training trajectory", r"\paragraph{What the trajectory"), "\n\n")
intro = replace(intro, between(r"\paragraph{Forced response.}", r"\section{Conclusions}"),
                r"""Online Resource~1 (Section~S3) reports an exploratory forced-response test in which
excitation of mode~3 generated a third-harmonic response in mode~5.

""")
intro = intro.replace(r"Table~\ref{tab:gextrap}", r"Online Resource~1, Table~S1")
intro = intro.replace("row G10 of Online Resource~1, Table~S1", "Online Resource~1, Table~S1, row G10")
short_a = r"""\section{Development studies and deviations}\label{app:development}
The original trajectory rule used a residual estimate (R4) to rank candidate improvements and
decide when to stop. On the development cases, R4 underestimated the error before correction
and overestimated it afterwards. The rule would have stopped before any acquisition, so the original ranking hypothesis
(H3) could not be evaluated.

After development and before the E evaluation, Amendment~1 replaced R4 with signed state
coverage for trajectory selection and application of the correction. The revised H3 assessed
the association between predicted coverage gain and observed error reduction.
We retained condensed inertia because it met the prespecified frequency criterion,
although the reduction in mean frequency error was at most 0.0025 percentage points.

The evaluator used measured acquisition cost to break ties. Replaying the prescribed
tie-break selected the same trajectory (P4) and left the decision unchanged.
Section~\ref{sec:gdesign} describes the exclusion of the shared initial-state projection
from the matched prediction timings. Online Resource~1 (Section~S1) gives the development
replays and the rationale for Amendment~1.

"""
status = status.replace(r"App.~\ref{app:inertia}", "Online Resource~1, S1.3").replace(
    r"App.~\ref{app:r4}, \ref{app:h3}", "Online Resource~1, S1.1--S1.2").replace(
    r"App.~\ref{app:h3}; frozen rule", "Online Resource~1, S1.2")
status = replace(status, next(line for line in status.splitlines() if "tab:gextrap" in line),
    r"""Amplitude extrapolation and coefficient ablation & exploratory & Discussion, Online Resource~1, S2 \\
Fixed acquisition replay and forced response & exploratory & Discussion, Online Resource~1, S3 \\""")
cases = cases[:cases.index("\n")+1] + r"""Tables~\ref{tab:releasesEP} and~\ref{tab:releasesF} specify the modal energy shares,
signs and energy levels ($E_0=0.53$~mJ) for the static equilibria defined in Section~2.
For E and P, mode~5 is positive when nonzero. F11 and F12 include initial velocity.
The supplementary file \texttt{matched7\_cases.json} defines the G cases.

\renewcommand{\arraystretch}{1.02}
""" + cases[cases.index(r"\begin{table}"):]
cases = cases.replace("[ht]", "[!ht]")
main = intro + short_a + status + cases + tail
# Keep the table with its heading without forcing an extra page for Appendix B.
main = main.replace(r"\begin{table}[!htbp]"+"\n"+r"\centering\small"+"\n"+r"\caption{Role of each analysis.",
                    r"\begin{table}[!ht]"+"\n"+r"\centering\small"+"\n"+r"\caption{Role of each analysis.")
si = src[:src.index(r"\hypersetup{pdftitle")] + r"""\hypersetup{pdftitle={Online Resource 1: Development evidence and supplementary analyses}}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\captionsetup[figure]{name=Fig.}
""" + between(r"\def\doi", r"\begin{document}") + r"""\begin{document}
\noindent{\Large\bfseries Online Resource 1}\par
\medskip
\noindent{\large\bfseries Development evidence and supplementary analyses}\par
\smallskip
\noindent\emph{""" + between(r"Static basis enrichment versus trajectory correction\\",r"\author{").strip().replace(
    r"\\[0.3em]", " ").replace(r"\\", " ").replace(r"\large ", "") + r"""\par
\medskip
\noindent\textit{Nonlinear Dynamics}\par
\section{Development studies and deviations}
The beam and error definitions follow Sections~2--4 of the article. The T cases were
used for development. The subsequent E evaluation used independent initial conditions.
The uncorrected baseline S0+I includes condensed inertia. P4 denotes the selected FE free decay.

"""
development = development.replace(r"Section~\ref{sec:stage3}", "article Section~5.1").replace(
    r"Appendix~\ref{app:r4}", r"Section~\ref{app:r4}")
development = development.replace(r"\subsection{Failure of the original H3",r"""
\begin{figure}[!htbp]
\centering
\includegraphics[width=.93\textwidth]{r4_replay.pdf}
\caption{Worst modal error and residual estimate for the seven development cases
before and after adding P4 in the replay at $\kappa=3$. The dashed line marks the 1\%
target. R4 would have stopped acquisition before P4, when only one case met the target.
After correction all seven met it. Both panels use the same logarithmic scale.}
\label{fig:replay}
\end{figure}

\subsection{Failure of the original H3""")
development = development.replace("In the\ndevelopment replay, before",r"In the development replay (Fig.~\ref{fig:replay}), before")
pilot = pilot.replace(r"This appendix gives the details of the forced-response pilot summarized in Section~\ref{sec:discussion}.",
                      "This pilot used the same 40-element beam as the free-decay studies.").replace(
    "Its direct projection on mode 5", "The load's direct projection on mode 5")
si += development + r"""
\section{Amplitude extrapolation in the matched free-decay comparison}
Table~\ref{tab:gextrap} reports the G cases in the order used in the article.
The static and calibrated models share the same seven-dual basis. A negative difference
means that calibration increased the largest normalized modal error.
The peak ratios describe exposure beyond the calibration amplitude. They were excluded
from the decision rule.

""" + table.replace("[ht]","[!htbp]") + pilot + r"""
\paragraph{Possible follow-up study.}
""" + followup + src[src.index(r"\bibliographystyle{unsrtnat}"):]
for name, body in [("manuscript_nd", main), ("supplement", si)]:
    (out / (name + ".tex")).write_text(body, encoding="utf-8")

data = paper.parent / "results/stage2_replay/replay.json"
steps = json.loads(data.read_text())["replays"]["3.0"]["rule_steps"]
assert [s["bought"] for s in steps] == [[], ["P4"]]
mpl.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.35), sharey=True)
for ax, step, title in zip(axes, steps, ["(a) Before correction", "(b) After correction with P4"]):
    labels = sorted(step["guarded_worst"])
    ax.set_yscale("log")
    ax.axhline(1, color="#536275", ls="--", lw=.9)
    for i, name in enumerate(labels):
        actual = step["guarded_worst"][name]
        estimate = step["r4_diagnostic"][name]
        ax.plot([i,i], [actual,estimate], color="#bac9d5", lw=1.5)
        ax.scatter(i, actual, color="#14588b", s=24, zorder=3, label="FE comparison" if i==0 else None)
        ax.scatter(i, estimate, color="#b84316", marker="D", s=19, zorder=3, label="R4 estimate" if i==0 else None)
    ax.set_xticks(range(len(labels)), labels)
    ax.set(xlim=(-.5,len(labels)-.5),ylim=(.004,4))
    ax.set_title(title, fontsize=11)
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(length=2)
axes[0].set_yticks([.01,.1,1],["0.01","0.1","1"])
axes[0].set_ylabel("Worst modal error (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.subplots_adjust(left=.105, right=.995, bottom=.26, top=.86, wspace=.09)
fig.savefig(out / "r4_replay.pdf")

