#!/usr/bin/env python3
"""Build a five-page report with registered measured numbers and explicit pending sections."""

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tex(text):
    mapping = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(mapping.get(character, character) for character in str(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main", type=Path, default=ROOT / "results/main/main_results.json"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper")
    args = parser.parse_args()
    registry = (ROOT / "RESULTS.md").read_text()
    rows = []
    if args.main.exists():
        for row in json.loads(args.main.read_text())["results"]:
            if row["question_type"] == "all" and all(
                f"{row[key]:.4f}" in registry for key in ("accuracy", "ece", "brier")
            ):
                rows.append(row)
    table = []
    if rows:
        for row in rows:
            table.append(
                f"{tex(row['dataset'])} & {tex(row['method'])} & {row['accuracy']:.4f} & {row['ece']:.4f} & {row['brier']:.4f} "
                + r"\\"
            )
    else:
        for method in (
            "B1 full",
            "B2 tail",
            "B3 retrieval",
            "B4 notes",
            "Z compiled memory",
        ):
            table.append("Pending & " + tex(method) + r" & Pending & Pending & Pending \\")
    measured = bool(rows)
    status = (
        "Measured main table; remaining experiments require their run logs."
        if measured
        else "Implementation draft. Model experiments and hardware measurements are pending."
    )
    source = r"""\documentclass[11pt]{article}
\usepackage[margin=0.85in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,amsmath,amssymb,booktabs,tabularx,graphicx,fancyhdr,hyperref}
\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=blue}
\pagestyle{fancy}\fancyhf{}\lhead{StateCompiler}\rhead{Implementation draft}\cfoot{\thepage}
\setlength{\headheight}{14pt}\setlength{\parindent}{0pt}\setlength{\parskip}{7pt}
\begin{document}
{\LARGE\bfseries StateCompiler}\par
{\large Persistent compiled memory for Liquid Context}\par
Kahn Shah\hfill University of Toronto\par
\textbf{STATUS}
\section*{Motivation and research question}
A persistent context layer needs to carry a user's history across many decisions.
Reading the whole history for every decision can make the prefill dominate its cost.
StateCompiler studies whether a small learned attention memory can preserve the
answers that a frozen decision model would give after reading that history.
The intended setting is Liquid Context, where personal context is kept on a device
and made available to different agents.

The project uses a hybrid reader whose global attention layers offer a concrete
place to inject learned key and value tables. The research question is whether
these tables can provide useful decisions at a smaller memory footprint while
preserving accuracy and calibration. Cross-reader transfer and chronological
updates are separate experiments.
\section*{Current deliverable}
The implementation includes config and interface probes, global K/V injection,
benchmark loaders, evaluation baselines, synthetic self-study generation,
a checkpointed compiler, ablation and update runners, and report generation.
Offline verification exercises data isolation, sampling, replay, metric formulas,
resume metadata and error recovery. Numerical model checks require the runtime
dependencies and model files. A successful source-level implementation is only
one part of the experiment.
\section*{Evaluation contract}
The study uses the requested original LongMemEval-S release and LoCoMo.
Every source file is hashed. Evaluation questions are converted to four-option
Choice questions using distractors generated from the question and gold answer.
Their history and evidence annotations are kept outside that generator input.
Training and early stopping use separate synthetic questions generated from
source sessions. This conversion changes the task to Choice evaluation, which
must be stated when comparing scores with free-form benchmark results.

The intended compute is an Apple Silicon Mac for local tests and hardware
measurement, with free GPU sessions for compilation. Actual resource feasibility
and cost will come from the pilot and hardware runs.
\newpage
\section*{Memory interface and training method}
For selected global layers $\mathcal G$, the memory consists of learned tables
$Z_K^\ell,Z_V^\ell\in\mathbb R^{p\times H_{KV}\times d}$.
A global attention layer reads
\[
K'=[Z_K^\ell;K],\qquad V'=[Z_V^\ell;V].
\]
The tables live after key normalization and rotary position encoding. The
current token positions begin after the memory slots. The implementation keeps
the reader's projections and output gate and extends its existing mask so that
queries can read the memory. Local operators retain their normal forwards.

Only the memory parameters are optimized. They use fp32 master values with
differentiable casts to the reader dtype. The saved deployment artifact uses
BF16. Optimizer and RNG checkpoints are separate from that artifact.
\subsection*{Chunked decision teacher}
A generator writes questions about each session and about sampled session pairs.
The teacher reads only the source sessions and returns a full option distribution.
A question is retained when the teacher argmax agrees with its intended answer.
For student logits from memory and temperature $\tau$, the objective is
\[
\mathcal L(Z)=\frac{1}{|Q|}\sum_{q\in Q}
D_{\mathrm{KL}}\left(p_T^\tau(\cdot\mid S_q,q)\,\Vert\,
p_Z^\tau(\cdot\mid q)\right).
\]
The loss uses the teacher's pre-calibration scores and has no extra temperature
squared multiplier. A synthetic validation split selects the best memory.

Token initialization packs contiguous chunks sampled across the formatted
history prefix and captures their K/V in that short sequence. Source positions
and packed positions are recorded. Random initialization is tested separately.
\subsection*{Interface claim requiring evidence}
The published d1 set mask allows state positions to read question positions.
The state K/V can therefore depend on the question. The interface test compares
state-only memory and a question-conditioned diagnostic across fixed separator
lengths. This is necessary evidence for the proposed reusable boundary.

Under the proposal geometry, the expected BF16 tensor payload for slot counts
256, 1024 and 2048 is 3, 12 and 24 MiB. These are analytic design quantities
registered in RESULTS.md. They exclude model weights, local state, activations
and file headers.
\newpage
\section*{Main evaluation}
B1 reads the full rendered history. B2 reads its last reader-token window.
B3 retrieves sessions and restores their chronological order. B4 reads capped
running notes written as sessions arrive. The compiled method reads its memory
and the common prompt. All d1 methods retain the same option schema.

Accuracy, top-label expected calibration error and multiclass Brier score are
reported by dataset and question type. Confidence intervals resample histories,
keeping questions from a conversation together. The main merger checks complete
run markers and records reader revisions, Choice identities and device metadata.
Cross-method findings require matched cohorts.

\begin{center}\small
\begin{tabularx}{\textwidth}{XXrrr}
\toprule Dataset & Method & Accuracy & ECE & Brier\\\midrule
TABLE
\bottomrule
\end{tabularx}
\end{center}

The complete confidence intervals and memory columns belong to the generated
CSV and JSON tables. A baseline memory value is an FP16 global-K/V equivalent;
the compiled value is the BF16 memory tensor payload. Retriever index storage
is reported separately. Runtime peak-memory measurements have their own labels.
\subsection*{Hardware measurement protocol}
The Mac runner compares full history, retrieved sessions and compiled memory
with a loaded reader. Each condition has an idle baseline and repeated decision
windows. Raw powermetrics samples are retained. CPU and GPU rail estimates are
integrated over the workload and idle power is subtracted. Signed residuals
are preserved, including values consistent with sampling noise.

These rail estimates support within-device comparisons. Their scope is stated
alongside joules per decision. Decision timing includes a single question's
reader call and method preparation. The measurement code records allocator
memory using the available device interface. Short MPS peaks can be missed
by sampling. Model loading is outside these steady-state decision measurements.
\subsection*{Compute accounting}
The scale-out notebook starts with a measured pilot. Its projected hours state
the assumed step-time scaling and excluded work. Compiler logs preserve elapsed
time, early stopping and the selected validation checkpoint. Each history and
slot count writes its own result file and resumes independently.
\newpage
\section*{Ablations and chronological memory}
The layer study fixes total layer-slots. A single selected layer receives more
slots than a three-layer or all-layer configuration. This fixes parameter
capacity while changing both placement and the position offset. The report
must retain that distinction when interpreting a layer ranking.

The runner tests each single global layer, the first and last groups, and the
complete global set. It also compares token and random initialization and a
temperature sweep. All use the same synthetic split. Evaluation outcomes are
reported after each training run has selected its memory.
\subsection*{Living memory}
Chronological sessions are split into contiguous day groups. A synthetic
question arrives when its latest source session arrives. The three strategies
are retraining from scratch on arrived data, warm start with new data, and warm
start with cached old-question replay. Teacher distributions are reused.

Fixed held-out synthetic day-one questions provide the retention probe. They
are excluded from training and replay. Benchmark questions with day-one evidence
also have an accuracy field where such questions exist. Relative retention is
undefined when starting probe accuracy is zero, and the output records that case.
The warm memory carries its preceding best values. New-day optimizer state
starts fresh, while interrupted work within a day restores its optimizer.
\subsection*{Cross-reader transfer}
The sibling vision-language reader is tested on text questions with the same
memory geometry. Choice scores use conditional label log probabilities.
Free-form short answers use exact string match and a separately labeled fuzzy
string score. The comparison reports the full-state reader, zero-shot memory,
and optional joint training.

Joint training adds token-level KL between the VL reader seeing source sessions
and the same reader seeing memory, on short synthetic answers. The two frozen
readers contribute gradients sequentially with CPU offloading. The memory is
shared, while their weights stay frozen. This path needs runtime validation and
may have substantial transfer overhead.
\subsection*{Experiment status}
Layer rankings, update curves, transfer gaps and Mac update time are pending
until their source runs complete. Plot builders consume measured outputs and
record missing inputs explicitly. The pending status is part of this draft.
\newpage
\section*{Limitations and reproducibility}
The reusable-interface hypothesis remains open until the full versus replay
comparison runs. Question-dependent state, local paths across layers, rotary
position offsets and sibling fine-tuning can all affect transfer.

Synthetic Choice questions can be ambiguous or easier than the original task.
Duplicate-string checks and the teacher agreement filter address specific
failure modes. Semantic distractor quality and dependence on both sessions
still require review. The report identifies the benchmark release and the
converted evaluation format.

Free-device feasibility is also an empirical question. Model and optimizer
memory, checkpoint recomputation, long-history prefill and model offloading
need measurement. Power values describe sampled package rails. Their precision
and scope must accompany energy comparisons.
\subsection*{Reproduction sequence}
Run the config, d1 and attention-interface probes. Prepare the benchmark caches,
review generated Choice questions, run baselines, generate self-study questions,
and cache teacher distributions. Compile a pilot memory before scaling.
Then run the main sweep, ablations, chronological updates, Mac measurements
and cross-reader experiment. Each successful stage records identities and
measurements in its artifacts and RESULTS.md.

The CLI and local web demo compare a full-history decision with a compiled-memory
decision. The UI exposes answer, confidence, timing and a labeled memory quantity.
It operates on local files with the user's selected reader and artifact.
\subsection*{Evidence policy}
This report is generated from the result registry. Its main numeric rows are
included only when registered measured values are available. Current pending
sections describe implementation and protocol. They do not establish an
accuracy, calibration, latency, energy or retention improvement.

\begin{thebibliography}{9}
\bibitem{lfm3} Liquid AI. \emph{LFM3 Technical Report}.\newline
\url{https://arxiv.org/abs/2612.00514}.
\bibitem{cartridges} Eyuboglu et al. \emph{Cartridges}.\newline
\url{https://arxiv.org/abs/2506.06266}.
\bibitem{longmem} Wu et al. \emph{LongMemEval}.\newline
\url{https://arxiv.org/abs/2410.10813}.
\bibitem{locomo} Snap Research. \emph{LoCoMo dataset and evaluation}.\newline
\url{https://github.com/snap-research/locomo}.
\end{thebibliography}
\end{document}
"""
    source = source.replace("STATUS", tex(status)).replace("TABLE", "\n".join(table))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "statecompiler.tex"
    path.write_text(source)
    for _ in range(2):
        subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory",
                str(args.output_dir),
                str(path),
            ],
            cwd=args.output_dir,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    print(args.output_dir / "statecompiler.pdf")


if __name__ == "__main__":
    main()
