#!/usr/bin/env python3
"""Build local pitch drafts using registered results and supplied publication URLs."""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main", type=Path, default=ROOT / "results/main/main_results.json"
    )
    parser.add_argument("--repo-url")
    parser.add_argument("--report-url")
    args = parser.parse_args()
    finding = None
    if args.main.exists():
        payload = json.loads(args.main.read_text())
        registry = (ROOT / "RESULTS.md").read_text()
        for value in payload.get("findings", []):
            if "FP16 reader-memory footprint" in value and value in registry:
                finding = value
                break
    ready = bool(finding and args.repo_url and args.report_url)
    if ready:
        ratio = float(re.search(r"has (\d+(?:\.\d+)?) times", finding)[1])
        gap = float(
            re.search(r"difference against B1_full is ([+-]?\d+(?:\.\d+)?)\.", finding)[
                1
            ]
        )
        dataset = finding.split(",")[0].removeprefix("On ")
        subject = f"StateCompiler: {ratio:.1f}x smaller global memory"
        result = f"On {dataset}, the FP16 global-memory comparison was {ratio:.1f}x smaller. Choice accuracy changed by {gap * 100:+.2f} percentage points against a full-history d1 read."
    else:
        subject = "StateCompiler for Liquid Context, results pending"
        result = "The implementation is ready for model experiments. Accuracy, calibration, transfer, and device measurements are pending."
    repo = args.repo_url or "[repository URL pending]"
    report = args.report_url or "[report URL pending]"
    body = f"""Hi Mathias,

I'm Kahn, a third-year CS and Math student at the University of Toronto.
I built StateCompiler to explore a compact, persistent memory for Liquid Context.
It trains global attention K/V slots while keeping the reader frozen, using
short source-session decisions as the distillation signal.

{result}

The project includes chronological updates with replay and a sibling-reader
transfer experiment. I'd like to work on persistent context and efficient
inference as a research engineering intern at Liquid.

Repo {repo}
Report {report}

Would you be open to a short conversation?

Kahn
"""
    if len(body.split()) >= 150:
        raise ValueError("Email body exceeds the requested word limit")
    status = (
        "Measured draft for user review"
        if ready
        else "Pending measurements or publication links. This draft is awaiting completion."
    )
    (ROOT / "email.md").write_text(
        f"# Email draft\n\n{status}\n\nTo mathias@liquid.ai\n\nSubject {subject}\n\n{body}"
    )
    posts = [
        "I built StateCompiler to explore compact persistent memory for Liquid Context. The idea is to teach a frozen reader a small set of attention K/V slots from a long conversation history.",
        "The training teacher reads short source sessions. It answers synthetic Choice questions, and the memory learns its option distributions. The reader weights stay frozen.",
        result,
        "The evaluation compares full history, a recent-history window, session retrieval, text notes, and compiled memory. Calibration and storage are reported alongside Choice accuracy.",
        "The update experiment compares retraining, warm starts, and replay of cached old questions. A separate experiment tests whether a sibling reader can use the same memory.",
        f"Code {repo}\nReport {report}\nI am interested in research engineering work on persistent context and efficient inference.",
    ]
    if any(len(post) > 280 for post in posts):
        raise ValueError(
            "A post exceeds the X character limit. Use shorter publication URLs."
        )
    (ROOT / "x_thread.md").write_text(
        "# X thread draft\n\n"
        + status
        + "\n\n"
        + "\n\n".join(
            f"## Post {index}\n\n{post}" for index, post in enumerate(posts, 1)
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "email_body_words": len(body.split()),
                "posts": len(posts),
                "ready_for_review": ready,
            }
        )
    )


if __name__ == "__main__":
    main()
