#!/usr/bin/env python3
"""Ask a local Choice question through full history and compiled memory."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--histories", type=Path, default=Path("data/cache/histories.json")
    )
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--question")
    parser.add_argument(
        "--options", help="JSON object mapping four option names to their text"
    )
    args = parser.parse_args()
    from statecompiler.demo import load_session

    session = load_session(args.histories, args.memory, args.device)
    if args.web:
        import gradio as gr

        def compare(question, a, b, c, d):
            options = dict(A=a, B=b, C=c, D=d)
            rows = []
            for method in ("B1_full", "Z"):
                try:
                    row = session.answer(method, question, options)
                    rows.append(
                        [
                            row["method"],
                            row["answer"],
                            round(row["confidence"], 4),
                            round(row["total_seconds"] * 1000, 2),
                            round(row["reader_memory_fp16_bytes"] / 2**20, 3),
                        ]
                    )
                except Exception as error:
                    rows.append([method, str(error), None, None, None])
            return rows

        with gr.Blocks(title="StateCompiler") as app:
            gr.Markdown(
                "# StateCompiler\nAsk a four-option question about the loaded history."
            )
            question = gr.Textbox(label="Question")
            with gr.Row():
                options = [gr.Textbox(label=f"Option {label}") for label in "ABCD"]
            button = gr.Button("Compare answers")
            output = gr.Dataframe(
                headers=[
                    "Method",
                    "Answer",
                    "Confidence",
                    "Decision ms",
                    "Reader memory FP16 MiB",
                ],
                interactive=False,
            )
            button.click(
                compare,
                inputs=[question, *options],
                outputs=output,
                concurrency_limit=1,
            )
        app.launch(server_name="127.0.0.1", share=False)
    else:
        if not args.question or not args.options:
            parser.error("CLI mode needs --question and --options")
        options = json.loads(args.options)
        print(
            json.dumps(
                [
                    session.answer(method, args.question, options)
                    for method in ("B1_full", "Z")
                ],
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
