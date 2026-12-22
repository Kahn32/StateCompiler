# StateCompiler results

## Step 1. Architecture probe

Command to record a live run from the repository root:

```sh
python3.11 probes/probe_configs.py > results/probe_configs.txt 2>&1
```

No live probe output has been recorded yet. Keep the commit SHAs with
the first successful output. There are no benchmark results yet.

Workspace checks with Python 3.11:

- `python3.11 probes/probe_configs.py --help` printed the available models.
- `PYTHONPATH=src python3.11 -c 'from statecompiler import models, data, baselines, compile, eval, measure'`
  imported all scaffold packages.
- An offline check with sample Hub responses verified flat and nested configs,
  commit-pinned file requests, static class extraction, and failure status.
- `python3.11 probes/probe_configs.py` exited with status 1 because this
  workspace could not resolve Hugging Face. Run the command above on the Mac
  to capture live output.

## Step 2. Decision interface

Implemented the Choice adapter and live interface probe. The reader captures
raw and calibrated distributions from the same answer-slot logits. It keeps
the official runner's batching and records each actual batch layout.

Verification command, run from the repository root:

```sh
PYTHONPATH=src python3.11 -m unittest discover -s tests -v
```

Observed 7 tests passed on 2026-12-03 with Python 3.11. The tests use a small
runner double. They verify adapter behavior and cleanup, and provide no
model accuracy or device performance measurement.

Runtime attempt:

```sh
python3.11 probes/probe_d1.py --output results/probe_d1_attempt.json
```

Observed exit status 1 because PyTorch is absent. Shell requests to
Hugging Face also fail DNS resolution in this environment. The failed run
is preserved in results/probe_d1_attempt.json. Model inference, actual
state spans, and loaded-mask observations remain pending.

Source inspection found that the published set mask permits state queries
to read question keys. It prevents direct reads between question groups.
Consequently, state hidden representations can depend on questions. The
Step 3 interface claim needs an experiment that accounts for this path.

Source used for that inspection:
https://huggingface.co/LiquidAI/d1-2B/blob/main/attention.py

No fallback reader was selected. The installed d1 model has not yet been
run, so its runtime compatibility is still unknown.

## Step 3. Global memory and interface experiment implementation

Added post-RoPE capture and injection for the six global layers. Memory slots
are visible under the existing d1 mask. The current sequence's positions are
offset by the slot count. Cache use is disabled at the text backbone.

Added an experiment for separators of 0, 16, 64 and 256 tokens. It compares
full reads with state-only replay and with a question-conditioned diagnostic.
The diagnostic uses that same question's true global K/V and provides no
evidence of transfer to a new question.

Verification command, from the repository root:

```sh
PYTHONPATH=src python3.11 -m unittest discover -s tests -v
python3.11 -m compileall -q src scripts tests
python3.11 scripts/interface_test.py --help
```

Numerical PyTorch checks cover mask composition, post-RoPE interception,
checkpointed gradients into memory, position offsets, context cleanup, and
memory geometry. They are skipped in this environment because torch is absent.
No KL or agreement measurements have been produced. Runtime compatibility
with the model's fused projections and loaded mask classes remains unverified.

Source contracts inspected:
https://huggingface.co/LiquidAI/d1-2B/blob/main/modeling_lfm3.py
https://huggingface.co/LiquidAI/d1-2B/blob/main/attention.py

Observed on 2026-12-03: 12 tests discovered, 7 passed and 5 skipped for
missing PyTorch. Syntax compilation and the interface runner's help command
succeeded. The five skipped checks have not established numerical correctness.

## Step 4. Benchmark data implementation

Added normalized session and evaluation records, both benchmark loaders,
fixed-seed stratified selection, token-count reporting, and resumable
question-plus-gold-only distractor generation through a local LFM3 server.
Generated distractors remain unreviewed until their semantic quality is checked.

Real LoCoMo validation command, run from the repository root:

```sh
PYTHONPATH=src python3.11 - <<'PY'
from pathlib import Path
from statecompiler.data.loaders import load_locomo
histories = load_locomo(Path('data/raw/locomo10.json'))
print('Real LoCoMo histories', len(histories))
print('Eligible questions', sum(len(h.eval_questions) for h in histories))
print('Excluded adversarial questions', sum(h.metadata['skipped_adversarial'] for h in histories))
print('Unresolved evidence IDs', [(h.history_id, q.unresolved_evidence_turn_ids) for h in histories for q in h.eval_questions if q.unresolved_evidence_turn_ids])
PY
```

Observed on 2026-12-03 from the full published LoCoMo file:

- 10 conversations loaded.
- 1540 evaluation questions retained.
- 446 category-5 adversarial questions excluded.
- 3 unresolved evidence turn IDs preserved: conv-42 D10:19, conv-47 D4:36,
  and conv-50 D30:05.

The source was fetched through the GitHub connector because shell DNS is
unavailable. The Git blob SHA returned for the file was
`d95b872480b413d935821fdc3c84f8a8f5f29e73`.

Verification commands:

```sh
PYTHONPATH=src python3.11 -m unittest discover -s tests -v
python3.11 -m compileall -q src scripts tests
python3.11 scripts/prepare_data.py --help
python3.11 scripts/make_eval_choices.py --help
```

Observed 18 tests discovered, 13 passed, 5 skipped for missing PyTorch.
Six data tests cover source annotations, session order, malformed evidence,
stratification, round trips, generator input isolation, and cache reuse.
LongMemEval parsing was verified using format fixtures, not the full release.
The actual 60-history selection, tokenizer counts, and LFM3-generated
Choice cache remain pending because the full LongMemEval file, tokenizer,
and a running local generator are unavailable in this environment.

The full LoCoMo normalized cache was also saved to
`data/cache/locomo_histories.json` and loaded back with exact record equality.
The locally materialized source file SHA256 is
`4f3a1958357aadca25e19c9af0c37c95fe6325b5f31ed983e36bdfa45e9ec4f8`.

## Steps 5, 6 and 7. Evaluation, baselines, and self-study implementation

Added the common baseline runner and parquet schema, synchronized inference
measurements, metrics, confidence intervals, B1 full history, B2 last 32768
tokens, B3 top-3/top-5 session retrieval, and B4 chronological text notes.
Added session and session-pair question generation, source-only teacher
labeling, and the teacher/generator agreement filter.

Implementation choices:

- Confidence intervals resample entire histories so LoCoMo questions stay
  grouped by conversation.
- B3 attempts Liquid's published MultiVectorEncoder API and records an
  explicit BM25 fallback when auto mode cannot load or probe it.
- ColBERT passage scores aggregate by maximum to select sessions beyond their
  first document-length window.
- Notes use a hard reader-token cap if a generated update exceeds the budget.
- Self-study removes exact normalized evaluation-question matches after
  generation. Generation receives only sessions, not evaluation prompts.
- Numerical normalization preserves negative signs and decimal points when
  validating distinct Choice options.

Checkpoint JSON saves each successful inference/teacher batch or generation
task. These intervals are shorter than 50 steps in both Kaggle notebooks.
Incomplete baseline parquet files carry a partial marker and cannot be used
by the summary command. Fresh Kaggle sessions require retained prior outputs
attached for resume. A disconnect alone does not guarantee file retention.

Verification commands, from the repository root:

```sh
PYTHONPATH=src python3.11 -m unittest discover -s tests -v
python3.11 -m compileall -q src scripts probes tests
python3.11 scripts/run_baselines.py --help
python3.11 scripts/summarize_eval.py --help
python3.11 scripts/self_study.py --help
python3.11 probes/probe_colbert.py --output results/probe_colbert_attempt.json
```

The live ColBERT probe exited with status 1 because sentence-transformers is
not installed. PyTorch, Transformers, and PyArrow are also absent here.
No model baseline predictions, tokenizer measurements, generated self-study
questions, or teacher agreement rates were produced. The shared parquet
round-trip check remains pending alongside the PyTorch numerical checks.
The offline runner tests use explicit test doubles and produce no benchmark
results in this file.

Added notebooks/B1_Kaggle.ipynb and notebooks/SelfStudy_Kaggle.ipynb.
Their code cells pass syntax checks. They have not been executed on Kaggle.
Runtime memory feasibility for full LongMemEval histories remains unknown.

Primary interfaces inspected:

- https://huggingface.co/LiquidAI/LFM2-ColBERT-350M
- https://huggingface.co/LiquidAI/LFM3-1.7B
- https://huggingface.co/docs/transformers/main_classes/pipelines
- https://docs.pytorch.org/docs/stable/mps.html

Final verification on 2026-12-03 discovered 31 tests: 25 passed and 6 skipped.
Five skips require PyTorch, and one requires PyArrow. Both notebook documents
passed JSON parsing, unique cell-ID validation, and Python code-cell syntax
checks. Python source syntax and whitespace checks passed.

## Steps 8 through 12. Compiler and experiment implementation

Added differentiable option-logit reads, frozen-reader memory training,
fp32 memory optimizer parameters, BF16 artifact export, early stopping on
held-out synthetic questions, and resumable optimizer/RNG checkpoints.
Checkpoints save every 50 optimizer steps and at completion. Export metadata
checksums the tensor file to detect interrupted or mismatched writes.

Added a per-history slot sweep and a Kaggle scale-out notebook. The pilot
estimates cost only after a measured run. No GPU-hour estimate exists yet.
Added merged main tables and CIs, memory-size reporting, matched-cohort
findings, fixed-capacity layer/init/tau ablations, and four-day living-memory
comparisons with retained old teacher labels.

Implementation decisions to verify against the intended experiment:

- Token initialization captures a p-token packed sample of contiguous chunks,
  using positions 0..p-1. It avoids a full-history oracle prefill.
- The loss is mean tempered KL without an extra tau-squared factor.
- FP32 memory parameters are cast differentiably to the reader's dtype.
- Layer ablations fix total layer-slots, so slots per layer and the position
  offset vary with the number of selected layers.
- Living-memory retention uses fixed held-out synthetic day-one probes.
  Benchmark day-one accuracy is also reported where evidence permits it.
- Each new living-memory day resets optimizer state. Warm modes carry the
  previous best fp32 memory. Resume within a day restores the optimizer.
- Replay targets 20 percent of the update pool, with integer rounding and
  available-old-example limits. Replay never contains held-out probes.

No training loss, accuracy, GPU estimate, ablation ranking, retention curve,
or Mac update time has been measured. Real model forwards, safetensors
exports, parquet exports, and plotting remain pending on their dependencies.
The training numerical tests are present and skipped while PyTorch is absent.

Verification commands, run from the repository root:

```sh
PYTHONPATH=src python3.11 -m unittest discover -s tests -v
python3.11 -m compileall -q src scripts tests
python3.11 scripts/compile_memory.py --help
python3.11 scripts/scale_out.py --help
python3.11 scripts/main_results.py --help
python3.11 scripts/ablations.py --help
python3.11 scripts/living_memory.py --help
```

Primary source interfaces inspected for this phase:

- https://huggingface.co/LiquidAI/d1-2B/blob/cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41/slots.py
- https://huggingface.co/LiquidAI/d1-2B/blob/cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41/prompt.py
- https://huggingface.co/LiquidAI/d1-2B/blob/main/modeling_lfm3.py
- https://huggingface.co/LiquidAI/d1-2B/blob/main/modeling_lfm3_vl.py

Final verification on 2026-12-03 discovered 43 tests: 33 passed and 10 skipped.
Nine skipped checks need PyTorch, including one that also needs safetensors.
One skipped check needs PyArrow. CLI help, Python source syntax, and all three
notebook documents passed validation. No benchmark/model measurements were
produced by these checks.

Token-initialization source positions refer to the reader-formatted prefix,
including prompt markup and escaped state text. Reader revisions and option
ordering are recorded for resume and comparison consistency. Baseline
--revision can match the teacher commit. Living-memory output includes
relative retention against day one, with null ratios for zero starting accuracy.

## Design geometry used in the report

These are analytic settings from the proposal, rather than model measurements.
For six global layers, two K/V tables, four KV heads, head dimension 128 and
BF16 elements of two bytes, the tensor payload is
`6 * 2 * p * 4 * 128 * 2` bytes. Slot counts 256, 1024 and 2048 therefore
have payloads of 3, 12 and 24 MiB. File headers, model weights, local state
and activations are excluded.

## Steps 12 through 17. Final implementation phase

Reviewed the chronological update implementation and added native Mac sampler
integration, raw log retention, idle-subtracted energy, relative measurements,
and a local power-format probe. The native `/usr/bin/powermetrics --help`
command confirmed cpu_power and gpu_power samplers, the 100 ms interval
option, finite sample counts, and text output. No privileged sampling was run.

Added VL label scoring and short-answer evaluation, a VL interface probe,
and optional joint d1/VL distillation through the compiler. The two readers
are offloaded sequentially, and backward runs while the memory context remains
active. Added standard SDPA-mask injection for the sibling reader.

Added a local CLI and Gradio comparison app, a measured-data figure builder,
a five-page report builder, and local email/thread draft generation.
The figure builder currently records pending sources and emits no data plots.
The pitch builder currently marks the drafts pending because measured findings
and publication URLs are absent. The current email body contains 107 words;
the thread contains six posts. Those counts came from build_pitch.py.

Verification commands from the repository root:

```sh
PYTHONPATH=src python3.11 -m unittest discover -s tests -v
python3.11 -m compileall -q src scripts probes tests
python3.11 scripts/make_figures.py
python3.11 scripts/build_pitch.py
```

Observed 49 tests discovered, 37 passed and 12 skipped on 2026-12-03.
Eleven skips need PyTorch, including the safetensors-dependent resume check.
One skip needs PyArrow. The new passing tests cover power integration and
missing-sample rejection, string-judging semantics, and TeX escaping.
The Gradio app, VL reader, joint training, power sampling, and measured plots
remain unverified. This phase adds their implementations and probes.

Additional numerical verification on 2026-12-03: all 49 tests passed with no
skips using the existing Conda Python 3.13.7 and PyTorch 2.9.1 installation.
This includes injection gradients with checkpointing, SDPA masks, joint-reader
backward context, interrupted-training resume, frozen reader weights, BF16
artifact checks, and Parquet schema round trips. The project target remains
Python 3.11; this supplemental run does not establish target-version or real
model compatibility. A local DYLD_LIBRARY_PATH containing only a symlink to
Conda's libomp.dylib selected one OpenMP runtime without the unsafe
KMP_DUPLICATE_LIB_OK override. Arrow emitted sandboxed CPU-information warnings
but completed its round-trip check. Initial failures exposed a missing d1 mask
validation after adding SDPA support; this was fixed before the passing run.

The report compiled to exactly five pages and every page was visually reviewed.
Actual model weights, experimental artifacts, Gradio, and privileged power
sampling remain outside this verification.

## Step 3. Measured interface replay

Command run from the repository root

```sh
scripts/interface_test.py --input data/cache/interface_input.json --device mps
```

| Separator tokens | Memory source | Mean KL | Top-1 agreement |
| --- | --- | --- | --- |
| 0 | state_only | 0.080741364 | 0.9600 |
| 0 | question_conditioned | 0.0073590432 | 0.9800 |
| 16 | state_only | 0.091461545 | 0.9600 |
| 16 | question_conditioned | 0.0015713293 | 0.9800 |
| 64 | state_only | 0.091164403 | 0.9800 |
| 64 | question_conditioned | 0.001036769 | 1.0000 |
| 256 | state_only | 0.079165135 | 0.9800 |
| 256 | question_conditioned | 0.00013954309 | 1.0000 |

Self-study generate, command `scripts/self_study.py --stage generate --datasets locomo10 --output-dir data/self_study/locomo`

```json
{"tasks": 544, "failed_tasks": 59, "retried_replies": 204, "generated": 2900, "excluded_eval_overlap": 5, "excluded_duplicate": 101}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 1024 --steps 5 --batch-size 8 --device mps --output-dir results/locomo_smoke`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": [
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ]
    ],
    "config": {
      "slots": 1024,
      "steps": 5,
      "batch_size": 8,
      "learning_rate": 0.01,
      "tau": 1.0,
      "seed": 42,
      "init": "tokens",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 5,
  "best_step": 5,
  "validation_kl": 0.5134040183491178,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "sampled_chunks",
    "source_token_count": 19286,
    "source_positions": [
      228,
      229,
      230,
      231,
      232,
      233,
      234,
      235,
      236,
      237,
      238,
      239,
      240,
      241,
      242,
      243,
      244,
      245,
      246,
      247,
      248,
      249,
      250,
      251,
      252,
      253,
      254,
      255,
      256,
      257,
      258,
      259,
      260,
      261,
      262,
      263,
      264,
      265,
      266,
      267,
      268,
      269,
      270,
      271,
      272,
      273,
      274,
      275,
      276,
      277,
      278,
      279,
      280,
      281,
      282,
      283,
      284,
      285,
      286,
      287,
      288,
      289,
      290,
      291,
      1256,
      1257,
      1258,
      1259,
      1260,
      1261,
      1262,
      1263,
      1264,
      1265,
      1266,
      1267,
      1268,
      1269,
      1270,
      1271,
      1272,
      1273,
      1274,
      1275,
      1276,
      1277,
      1278,
      1279,
      1280,
      1281,
      1282,
      1283,
      1284,
      1285,
      1286,
      1287,
      1288,
      1289,
      1290,
      1291,
      1292,
      1293,
      1294,
      1295,
      1296,
      1297,
      1298,
      1299,
      1300,
      1301,
      1302,
      1303,
      1304,
      1305,
      1306,
      1307,
      1308,
      1309,
      1310,
      1311,
      1312,
      1313,
      1314,
      1315,
      1316,
      1317,
      1318,
      1319,
      2973,
      2974,
      2975,
      2976,
      2977,
      2978,
      2979,
      2980,
      2981,
      2982,
      2983,
      2984,
      2985,
      2986,
      2987,
      2988,
      2989,
      2990,
      2991,
      2992,
      2993,
      2994,
      2995,
      2996,
      2997,
      2998,
      2999,
      3000,
      3001,
      3002,
      3003,
      3004,
      3005,
      3006,
      3007,
      3008,
      3009,
      3010,
      3011,
      3012,
      3013,
      3014,
      3015,
      3016,
      3017,
      3018,
      3019,
      3020,
      3021,
      3022,
      3023,
      3024,
      3025,
      3026,
      3027,
      3028,
      3029,
      3030,
      3031,
      3032,
      3033,
      3034,
      3035,
      3036,
      4117,
      4118,
      4119,
      4120,
      4121,
      4122,
      4123,
      4124,
      4125,
      4126,
      4127,
      4128,
      4129,
      4130,
      4131,
      4132,
      4133,
      4134,
      4135,
      4136,
      4137,
      4138,
      4139,
      4140,
      4141,
      4142,
      4143,
      4144,
      4145,
      4146,
      4147,
      4148,
      4149,
      4150,
      4151,
      4152,
      4153,
      4154,
      4155,
      4156,
      4157,
      4158,
      4159,
      4160,
      4161,
      4162,
      4163,
      4164,
      4165,
      4166,
      4167,
      4168,
      4169,
      4170,
      4171,
      4172,
      4173,
      4174,
      4175,
      4176,
      4177,
      4178,
      4179,
      4180,
      5278,
      5279,
      5280,
      5281,
      5282,
      5283,
      5284,
      5285,
      5286,
      5287,
      5288,
      5289,
      5290,
      5291,
      5292,
      5293,
      5294,
      5295,
      5296,
      5297,
      5298,
      5299,
      5300,
      5301,
      5302,
      5303,
      5304,
      5305,
      5306,
      5307,
      5308,
      5309,
      5310,
      5311,
      5312,
      5313,
      5314,
      5315,
      5316,
      5317,
      5318,
      5319,
      5320,
      5321,
      5322,
      5323,
      5324,
      5325,
      5326,
      5327,
      5328,
      5329,
      5330,
      5331,
      5332,
      5333,
      5334,
      5335,
      5336,
      5337,
      5338,
      5339,
      5340,
      5341,
      6311,
      6312,
      6313,
      6314,
      6315,
      6316,
      6317,
      6318,
      6319,
      6320,
      6321,
      6322,
      6323,
      6324,
      6325,
      6326,
      6327,
      6328,
      6329,
      6330,
      6331,
      6332,
      6333,
      6334,
      6335,
      6336,
      6337,
      6338,
      6339,
      6340,
      6341,
      6342,
      6343,
      6344,
      6345,
      6346,
      6347,
      6348,
      6349,
      6350,
      6351,
      6352,
      6353,
      6354,
      6355,
      6356,
      6357,
      6358,
      6359,
      6360,
      6361,
      6362,
      6363,
      6364,
      6365,
      6366,
      6367,
      6368,
      6369,
      6370,
      6371,
      6372,
      6373,
      6374,
      7441,
      7442,
      7443,
      7444,
      7445,
      7446,
      7447,
      7448,
      7449,
      7450,
      7451,
      7452,
      7453,
      7454,
      7455,
      7456,
      7457,
      7458,
      7459,
      7460,
      7461,
      7462,
      7463,
      7464,
      7465,
      7466,
      7467,
      7468,
      7469,
      7470,
      7471,
      7472,
      7473,
      7474,
      7475,
      7476,
      7477,
      7478,
      7479,
      7480,
      7481,
      7482,
      7483,
      7484,
      7485,
      7486,
      7487,
      7488,
      7489,
      7490,
      7491,
      7492,
      7493,
      7494,
      7495,
      7496,
      7497,
      7498,
      7499,
      7500,
      7501,
      7502,
      7503,
      7504,
      9553,
      9554,
      9555,
      9556,
      9557,
      9558,
      9559,
      9560,
      9561,
      9562,
      9563,
      9564,
      9565,
      9566,
      9567,
      9568,
      9569,
      9570,
      9571,
      9572,
      9573,
      9574,
      9575,
      9576,
      9577,
      9578,
      9579,
      9580,
      9581,
      9582,
      9583,
      9584,
      9585,
      9586,
      9587,
      9588,
      9589,
      9590,
      9591,
      9592,
      9593,
      9594,
      9595,
      9596,
      9597,
      9598,
      9599,
      9600,
      9601,
      9602,
      9603,
      9604,
      9605,
      9606,
      9607,
      9608,
      9609,
      9610,
      9611,
      9612,
      9613,
      9614,
      9615,
      9616,
      9821,
      9822,
      9823,
      9824,
      9825,
      9826,
      9827,
      9828,
      9829,
      9830,
      9831,
      9832,
      9833,
      9834,
      9835,
      9836,
      9837,
      9838,
      9839,
      9840,
      9841,
      9842,
      9843,
      9844,
      9845,
      9846,
      9847,
      9848,
      9849,
      9850,
      9851,
      9852,
      9853,
      9854,
      9855,
      9856,
      9857,
      9858,
      9859,
      9860,
      9861,
      9862,
      9863,
      9864,
      9865,
      9866,
      9867,
      9868,
      9869,
      9870,
      9871,
      9872,
      9873,
      9874,
      9875,
      9876,
      9877,
      9878,
      9879,
      9880,
      9881,
      9882,
      9883,
      9884,
      11712,
      11713,
      11714,
      11715,
      11716,
      11717,
      11718,
      11719,
      11720,
      11721,
      11722,
      11723,
      11724,
      11725,
      11726,
      11727,
      11728,
      11729,
      11730,
      11731,
      11732,
      11733,
      11734,
      11735,
      11736,
      11737,
      11738,
      11739,
      11740,
      11741,
      11742,
      11743,
      11744,
      11745,
      11746,
      11747,
      11748,
      11749,
      11750,
      11751,
      11752,
      11753,
      11754,
      11755,
      11756,
      11757,
      11758,
      11759,
      11760,
      11761,
      11762,
      11763,
      11764,
      11765,
      11766,
      11767,
      11768,
      11769,
      11770,
      11771,
      11772,
      11773,
      11774,
      11775,
      12118,
      12119,
      12120,
      12121,
      12122,
      12123,
      12124,
      12125,
      12126,
      12127,
      12128,
      12129,
      12130,
      12131,
      12132,
      12133,
      12134,
      12135,
      12136,
      12137,
      12138,
      12139,
      12140,
      12141,
      12142,
      12143,
      12144,
      12145,
      12146,
      12147,
      12148,
      12149,
      12150,
      12151,
      12152,
      12153,
      12154,
      12155,
      12156,
      12157,
      12158,
      12159,
      12160,
      12161,
      12162,
      12163,
      12164,
      12165,
      12166,
      12167,
      12168,
      12169,
      12170,
      12171,
      12172,
      12173,
      12174,
      12175,
      12176,
      12177,
      12178,
      12179,
      12180,
      12181,
      13320,
      13321,
      13322,
      13323,
      13324,
      13325,
      13326,
      13327,
      13328,
      13329,
      13330,
      13331,
      13332,
      13333,
      13334,
      13335,
      13336,
      13337,
      13338,
      13339,
      13340,
      13341,
      13342,
      13343,
      13344,
      13345,
      13346,
      13347,
      13348,
      13349,
      13350,
      13351,
      13352,
      13353,
      13354,
      13355,
      13356,
      13357,
      13358,
      13359,
      13360,
      13361,
      13362,
      13363,
      13364,
      13365,
      13366,
      13367,
      13368,
      13369,
      13370,
      13371,
      13372,
      13373,
      13374,
      13375,
      13376,
      13377,
      13378,
      13379,
      13380,
      13381,
      13382,
      13383,
      14655,
      14656,
      14657,
      14658,
      14659,
      14660,
      14661,
      14662,
      14663,
      14664,
      14665,
      14666,
      14667,
      14668,
      14669,
      14670,
      14671,
      14672,
      14673,
      14674,
      14675,
      14676,
      14677,
      14678,
      14679,
      14680,
      14681,
      14682,
      14683,
      14684,
      14685,
      14686,
      14687,
      14688,
      14689,
      14690,
      14691,
      14692,
      14693,
      14694,
      14695,
      14696,
      14697,
      14698,
      14699,
      14700,
      14701,
      14702,
      14703,
      14704,
      14705,
      14706,
      14707,
      14708,
      14709,
      14710,
      14711,
      14712,
      14713,
      14714,
      14715,
      14716,
      14717,
      14718,
      16116,
      16117,
      16118,
      16119,
      16120,
      16121,
      16122,
      16123,
      16124,
      16125,
      16126,
      16127,
      16128,
      16129,
      16130,
      16131,
      16132,
      16133,
      16134,
      16135,
      16136,
      16137,
      16138,
      16139,
      16140,
      16141,
      16142,
      16143,
      16144,
      16145,
      16146,
      16147,
      16148,
      16149,
      16150,
      16151,
      16152,
      16153,
      16154,
      16155,
      16156,
      16157,
      16158,
      16159,
      16160,
      16161,
      16162,
      16163,
      16164,
      16165,
      16166,
      16167,
      16168,
      16169,
      16170,
      16171,
      16172,
      16173,
      16174,
      16175,
      16176,
      16177,
      16178,
      16179,
      17351,
      17352,
      17353,
      17354,
      17355,
      17356,
      17357,
      17358,
      17359,
      17360,
      17361,
      17362,
      17363,
      17364,
      17365,
      17366,
      17367,
      17368,
      17369,
      17370,
      17371,
      17372,
      17373,
      17374,
      17375,
      17376,
      17377,
      17378,
      17379,
      17380,
      17381,
      17382,
      17383,
      17384,
      17385,
      17386,
      17387,
      17388,
      17389,
      17390,
      17391,
      17392,
      17393,
      17394,
      17395,
      17396,
      17397,
      17398,
      17399,
      17400,
      17401,
      17402,
      17403,
      17404,
      17405,
      17406,
      17407,
      17408,
      17409,
      17410,
      17411,
      17412,
      17413,
      17414,
      19114,
      19115,
      19116,
      19117,
      19118,
      19119,
      19120,
      19121,
      19122,
      19123,
      19124,
      19125,
      19126,
      19127,
      19128,
      19129,
      19130,
      19131,
      19132,
      19133,
      19134,
      19135,
      19136,
      19137,
      19138,
      19139,
      19140,
      19141,
      19142,
      19143,
      19144,
      19145,
      19146,
      19147,
      19148,
      19149,
      19150,
      19151,
      19152,
      19153,
      19154,
      19155,
      19156,
      19157,
      19158,
      19159,
      19160,
      19161,
      19162,
      19163,
      19164,
      19165,
      19166,
      19167,
      19168,
      19169,
      19170,
      19171,
      19172,
      19173,
      19174,
      19175,
      19176,
      19177
    ],
    "source_includes_prompt_markup": true,
    "positions_in_capture": "sampled chunks packed at positions 0..p-1"
  },
  "compile_seconds": 31.066843167005572,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.5177807194500929,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 1024 --steps 200 --batch-size 8 --device mps --output-dir results/compile/conv-26-p1024`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": [
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ]
    ],
    "config": {
      "slots": 1024,
      "steps": 200,
      "batch_size": 8,
      "learning_rate": 0.01,
      "tau": 1.0,
      "seed": 42,
      "init": "tokens",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 120,
  "best_step": 20,
  "validation_kl": 0.41619730989138287,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "sampled_chunks",
    "source_token_count": 19286,
    "source_positions": [
      228,
      229,
      230,
      231,
      232,
      233,
      234,
      235,
      236,
      237,
      238,
      239,
      240,
      241,
      242,
      243,
      244,
      245,
      246,
      247,
      248,
      249,
      250,
      251,
      252,
      253,
      254,
      255,
      256,
      257,
      258,
      259,
      260,
      261,
      262,
      263,
      264,
      265,
      266,
      267,
      268,
      269,
      270,
      271,
      272,
      273,
      274,
      275,
      276,
      277,
      278,
      279,
      280,
      281,
      282,
      283,
      284,
      285,
      286,
      287,
      288,
      289,
      290,
      291,
      1256,
      1257,
      1258,
      1259,
      1260,
      1261,
      1262,
      1263,
      1264,
      1265,
      1266,
      1267,
      1268,
      1269,
      1270,
      1271,
      1272,
      1273,
      1274,
      1275,
      1276,
      1277,
      1278,
      1279,
      1280,
      1281,
      1282,
      1283,
      1284,
      1285,
      1286,
      1287,
      1288,
      1289,
      1290,
      1291,
      1292,
      1293,
      1294,
      1295,
      1296,
      1297,
      1298,
      1299,
      1300,
      1301,
      1302,
      1303,
      1304,
      1305,
      1306,
      1307,
      1308,
      1309,
      1310,
      1311,
      1312,
      1313,
      1314,
      1315,
      1316,
      1317,
      1318,
      1319,
      2973,
      2974,
      2975,
      2976,
      2977,
      2978,
      2979,
      2980,
      2981,
      2982,
      2983,
      2984,
      2985,
      2986,
      2987,
      2988,
      2989,
      2990,
      2991,
      2992,
      2993,
      2994,
      2995,
      2996,
      2997,
      2998,
      2999,
      3000,
      3001,
      3002,
      3003,
      3004,
      3005,
      3006,
      3007,
      3008,
      3009,
      3010,
      3011,
      3012,
      3013,
      3014,
      3015,
      3016,
      3017,
      3018,
      3019,
      3020,
      3021,
      3022,
      3023,
      3024,
      3025,
      3026,
      3027,
      3028,
      3029,
      3030,
      3031,
      3032,
      3033,
      3034,
      3035,
      3036,
      4117,
      4118,
      4119,
      4120,
      4121,
      4122,
      4123,
      4124,
      4125,
      4126,
      4127,
      4128,
      4129,
      4130,
      4131,
      4132,
      4133,
      4134,
      4135,
      4136,
      4137,
      4138,
      4139,
      4140,
      4141,
      4142,
      4143,
      4144,
      4145,
      4146,
      4147,
      4148,
      4149,
      4150,
      4151,
      4152,
      4153,
      4154,
      4155,
      4156,
      4157,
      4158,
      4159,
      4160,
      4161,
      4162,
      4163,
      4164,
      4165,
      4166,
      4167,
      4168,
      4169,
      4170,
      4171,
      4172,
      4173,
      4174,
      4175,
      4176,
      4177,
      4178,
      4179,
      4180,
      5278,
      5279,
      5280,
      5281,
      5282,
      5283,
      5284,
      5285,
      5286,
      5287,
      5288,
      5289,
      5290,
      5291,
      5292,
      5293,
      5294,
      5295,
      5296,
      5297,
      5298,
      5299,
      5300,
      5301,
      5302,
      5303,
      5304,
      5305,
      5306,
      5307,
      5308,
      5309,
      5310,
      5311,
      5312,
      5313,
      5314,
      5315,
      5316,
      5317,
      5318,
      5319,
      5320,
      5321,
      5322,
      5323,
      5324,
      5325,
      5326,
      5327,
      5328,
      5329,
      5330,
      5331,
      5332,
      5333,
      5334,
      5335,
      5336,
      5337,
      5338,
      5339,
      5340,
      5341,
      6311,
      6312,
      6313,
      6314,
      6315,
      6316,
      6317,
      6318,
      6319,
      6320,
      6321,
      6322,
      6323,
      6324,
      6325,
      6326,
      6327,
      6328,
      6329,
      6330,
      6331,
      6332,
      6333,
      6334,
      6335,
      6336,
      6337,
      6338,
      6339,
      6340,
      6341,
      6342,
      6343,
      6344,
      6345,
      6346,
      6347,
      6348,
      6349,
      6350,
      6351,
      6352,
      6353,
      6354,
      6355,
      6356,
      6357,
      6358,
      6359,
      6360,
      6361,
      6362,
      6363,
      6364,
      6365,
      6366,
      6367,
      6368,
      6369,
      6370,
      6371,
      6372,
      6373,
      6374,
      7441,
      7442,
      7443,
      7444,
      7445,
      7446,
      7447,
      7448,
      7449,
      7450,
      7451,
      7452,
      7453,
      7454,
      7455,
      7456,
      7457,
      7458,
      7459,
      7460,
      7461,
      7462,
      7463,
      7464,
      7465,
      7466,
      7467,
      7468,
      7469,
      7470,
      7471,
      7472,
      7473,
      7474,
      7475,
      7476,
      7477,
      7478,
      7479,
      7480,
      7481,
      7482,
      7483,
      7484,
      7485,
      7486,
      7487,
      7488,
      7489,
      7490,
      7491,
      7492,
      7493,
      7494,
      7495,
      7496,
      7497,
      7498,
      7499,
      7500,
      7501,
      7502,
      7503,
      7504,
      9553,
      9554,
      9555,
      9556,
      9557,
      9558,
      9559,
      9560,
      9561,
      9562,
      9563,
      9564,
      9565,
      9566,
      9567,
      9568,
      9569,
      9570,
      9571,
      9572,
      9573,
      9574,
      9575,
      9576,
      9577,
      9578,
      9579,
      9580,
      9581,
      9582,
      9583,
      9584,
      9585,
      9586,
      9587,
      9588,
      9589,
      9590,
      9591,
      9592,
      9593,
      9594,
      9595,
      9596,
      9597,
      9598,
      9599,
      9600,
      9601,
      9602,
      9603,
      9604,
      9605,
      9606,
      9607,
      9608,
      9609,
      9610,
      9611,
      9612,
      9613,
      9614,
      9615,
      9616,
      9821,
      9822,
      9823,
      9824,
      9825,
      9826,
      9827,
      9828,
      9829,
      9830,
      9831,
      9832,
      9833,
      9834,
      9835,
      9836,
      9837,
      9838,
      9839,
      9840,
      9841,
      9842,
      9843,
      9844,
      9845,
      9846,
      9847,
      9848,
      9849,
      9850,
      9851,
      9852,
      9853,
      9854,
      9855,
      9856,
      9857,
      9858,
      9859,
      9860,
      9861,
      9862,
      9863,
      9864,
      9865,
      9866,
      9867,
      9868,
      9869,
      9870,
      9871,
      9872,
      9873,
      9874,
      9875,
      9876,
      9877,
      9878,
      9879,
      9880,
      9881,
      9882,
      9883,
      9884,
      11712,
      11713,
      11714,
      11715,
      11716,
      11717,
      11718,
      11719,
      11720,
      11721,
      11722,
      11723,
      11724,
      11725,
      11726,
      11727,
      11728,
      11729,
      11730,
      11731,
      11732,
      11733,
      11734,
      11735,
      11736,
      11737,
      11738,
      11739,
      11740,
      11741,
      11742,
      11743,
      11744,
      11745,
      11746,
      11747,
      11748,
      11749,
      11750,
      11751,
      11752,
      11753,
      11754,
      11755,
      11756,
      11757,
      11758,
      11759,
      11760,
      11761,
      11762,
      11763,
      11764,
      11765,
      11766,
      11767,
      11768,
      11769,
      11770,
      11771,
      11772,
      11773,
      11774,
      11775,
      12118,
      12119,
      12120,
      12121,
      12122,
      12123,
      12124,
      12125,
      12126,
      12127,
      12128,
      12129,
      12130,
      12131,
      12132,
      12133,
      12134,
      12135,
      12136,
      12137,
      12138,
      12139,
      12140,
      12141,
      12142,
      12143,
      12144,
      12145,
      12146,
      12147,
      12148,
      12149,
      12150,
      12151,
      12152,
      12153,
      12154,
      12155,
      12156,
      12157,
      12158,
      12159,
      12160,
      12161,
      12162,
      12163,
      12164,
      12165,
      12166,
      12167,
      12168,
      12169,
      12170,
      12171,
      12172,
      12173,
      12174,
      12175,
      12176,
      12177,
      12178,
      12179,
      12180,
      12181,
      13320,
      13321,
      13322,
      13323,
      13324,
      13325,
      13326,
      13327,
      13328,
      13329,
      13330,
      13331,
      13332,
      13333,
      13334,
      13335,
      13336,
      13337,
      13338,
      13339,
      13340,
      13341,
      13342,
      13343,
      13344,
      13345,
      13346,
      13347,
      13348,
      13349,
      13350,
      13351,
      13352,
      13353,
      13354,
      13355,
      13356,
      13357,
      13358,
      13359,
      13360,
      13361,
      13362,
      13363,
      13364,
      13365,
      13366,
      13367,
      13368,
      13369,
      13370,
      13371,
      13372,
      13373,
      13374,
      13375,
      13376,
      13377,
      13378,
      13379,
      13380,
      13381,
      13382,
      13383,
      14655,
      14656,
      14657,
      14658,
      14659,
      14660,
      14661,
      14662,
      14663,
      14664,
      14665,
      14666,
      14667,
      14668,
      14669,
      14670,
      14671,
      14672,
      14673,
      14674,
      14675,
      14676,
      14677,
      14678,
      14679,
      14680,
      14681,
      14682,
      14683,
      14684,
      14685,
      14686,
      14687,
      14688,
      14689,
      14690,
      14691,
      14692,
      14693,
      14694,
      14695,
      14696,
      14697,
      14698,
      14699,
      14700,
      14701,
      14702,
      14703,
      14704,
      14705,
      14706,
      14707,
      14708,
      14709,
      14710,
      14711,
      14712,
      14713,
      14714,
      14715,
      14716,
      14717,
      14718,
      16116,
      16117,
      16118,
      16119,
      16120,
      16121,
      16122,
      16123,
      16124,
      16125,
      16126,
      16127,
      16128,
      16129,
      16130,
      16131,
      16132,
      16133,
      16134,
      16135,
      16136,
      16137,
      16138,
      16139,
      16140,
      16141,
      16142,
      16143,
      16144,
      16145,
      16146,
      16147,
      16148,
      16149,
      16150,
      16151,
      16152,
      16153,
      16154,
      16155,
      16156,
      16157,
      16158,
      16159,
      16160,
      16161,
      16162,
      16163,
      16164,
      16165,
      16166,
      16167,
      16168,
      16169,
      16170,
      16171,
      16172,
      16173,
      16174,
      16175,
      16176,
      16177,
      16178,
      16179,
      17351,
      17352,
      17353,
      17354,
      17355,
      17356,
      17357,
      17358,
      17359,
      17360,
      17361,
      17362,
      17363,
      17364,
      17365,
      17366,
      17367,
      17368,
      17369,
      17370,
      17371,
      17372,
      17373,
      17374,
      17375,
      17376,
      17377,
      17378,
      17379,
      17380,
      17381,
      17382,
      17383,
      17384,
      17385,
      17386,
      17387,
      17388,
      17389,
      17390,
      17391,
      17392,
      17393,
      17394,
      17395,
      17396,
      17397,
      17398,
      17399,
      17400,
      17401,
      17402,
      17403,
      17404,
      17405,
      17406,
      17407,
      17408,
      17409,
      17410,
      17411,
      17412,
      17413,
      17414,
      19114,
      19115,
      19116,
      19117,
      19118,
      19119,
      19120,
      19121,
      19122,
      19123,
      19124,
      19125,
      19126,
      19127,
      19128,
      19129,
      19130,
      19131,
      19132,
      19133,
      19134,
      19135,
      19136,
      19137,
      19138,
      19139,
      19140,
      19141,
      19142,
      19143,
      19144,
      19145,
      19146,
      19147,
      19148,
      19149,
      19150,
      19151,
      19152,
      19153,
      19154,
      19155,
      19156,
      19157,
      19158,
      19159,
      19160,
      19161,
      19162,
      19163,
      19164,
      19165,
      19166,
      19167,
      19168,
      19169,
      19170,
      19171,
      19172,
      19173,
      19174,
      19175,
      19176,
      19177
    ],
    "source_includes_prompt_markup": true,
    "positions_in_capture": "sampled chunks packed at positions 0..p-1"
  },
  "compile_seconds": 411.66948908299673,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 6.861158151383279,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-30 --slots 1024 --steps 200 --batch-size 8 --device mps --output-dir results/compile/conv-30-p1024`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-30",
  "identity": {
    "history_id": "locomo:conv-30",
    "sessions": "b0d21a70d6044e44ff9b6b4d9ecbb008c2fa09d842af2c4a54114c1bcf962bb7",
    "train_records": "af54685e5b988f2f67c3f1d522bbe3b51ea9d8aa2b0be669655b3a27021505d2",
    "validation_records": "f0dd19c24eb61aa96a70434811c23b5843cc612a2bc0c4c31b3d605946301580",
    "option_orders": [
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ]
    ],
    "config": {
      "slots": 1024,
      "steps": 200,
      "batch_size": 8,
      "learning_rate": 0.01,
      "tau": 1.0,
      "seed": 42,
      "init": "tokens",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 180,
  "best_step": 80,
  "validation_kl": 0.22333264000275554,
  "train_questions": 148,
  "validation_questions": 17,
  "initialization": {
    "kind": "sampled_chunks",
    "source_token_count": 15219,
    "source_positions": [
      654,
      655,
      656,
      657,
      658,
      659,
      660,
      661,
      662,
      663,
      664,
      665,
      666,
      667,
      668,
      669,
      670,
      671,
      672,
      673,
      674,
      675,
      676,
      677,
      678,
      679,
      680,
      681,
      682,
      683,
      684,
      685,
      686,
      687,
      688,
      689,
      690,
      691,
      692,
      693,
      694,
      695,
      696,
      697,
      698,
      699,
      700,
      701,
      702,
      703,
      704,
      705,
      706,
      707,
      708,
      709,
      710,
      711,
      712,
      713,
      714,
      715,
      716,
      717,
      1065,
      1066,
      1067,
      1068,
      1069,
      1070,
      1071,
      1072,
      1073,
      1074,
      1075,
      1076,
      1077,
      1078,
      1079,
      1080,
      1081,
      1082,
      1083,
      1084,
      1085,
      1086,
      1087,
      1088,
      1089,
      1090,
      1091,
      1092,
      1093,
      1094,
      1095,
      1096,
      1097,
      1098,
      1099,
      1100,
      1101,
      1102,
      1103,
      1104,
      1105,
      1106,
      1107,
      1108,
      1109,
      1110,
      1111,
      1112,
      1113,
      1114,
      1115,
      1116,
      1117,
      1118,
      1119,
      1120,
      1121,
      1122,
      1123,
      1124,
      1125,
      1126,
      1127,
      1128,
      1927,
      1928,
      1929,
      1930,
      1931,
      1932,
      1933,
      1934,
      1935,
      1936,
      1937,
      1938,
      1939,
      1940,
      1941,
      1942,
      1943,
      1944,
      1945,
      1946,
      1947,
      1948,
      1949,
      1950,
      1951,
      1952,
      1953,
      1954,
      1955,
      1956,
      1957,
      1958,
      1959,
      1960,
      1961,
      1962,
      1963,
      1964,
      1965,
      1966,
      1967,
      1968,
      1969,
      1970,
      1971,
      1972,
      1973,
      1974,
      1975,
      1976,
      1977,
      1978,
      1979,
      1980,
      1981,
      1982,
      1983,
      1984,
      1985,
      1986,
      1987,
      1988,
      1989,
      1990,
      3612,
      3613,
      3614,
      3615,
      3616,
      3617,
      3618,
      3619,
      3620,
      3621,
      3622,
      3623,
      3624,
      3625,
      3626,
      3627,
      3628,
      3629,
      3630,
      3631,
      3632,
      3633,
      3634,
      3635,
      3636,
      3637,
      3638,
      3639,
      3640,
      3641,
      3642,
      3643,
      3644,
      3645,
      3646,
      3647,
      3648,
      3649,
      3650,
      3651,
      3652,
      3653,
      3654,
      3655,
      3656,
      3657,
      3658,
      3659,
      3660,
      3661,
      3662,
      3663,
      3664,
      3665,
      3666,
      3667,
      3668,
      3669,
      3670,
      3671,
      3672,
      3673,
      3674,
      3675,
      4085,
      4086,
      4087,
      4088,
      4089,
      4090,
      4091,
      4092,
      4093,
      4094,
      4095,
      4096,
      4097,
      4098,
      4099,
      4100,
      4101,
      4102,
      4103,
      4104,
      4105,
      4106,
      4107,
      4108,
      4109,
      4110,
      4111,
      4112,
      4113,
      4114,
      4115,
      4116,
      4117,
      4118,
      4119,
      4120,
      4121,
      4122,
      4123,
      4124,
      4125,
      4126,
      4127,
      4128,
      4129,
      4130,
      4131,
      4132,
      4133,
      4134,
      4135,
      4136,
      4137,
      4138,
      4139,
      4140,
      4141,
      4142,
      4143,
      4144,
      4145,
      4146,
      4147,
      4148,
      5005,
      5006,
      5007,
      5008,
      5009,
      5010,
      5011,
      5012,
      5013,
      5014,
      5015,
      5016,
      5017,
      5018,
      5019,
      5020,
      5021,
      5022,
      5023,
      5024,
      5025,
      5026,
      5027,
      5028,
      5029,
      5030,
      5031,
      5032,
      5033,
      5034,
      5035,
      5036,
      5037,
      5038,
      5039,
      5040,
      5041,
      5042,
      5043,
      5044,
      5045,
      5046,
      5047,
      5048,
      5049,
      5050,
      5051,
      5052,
      5053,
      5054,
      5055,
      5056,
      5057,
      5058,
      5059,
      5060,
      5061,
      5062,
      5063,
      5064,
      5065,
      5066,
      5067,
      5068,
      5935,
      5936,
      5937,
      5938,
      5939,
      5940,
      5941,
      5942,
      5943,
      5944,
      5945,
      5946,
      5947,
      5948,
      5949,
      5950,
      5951,
      5952,
      5953,
      5954,
      5955,
      5956,
      5957,
      5958,
      5959,
      5960,
      5961,
      5962,
      5963,
      5964,
      5965,
      5966,
      5967,
      5968,
      5969,
      5970,
      5971,
      5972,
      5973,
      5974,
      5975,
      5976,
      5977,
      5978,
      5979,
      5980,
      5981,
      5982,
      5983,
      5984,
      5985,
      5986,
      5987,
      5988,
      5989,
      5990,
      5991,
      5992,
      5993,
      5994,
      5995,
      5996,
      5997,
      5998,
      6800,
      6801,
      6802,
      6803,
      6804,
      6805,
      6806,
      6807,
      6808,
      6809,
      6810,
      6811,
      6812,
      6813,
      6814,
      6815,
      6816,
      6817,
      6818,
      6819,
      6820,
      6821,
      6822,
      6823,
      6824,
      6825,
      6826,
      6827,
      6828,
      6829,
      6830,
      6831,
      6832,
      6833,
      6834,
      6835,
      6836,
      6837,
      6838,
      6839,
      6840,
      6841,
      6842,
      6843,
      6844,
      6845,
      6846,
      6847,
      6848,
      6849,
      6850,
      6851,
      6852,
      6853,
      6854,
      6855,
      6856,
      6857,
      6858,
      6859,
      6860,
      6861,
      6862,
      6863,
      8363,
      8364,
      8365,
      8366,
      8367,
      8368,
      8369,
      8370,
      8371,
      8372,
      8373,
      8374,
      8375,
      8376,
      8377,
      8378,
      8379,
      8380,
      8381,
      8382,
      8383,
      8384,
      8385,
      8386,
      8387,
      8388,
      8389,
      8390,
      8391,
      8392,
      8393,
      8394,
      8395,
      8396,
      8397,
      8398,
      8399,
      8400,
      8401,
      8402,
      8403,
      8404,
      8405,
      8406,
      8407,
      8408,
      8409,
      8410,
      8411,
      8412,
      8413,
      8414,
      8415,
      8416,
      8417,
      8418,
      8419,
      8420,
      8421,
      8422,
      8423,
      8424,
      8425,
      8426,
      8664,
      8665,
      8666,
      8667,
      8668,
      8669,
      8670,
      8671,
      8672,
      8673,
      8674,
      8675,
      8676,
      8677,
      8678,
      8679,
      8680,
      8681,
      8682,
      8683,
      8684,
      8685,
      8686,
      8687,
      8688,
      8689,
      8690,
      8691,
      8692,
      8693,
      8694,
      8695,
      8696,
      8697,
      8698,
      8699,
      8700,
      8701,
      8702,
      8703,
      8704,
      8705,
      8706,
      8707,
      8708,
      8709,
      8710,
      8711,
      8712,
      8713,
      8714,
      8715,
      8716,
      8717,
      8718,
      8719,
      8720,
      8721,
      8722,
      8723,
      8724,
      8725,
      8726,
      8727,
      10203,
      10204,
      10205,
      10206,
      10207,
      10208,
      10209,
      10210,
      10211,
      10212,
      10213,
      10214,
      10215,
      10216,
      10217,
      10218,
      10219,
      10220,
      10221,
      10222,
      10223,
      10224,
      10225,
      10226,
      10227,
      10228,
      10229,
      10230,
      10231,
      10232,
      10233,
      10234,
      10235,
      10236,
      10237,
      10238,
      10239,
      10240,
      10241,
      10242,
      10243,
      10244,
      10245,
      10246,
      10247,
      10248,
      10249,
      10250,
      10251,
      10252,
      10253,
      10254,
      10255,
      10256,
      10257,
      10258,
      10259,
      10260,
      10261,
      10262,
      10263,
      10264,
      10265,
      10266,
      11221,
      11222,
      11223,
      11224,
      11225,
      11226,
      11227,
      11228,
      11229,
      11230,
      11231,
      11232,
      11233,
      11234,
      11235,
      11236,
      11237,
      11238,
      11239,
      11240,
      11241,
      11242,
      11243,
      11244,
      11245,
      11246,
      11247,
      11248,
      11249,
      11250,
      11251,
      11252,
      11253,
      11254,
      11255,
      11256,
      11257,
      11258,
      11259,
      11260,
      11261,
      11262,
      11263,
      11264,
      11265,
      11266,
      11267,
      11268,
      11269,
      11270,
      11271,
      11272,
      11273,
      11274,
      11275,
      11276,
      11277,
      11278,
      11279,
      11280,
      11281,
      11282,
      11283,
      11284,
      11972,
      11973,
      11974,
      11975,
      11976,
      11977,
      11978,
      11979,
      11980,
      11981,
      11982,
      11983,
      11984,
      11985,
      11986,
      11987,
      11988,
      11989,
      11990,
      11991,
      11992,
      11993,
      11994,
      11995,
      11996,
      11997,
      11998,
      11999,
      12000,
      12001,
      12002,
      12003,
      12004,
      12005,
      12006,
      12007,
      12008,
      12009,
      12010,
      12011,
      12012,
      12013,
      12014,
      12015,
      12016,
      12017,
      12018,
      12019,
      12020,
      12021,
      12022,
      12023,
      12024,
      12025,
      12026,
      12027,
      12028,
      12029,
      12030,
      12031,
      12032,
      12033,
      12034,
      12035,
      12454,
      12455,
      12456,
      12457,
      12458,
      12459,
      12460,
      12461,
      12462,
      12463,
      12464,
      12465,
      12466,
      12467,
      12468,
      12469,
      12470,
      12471,
      12472,
      12473,
      12474,
      12475,
      12476,
      12477,
      12478,
      12479,
      12480,
      12481,
      12482,
      12483,
      12484,
      12485,
      12486,
      12487,
      12488,
      12489,
      12490,
      12491,
      12492,
      12493,
      12494,
      12495,
      12496,
      12497,
      12498,
      12499,
      12500,
      12501,
      12502,
      12503,
      12504,
      12505,
      12506,
      12507,
      12508,
      12509,
      12510,
      12511,
      12512,
      12513,
      12514,
      12515,
      12516,
      12517,
      13920,
      13921,
      13922,
      13923,
      13924,
      13925,
      13926,
      13927,
      13928,
      13929,
      13930,
      13931,
      13932,
      13933,
      13934,
      13935,
      13936,
      13937,
      13938,
      13939,
      13940,
      13941,
      13942,
      13943,
      13944,
      13945,
      13946,
      13947,
      13948,
      13949,
      13950,
      13951,
      13952,
      13953,
      13954,
      13955,
      13956,
      13957,
      13958,
      13959,
      13960,
      13961,
      13962,
      13963,
      13964,
      13965,
      13966,
      13967,
      13968,
      13969,
      13970,
      13971,
      13972,
      13973,
      13974,
      13975,
      13976,
      13977,
      13978,
      13979,
      13980,
      13981,
      13982,
      13983,
      14699,
      14700,
      14701,
      14702,
      14703,
      14704,
      14705,
      14706,
      14707,
      14708,
      14709,
      14710,
      14711,
      14712,
      14713,
      14714,
      14715,
      14716,
      14717,
      14718,
      14719,
      14720,
      14721,
      14722,
      14723,
      14724,
      14725,
      14726,
      14727,
      14728,
      14729,
      14730,
      14731,
      14732,
      14733,
      14734,
      14735,
      14736,
      14737,
      14738,
      14739,
      14740,
      14741,
      14742,
      14743,
      14744,
      14745,
      14746,
      14747,
      14748,
      14749,
      14750,
      14751,
      14752,
      14753,
      14754,
      14755,
      14756,
      14757,
      14758,
      14759,
      14760,
      14761,
      14762
    ],
    "source_includes_prompt_markup": true,
    "positions_in_capture": "sampled chunks packed at positions 0..p-1"
  },
  "compile_seconds": 723.1152623749804,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 12.051921039583005,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

---

# Real-model runs, Dec 2026 (MacBook Pro M4 16 GB + Kaggle T4)

Everything above this line is the earlier implementation log. Everything below
was measured with the real Liquid models. Raw outputs live under `results/`.

## Environment

Python 3.11.14 venv, torch 2.15.0, transformers 5.19.0 (pinned; 5.25 breaks the
checkpoints' remote code via `kernels` 0.19.1). 50/50 unit tests pass, 0 skips
(`results/logs/tests_py311.log`). Models pinned: d1-2B `8d1a2371`, LFM3-1.7B GGUF
`cd0c74c5` (QAD Q4_0 via llama.cpp 1.1.0), LFM2-ColBERT-350M `9d727d79`.
d1 runs in bf16 on MPS and on the T4.

## Probes

- `probes/probe_configs.py`: 24 layers, global attention at 2, 6, 10, 14, 18, 22;
  4 KV heads x 128. Matches the proposal. (`results/probe_configs.txt`)
- `probes/probe_d1.py --device mps`: 3/3 correct, calibration temperature 1.337.
  The d1 mask lets state tokens attend to question tokens. (`results/probe_d1.json`)
- `probes/probe_parity.py`: adapter vs official `model.system_one` max abs diff 0.0;
  differentiable logits vs inference 1.0e-7; one-at-a-time vs packed questions:
  argmax agrees 6/6, probabilities move up to 0.143. (`results/probe_parity.json`)

## Data

LongMemEval-S original release (dataset commit `2ec2a557`), 60 histories, seed 42,
abstention removed. 15 of 500 haystacks repeat a session verbatim at a later date;
both copies are kept with a `#2` id suffix. d1 token counts: 104,959 to 109,947
(median 107,792). LoCoMo-10: 10 histories, 15,212 to 28,680 tokens, 1,540
questions. Eval Choices: 1,583 written; 17 LoCoMo questions excluded (list-valued
golds where LFM3-1.7B never returned 3 valid distractors in 5 tries; ids and
reasons in `data/cache/eval_choices.json`). Automatic distractor screen flags 125
of 1,583 (`results/choice_review.json`); tables report accuracy with and without them.

## Interface test (the core claim)

`scripts/interface_test.py --input data/cache/interface_input.json --device mps`,
conv-26, 7,790-token state, 50 self-study questions (`results/interface_test.json`).

| Separator | State-only K/V: KL / top-1 | Question-conditioned K/V: KL / top-1 |
| --- | --- | --- |
| 0 | 0.081 / 0.96 | 0.0074 / 0.98 |
| 16 | 0.091 / 0.96 | 0.0016 / 0.98 |
| 64 | 0.091 / 0.98 | 0.0010 / 1.00 |
| 256 | 0.079 / 0.98 | 0.00014 / 1.00 |

With a 256-token gap, the 6 global layers' K/V carry essentially everything d1
needs. A reusable cache built without the question keeps a KL gap of about 0.08
because d1's state tokens read the question.

## Long-state feasibility (B1 on LongMemEval-S)

- Mac M4 16 GB, MPS: full read of a 104,959-token history fails, MPS out of memory
  (`results/probe_long_prefill.json`).
- Kaggle T4 16 GB: full read of a 106,995-token history fails, tried to allocate
  26.14 GiB. B2 (last 32K tokens) also fails, an 8.02 GiB attention allocation
  (`results/kaggle_lme_t4/`).

So on 16 GB hardware d1-2B cannot read these histories at all, truncated to 32K
or not. No LongMemEval accuracy is reported.

## Self-study (LoCoMo)

544 generation tasks: 59 failed after 3 tries, 2,900 questions, 5 removed for
matching eval questions, 101 duplicates. Teacher labels (d1 reading only the
source sessions) were finished for conv-26, conv-30 and conv-41 before I stopped
for time: 733 candidates, 629 kept (86%).

## Main comparison (LoCoMo conv-26 + conv-30, same 232 questions)

`scripts/final_table.py` -> `results/final_table.md`, `results/final_summary.json`.
Memory: p = 1024 slots in all 6 global layers, 12 MiB bf16, 200 max steps,
batch 8, lr 0.01, early stopping on held-out synthetic questions only.

| Method | Histories | n | Accuracy (95% CI) | Unflagged acc. | ECE | Brier | s per call |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1_full | 2 | 232 | 0.927 (0.892-0.957) | 0.941 | 0.071 | 0.118 | 69.1 |
| B3_k3 | 2 | 232 | 0.918 (0.879-0.953) | 0.922 | 0.060 | 0.119 | 9.4 |
| B3_k5 | 2 | 209 | 0.928 (0.890-0.957) | 0.944 | 0.058 | 0.122 | 19.4 |
| Z_p1024 (lr 0.01) | 2 | 232 | 0.565 (0.500-0.629) | 0.566 | 0.061 | 0.530 | 0.8 |
| Z_p1024 (lr 0.003, conv-26 only) | 1 | 151 | 0.570 (0.490-0.649) | 0.597 | 0.076 | 0.501 | 0.5 |
| No history (control) | 2 | 232 | 0.496 (0.431-0.560) | 0.502 | 0.067 | 0.566 | - |

B3_k5 is missing 23 conv-30 questions: I stopped that run for time. The lr 0.003 run (300 max steps, patience 15) also peaked at step 20; it did not fix overfitting.

"s per call" is one d1 call that scores a batch of up to 16 (baselines) or 8
(memory) questions on MPS; it is not per-question latency. B1's estimated
global K/V for these states averages 209 MiB (fp16-equivalent); B3_k3 35 MiB; the memory is
12 MiB.

What this says:

1. The trained memory is far worse than reading the history (56.5% vs 92.7%).
2. Most of its accuracy is question priors: d1 with no history gets 49.6%, so
   the memory adds about 7 points.
3. Training overfits fast. conv-26: train KL fell to 0.02 while held-out KL went
   0.79 -> 0.68 and best step was 20. About 180 practice questions per history
   is too few for 6.3M free parameters.
4. Calibration did not break (ECE 0.061 vs 0.071 for B1), but Brier is much worse
   because confidence is spread over wrong answers.
5. Speed and size hold up: per question, the memory path is about 40x faster
   than B1 on MPS (0.10 s vs 4.3 s, batch time divided by batch size), and the
   memory is about 17x smaller than B1's global K/V. That is with a large
   accuracy loss, so it is not yet a win.

## Not run

B4 notes, per-layer ablation, init and tau ablations, living memory, VL-2B
transfer, energy (needs sudo), LongMemEval memory training, 8 of 10 LoCoMo
histories. Code exists for each; there are no results.

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 1024 --steps 300 --batch-size 8 --learning-rate 0.003 --patience 15 --device mps --output-dir results/compile/conv-26-p1024-lr003`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": [
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ]
    ],
    "config": {
      "slots": 1024,
      "steps": 300,
      "batch_size": 8,
      "learning_rate": 0.003,
      "tau": 1.0,
      "seed": 42,
      "init": "tokens",
      "layers": null,
      "validation_every": 10,
      "patience": 15
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 170,
  "best_step": 20,
  "validation_kl": 0.4789893527825673,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "sampled_chunks",
    "source_token_count": 19286,
    "source_positions": [
      228,
      229,
      230,
      231,
      232,
      233,
      234,
      235,
      236,
      237,
      238,
      239,
      240,
      241,
      242,
      243,
      244,
      245,
      246,
      247,
      248,
      249,
      250,
      251,
      252,
      253,
      254,
      255,
      256,
      257,
      258,
      259,
      260,
      261,
      262,
      263,
      264,
      265,
      266,
      267,
      268,
      269,
      270,
      271,
      272,
      273,
      274,
      275,
      276,
      277,
      278,
      279,
      280,
      281,
      282,
      283,
      284,
      285,
      286,
      287,
      288,
      289,
      290,
      291,
      1256,
      1257,
      1258,
      1259,
      1260,
      1261,
      1262,
      1263,
      1264,
      1265,
      1266,
      1267,
      1268,
      1269,
      1270,
      1271,
      1272,
      1273,
      1274,
      1275,
      1276,
      1277,
      1278,
      1279,
      1280,
      1281,
      1282,
      1283,
      1284,
      1285,
      1286,
      1287,
      1288,
      1289,
      1290,
      1291,
      1292,
      1293,
      1294,
      1295,
      1296,
      1297,
      1298,
      1299,
      1300,
      1301,
      1302,
      1303,
      1304,
      1305,
      1306,
      1307,
      1308,
      1309,
      1310,
      1311,
      1312,
      1313,
      1314,
      1315,
      1316,
      1317,
      1318,
      1319,
      2973,
      2974,
      2975,
      2976,
      2977,
      2978,
      2979,
      2980,
      2981,
      2982,
      2983,
      2984,
      2985,
      2986,
      2987,
      2988,
      2989,
      2990,
      2991,
      2992,
      2993,
      2994,
      2995,
      2996,
      2997,
      2998,
      2999,
      3000,
      3001,
      3002,
      3003,
      3004,
      3005,
      3006,
      3007,
      3008,
      3009,
      3010,
      3011,
      3012,
      3013,
      3014,
      3015,
      3016,
      3017,
      3018,
      3019,
      3020,
      3021,
      3022,
      3023,
      3024,
      3025,
      3026,
      3027,
      3028,
      3029,
      3030,
      3031,
      3032,
      3033,
      3034,
      3035,
      3036,
      4117,
      4118,
      4119,
      4120,
      4121,
      4122,
      4123,
      4124,
      4125,
      4126,
      4127,
      4128,
      4129,
      4130,
      4131,
      4132,
      4133,
      4134,
      4135,
      4136,
      4137,
      4138,
      4139,
      4140,
      4141,
      4142,
      4143,
      4144,
      4145,
      4146,
      4147,
      4148,
      4149,
      4150,
      4151,
      4152,
      4153,
      4154,
      4155,
      4156,
      4157,
      4158,
      4159,
      4160,
      4161,
      4162,
      4163,
      4164,
      4165,
      4166,
      4167,
      4168,
      4169,
      4170,
      4171,
      4172,
      4173,
      4174,
      4175,
      4176,
      4177,
      4178,
      4179,
      4180,
      5278,
      5279,
      5280,
      5281,
      5282,
      5283,
      5284,
      5285,
      5286,
      5287,
      5288,
      5289,
      5290,
      5291,
      5292,
      5293,
      5294,
      5295,
      5296,
      5297,
      5298,
      5299,
      5300,
      5301,
      5302,
      5303,
      5304,
      5305,
      5306,
      5307,
      5308,
      5309,
      5310,
      5311,
      5312,
      5313,
      5314,
      5315,
      5316,
      5317,
      5318,
      5319,
      5320,
      5321,
      5322,
      5323,
      5324,
      5325,
      5326,
      5327,
      5328,
      5329,
      5330,
      5331,
      5332,
      5333,
      5334,
      5335,
      5336,
      5337,
      5338,
      5339,
      5340,
      5341,
      6311,
      6312,
      6313,
      6314,
      6315,
      6316,
      6317,
      6318,
      6319,
      6320,
      6321,
      6322,
      6323,
      6324,
      6325,
      6326,
      6327,
      6328,
      6329,
      6330,
      6331,
      6332,
      6333,
      6334,
      6335,
      6336,
      6337,
      6338,
      6339,
      6340,
      6341,
      6342,
      6343,
      6344,
      6345,
      6346,
      6347,
      6348,
      6349,
      6350,
      6351,
      6352,
      6353,
      6354,
      6355,
      6356,
      6357,
      6358,
      6359,
      6360,
      6361,
      6362,
      6363,
      6364,
      6365,
      6366,
      6367,
      6368,
      6369,
      6370,
      6371,
      6372,
      6373,
      6374,
      7441,
      7442,
      7443,
      7444,
      7445,
      7446,
      7447,
      7448,
      7449,
      7450,
      7451,
      7452,
      7453,
      7454,
      7455,
      7456,
      7457,
      7458,
      7459,
      7460,
      7461,
      7462,
      7463,
      7464,
      7465,
      7466,
      7467,
      7468,
      7469,
      7470,
      7471,
      7472,
      7473,
      7474,
      7475,
      7476,
      7477,
      7478,
      7479,
      7480,
      7481,
      7482,
      7483,
      7484,
      7485,
      7486,
      7487,
      7488,
      7489,
      7490,
      7491,
      7492,
      7493,
      7494,
      7495,
      7496,
      7497,
      7498,
      7499,
      7500,
      7501,
      7502,
      7503,
      7504,
      9553,
      9554,
      9555,
      9556,
      9557,
      9558,
      9559,
      9560,
      9561,
      9562,
      9563,
      9564,
      9565,
      9566,
      9567,
      9568,
      9569,
      9570,
      9571,
      9572,
      9573,
      9574,
      9575,
      9576,
      9577,
      9578,
      9579,
      9580,
      9581,
      9582,
      9583,
      9584,
      9585,
      9586,
      9587,
      9588,
      9589,
      9590,
      9591,
      9592,
      9593,
      9594,
      9595,
      9596,
      9597,
      9598,
      9599,
      9600,
      9601,
      9602,
      9603,
      9604,
      9605,
      9606,
      9607,
      9608,
      9609,
      9610,
      9611,
      9612,
      9613,
      9614,
      9615,
      9616,
      9821,
      9822,
      9823,
      9824,
      9825,
      9826,
      9827,
      9828,
      9829,
      9830,
      9831,
      9832,
      9833,
      9834,
      9835,
      9836,
      9837,
      9838,
      9839,
      9840,
      9841,
      9842,
      9843,
      9844,
      9845,
      9846,
      9847,
      9848,
      9849,
      9850,
      9851,
      9852,
      9853,
      9854,
      9855,
      9856,
      9857,
      9858,
      9859,
      9860,
      9861,
      9862,
      9863,
      9864,
      9865,
      9866,
      9867,
      9868,
      9869,
      9870,
      9871,
      9872,
      9873,
      9874,
      9875,
      9876,
      9877,
      9878,
      9879,
      9880,
      9881,
      9882,
      9883,
      9884,
      11712,
      11713,
      11714,
      11715,
      11716,
      11717,
      11718,
      11719,
      11720,
      11721,
      11722,
      11723,
      11724,
      11725,
      11726,
      11727,
      11728,
      11729,
      11730,
      11731,
      11732,
      11733,
      11734,
      11735,
      11736,
      11737,
      11738,
      11739,
      11740,
      11741,
      11742,
      11743,
      11744,
      11745,
      11746,
      11747,
      11748,
      11749,
      11750,
      11751,
      11752,
      11753,
      11754,
      11755,
      11756,
      11757,
      11758,
      11759,
      11760,
      11761,
      11762,
      11763,
      11764,
      11765,
      11766,
      11767,
      11768,
      11769,
      11770,
      11771,
      11772,
      11773,
      11774,
      11775,
      12118,
      12119,
      12120,
      12121,
      12122,
      12123,
      12124,
      12125,
      12126,
      12127,
      12128,
      12129,
      12130,
      12131,
      12132,
      12133,
      12134,
      12135,
      12136,
      12137,
      12138,
      12139,
      12140,
      12141,
      12142,
      12143,
      12144,
      12145,
      12146,
      12147,
      12148,
      12149,
      12150,
      12151,
      12152,
      12153,
      12154,
      12155,
      12156,
      12157,
      12158,
      12159,
      12160,
      12161,
      12162,
      12163,
      12164,
      12165,
      12166,
      12167,
      12168,
      12169,
      12170,
      12171,
      12172,
      12173,
      12174,
      12175,
      12176,
      12177,
      12178,
      12179,
      12180,
      12181,
      13320,
      13321,
      13322,
      13323,
      13324,
      13325,
      13326,
      13327,
      13328,
      13329,
      13330,
      13331,
      13332,
      13333,
      13334,
      13335,
      13336,
      13337,
      13338,
      13339,
      13340,
      13341,
      13342,
      13343,
      13344,
      13345,
      13346,
      13347,
      13348,
      13349,
      13350,
      13351,
      13352,
      13353,
      13354,
      13355,
      13356,
      13357,
      13358,
      13359,
      13360,
      13361,
      13362,
      13363,
      13364,
      13365,
      13366,
      13367,
      13368,
      13369,
      13370,
      13371,
      13372,
      13373,
      13374,
      13375,
      13376,
      13377,
      13378,
      13379,
      13380,
      13381,
      13382,
      13383,
      14655,
      14656,
      14657,
      14658,
      14659,
      14660,
      14661,
      14662,
      14663,
      14664,
      14665,
      14666,
      14667,
      14668,
      14669,
      14670,
      14671,
      14672,
      14673,
      14674,
      14675,
      14676,
      14677,
      14678,
      14679,
      14680,
      14681,
      14682,
      14683,
      14684,
      14685,
      14686,
      14687,
      14688,
      14689,
      14690,
      14691,
      14692,
      14693,
      14694,
      14695,
      14696,
      14697,
      14698,
      14699,
      14700,
      14701,
      14702,
      14703,
      14704,
      14705,
      14706,
      14707,
      14708,
      14709,
      14710,
      14711,
      14712,
      14713,
      14714,
      14715,
      14716,
      14717,
      14718,
      16116,
      16117,
      16118,
      16119,
      16120,
      16121,
      16122,
      16123,
      16124,
      16125,
      16126,
      16127,
      16128,
      16129,
      16130,
      16131,
      16132,
      16133,
      16134,
      16135,
      16136,
      16137,
      16138,
      16139,
      16140,
      16141,
      16142,
      16143,
      16144,
      16145,
      16146,
      16147,
      16148,
      16149,
      16150,
      16151,
      16152,
      16153,
      16154,
      16155,
      16156,
      16157,
      16158,
      16159,
      16160,
      16161,
      16162,
      16163,
      16164,
      16165,
      16166,
      16167,
      16168,
      16169,
      16170,
      16171,
      16172,
      16173,
      16174,
      16175,
      16176,
      16177,
      16178,
      16179,
      17351,
      17352,
      17353,
      17354,
      17355,
      17356,
      17357,
      17358,
      17359,
      17360,
      17361,
      17362,
      17363,
      17364,
      17365,
      17366,
      17367,
      17368,
      17369,
      17370,
      17371,
      17372,
      17373,
      17374,
      17375,
      17376,
      17377,
      17378,
      17379,
      17380,
      17381,
      17382,
      17383,
      17384,
      17385,
      17386,
      17387,
      17388,
      17389,
      17390,
      17391,
      17392,
      17393,
      17394,
      17395,
      17396,
      17397,
      17398,
      17399,
      17400,
      17401,
      17402,
      17403,
      17404,
      17405,
      17406,
      17407,
      17408,
      17409,
      17410,
      17411,
      17412,
      17413,
      17414,
      19114,
      19115,
      19116,
      19117,
      19118,
      19119,
      19120,
      19121,
      19122,
      19123,
      19124,
      19125,
      19126,
      19127,
      19128,
      19129,
      19130,
      19131,
      19132,
      19133,
      19134,
      19135,
      19136,
      19137,
      19138,
      19139,
      19140,
      19141,
      19142,
      19143,
      19144,
      19145,
      19146,
      19147,
      19148,
      19149,
      19150,
      19151,
      19152,
      19153,
      19154,
      19155,
      19156,
      19157,
      19158,
      19159,
      19160,
      19161,
      19162,
      19163,
      19164,
      19165,
      19166,
      19167,
      19168,
      19169,
      19170,
      19171,
      19172,
      19173,
      19174,
      19175,
      19176,
      19177
    ],
    "source_includes_prompt_markup": true,
    "positions_in_capture": "sampled chunks packed at positions 0..p-1"
  },
  "compile_seconds": 1865.7761117920163,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 31.09626852986694,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 256 --steps 3 --batch-size 4 --device mps --output-dir results/resume_check`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": [
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ]
    ],
    "config": {
      "slots": 256,
      "steps": 3,
      "batch_size": 4,
      "learning_rate": 0.01,
      "tau": 1.0,
      "seed": 42,
      "init": "tokens",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 256,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 3,
  "best_step": 3,
  "validation_kl": 0.5298857970370187,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "sampled_chunks",
    "source_token_count": 19286,
    "source_positions": [
      912,
      913,
      914,
      915,
      916,
      917,
      918,
      919,
      920,
      921,
      922,
      923,
      924,
      925,
      926,
      927,
      928,
      929,
      930,
      931,
      932,
      933,
      934,
      935,
      936,
      937,
      938,
      939,
      940,
      941,
      942,
      943,
      944,
      945,
      946,
      947,
      948,
      949,
      950,
      951,
      952,
      953,
      954,
      955,
      956,
      957,
      958,
      959,
      960,
      961,
      962,
      963,
      964,
      965,
      966,
      967,
      968,
      969,
      970,
      971,
      972,
      973,
      974,
      975,
      5025,
      5026,
      5027,
      5028,
      5029,
      5030,
      5031,
      5032,
      5033,
      5034,
      5035,
      5036,
      5037,
      5038,
      5039,
      5040,
      5041,
      5042,
      5043,
      5044,
      5045,
      5046,
      5047,
      5048,
      5049,
      5050,
      5051,
      5052,
      5053,
      5054,
      5055,
      5056,
      5057,
      5058,
      5059,
      5060,
      5061,
      5062,
      5063,
      5064,
      5065,
      5066,
      5067,
      5068,
      5069,
      5070,
      5071,
      5072,
      5073,
      5074,
      5075,
      5076,
      5077,
      5078,
      5079,
      5080,
      5081,
      5082,
      5083,
      5084,
      5085,
      5086,
      5087,
      5088,
      11896,
      11897,
      11898,
      11899,
      11900,
      11901,
      11902,
      11903,
      11904,
      11905,
      11906,
      11907,
      11908,
      11909,
      11910,
      11911,
      11912,
      11913,
      11914,
      11915,
      11916,
      11917,
      11918,
      11919,
      11920,
      11921,
      11922,
      11923,
      11924,
      11925,
      11926,
      11927,
      11928,
      11929,
      11930,
      11931,
      11932,
      11933,
      11934,
      11935,
      11936,
      11937,
      11938,
      11939,
      11940,
      11941,
      11942,
      11943,
      11944,
      11945,
      11946,
      11947,
      11948,
      11949,
      11950,
      11951,
      11952,
      11953,
      11954,
      11955,
      11956,
      11957,
      11958,
      11959,
      16470,
      16471,
      16472,
      16473,
      16474,
      16475,
      16476,
      16477,
      16478,
      16479,
      16480,
      16481,
      16482,
      16483,
      16484,
      16485,
      16486,
      16487,
      16488,
      16489,
      16490,
      16491,
      16492,
      16493,
      16494,
      16495,
      16496,
      16497,
      16498,
      16499,
      16500,
      16501,
      16502,
      16503,
      16504,
      16505,
      16506,
      16507,
      16508,
      16509,
      16510,
      16511,
      16512,
      16513,
      16514,
      16515,
      16516,
      16517,
      16518,
      16519,
      16520,
      16521,
      16522,
      16523,
      16524,
      16525,
      16526,
      16527,
      16528,
      16529,
      16530,
      16531,
      16532,
      16533
    ],
    "source_includes_prompt_markup": true,
    "positions_in_capture": "sampled chunks packed at positions 0..p-1"
  },
  "compile_seconds": 7.54375824998715,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.1257293041664525,
  "runtime_master_memory_bytes": 6291456,
  "artifact_tensor_bytes": 3145728
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 256 --steps 3 --batch-size 4 --device mps --output-dir results/resume_check`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": [
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ],
      [
        "A",
        "B",
        "C",
        "D"
      ]
    ],
    "config": {
      "slots": 256,
      "steps": 3,
      "batch_size": 4,
      "learning_rate": 0.01,
      "tau": 1.0,
      "seed": 42,
      "init": "tokens",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 256,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 3,
  "best_step": 3,
  "validation_kl": 0.5298857970370187,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "sampled_chunks",
    "source_token_count": 19286,
    "source_positions": [
      912,
      913,
      914,
      915,
      916,
      917,
      918,
      919,
      920,
      921,
      922,
      923,
      924,
      925,
      926,
      927,
      928,
      929,
      930,
      931,
      932,
      933,
      934,
      935,
      936,
      937,
      938,
      939,
      940,
      941,
      942,
      943,
      944,
      945,
      946,
      947,
      948,
      949,
      950,
      951,
      952,
      953,
      954,
      955,
      956,
      957,
      958,
      959,
      960,
      961,
      962,
      963,
      964,
      965,
      966,
      967,
      968,
      969,
      970,
      971,
      972,
      973,
      974,
      975,
      5025,
      5026,
      5027,
      5028,
      5029,
      5030,
      5031,
      5032,
      5033,
      5034,
      5035,
      5036,
      5037,
      5038,
      5039,
      5040,
      5041,
      5042,
      5043,
      5044,
      5045,
      5046,
      5047,
      5048,
      5049,
      5050,
      5051,
      5052,
      5053,
      5054,
      5055,
      5056,
      5057,
      5058,
      5059,
      5060,
      5061,
      5062,
      5063,
      5064,
      5065,
      5066,
      5067,
      5068,
      5069,
      5070,
      5071,
      5072,
      5073,
      5074,
      5075,
      5076,
      5077,
      5078,
      5079,
      5080,
      5081,
      5082,
      5083,
      5084,
      5085,
      5086,
      5087,
      5088,
      11896,
      11897,
      11898,
      11899,
      11900,
      11901,
      11902,
      11903,
      11904,
      11905,
      11906,
      11907,
      11908,
      11909,
      11910,
      11911,
      11912,
      11913,
      11914,
      11915,
      11916,
      11917,
      11918,
      11919,
      11920,
      11921,
      11922,
      11923,
      11924,
      11925,
      11926,
      11927,
      11928,
      11929,
      11930,
      11931,
      11932,
      11933,
      11934,
      11935,
      11936,
      11937,
      11938,
      11939,
      11940,
      11941,
      11942,
      11943,
      11944,
      11945,
      11946,
      11947,
      11948,
      11949,
      11950,
      11951,
      11952,
      11953,
      11954,
      11955,
      11956,
      11957,
      11958,
      11959,
      16470,
      16471,
      16472,
      16473,
      16474,
      16475,
      16476,
      16477,
      16478,
      16479,
      16480,
      16481,
      16482,
      16483,
      16484,
      16485,
      16486,
      16487,
      16488,
      16489,
      16490,
      16491,
      16492,
      16493,
      16494,
      16495,
      16496,
      16497,
      16498,
      16499,
      16500,
      16501,
      16502,
      16503,
      16504,
      16505,
      16506,
      16507,
      16508,
      16509,
      16510,
      16511,
      16512,
      16513,
      16514,
      16515,
      16516,
      16517,
      16518,
      16519,
      16520,
      16521,
      16522,
      16523,
      16524,
      16525,
      16526,
      16527,
      16528,
      16529,
      16530,
      16531,
      16532,
      16533
    ],
    "source_includes_prompt_markup": true,
    "positions_in_capture": "sampled chunks packed at positions 0..p-1"
  },
  "compile_seconds": 7.54375824998715,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.1257293041664525,
  "runtime_master_memory_bytes": 6291456,
  "artifact_tensor_bytes": 3145728
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 1024 --steps 0 --batch-size 8 --learning-rate 0.001 --patience 5 --init captured_strided --device mps --output-dir results/compile/conv-26-strided-s0`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 1024,
      "steps": 0,
      "batch_size": 8,
      "learning_rate": 0.001,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_strided",
      "layers": null,
      "validation_every": 10,
      "patience": 5
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 0,
  "best_step": 0,
  "validation_kl": 0.6431133680873447,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "captured_strided",
    "source_token_count": 19286,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 19286,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 19286,
  "compile_seconds": 29.285115750011755,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.4880852625001959,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 1024 --steps 0 --batch-size 8 --learning-rate 0.001 --patience 5 --init captured_chunks --device mps --output-dir results/compile/conv-26-chunks-s0`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 1024,
      "steps": 0,
      "batch_size": 8,
      "learning_rate": 0.001,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_chunks",
      "layers": null,
      "validation_every": 10,
      "patience": 5
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 0,
  "best_step": 0,
  "validation_kl": 0.7117776870727539,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "captured_chunks",
    "source_token_count": 19286,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 19286,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 19286,
  "compile_seconds": 29.6896239159978,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.49482706526663,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-30 --slots 1024 --steps 0 --batch-size 8 --learning-rate 0.001 --patience 5 --init captured_strided --device mps --output-dir results/compile/conv-30-strided-s0`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-30",
  "identity": {
    "history_id": "locomo:conv-30",
    "sessions": "b0d21a70d6044e44ff9b6b4d9ecbb008c2fa09d842af2c4a54114c1bcf962bb7",
    "train_records": "af54685e5b988f2f67c3f1d522bbe3b51ea9d8aa2b0be669655b3a27021505d2",
    "validation_records": "f0dd19c24eb61aa96a70434811c23b5843cc612a2bc0c4c31b3d605946301580",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 1024,
      "steps": 0,
      "batch_size": 8,
      "learning_rate": 0.001,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_strided",
      "layers": null,
      "validation_every": 10,
      "patience": 5
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 0,
  "best_step": 0,
  "validation_kl": 0.8374406239565682,
  "train_questions": 148,
  "validation_questions": 17,
  "initialization": {
    "kind": "captured_strided",
    "source_token_count": 15219,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 15219,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 15219,
  "compile_seconds": 22.399226375011494,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.3733204395835249,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-30 --slots 1024 --steps 0 --batch-size 8 --learning-rate 0.001 --patience 5 --init captured_chunks --device mps --output-dir results/compile/conv-30-chunks-s0`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-30",
  "identity": {
    "history_id": "locomo:conv-30",
    "sessions": "b0d21a70d6044e44ff9b6b4d9ecbb008c2fa09d842af2c4a54114c1bcf962bb7",
    "train_records": "af54685e5b988f2f67c3f1d522bbe3b51ea9d8aa2b0be669655b3a27021505d2",
    "validation_records": "f0dd19c24eb61aa96a70434811c23b5843cc612a2bc0c4c31b3d605946301580",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 1024,
      "steps": 0,
      "batch_size": 8,
      "learning_rate": 0.001,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_chunks",
      "layers": null,
      "validation_every": 10,
      "patience": 5
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 0,
  "best_step": 0,
  "validation_kl": 0.7165542981203865,
  "train_questions": 148,
  "validation_questions": 17,
  "initialization": {
    "kind": "captured_chunks",
    "source_token_count": 15219,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 15219,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 15219,
  "compile_seconds": 22.790202209027484,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.3798367034837914,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 1024 --steps 100 --batch-size 8 --learning-rate 0.001 --patience 5 --init captured_strided --device mps --output-dir results/compile/conv-26-strided-ft`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 1024,
      "steps": 100,
      "batch_size": 8,
      "learning_rate": 0.001,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_strided",
      "layers": null,
      "validation_every": 10,
      "patience": 5
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 100,
  "best_step": 90,
  "validation_kl": 0.36658014357089996,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "captured_strided",
    "source_token_count": 19286,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 19286,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 19286,
  "compile_seconds": 278.5429667090066,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 4.642382778483443,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-30 --slots 1024 --steps 100 --batch-size 8 --learning-rate 0.001 --patience 5 --init captured_strided --device mps --output-dir results/compile/conv-30-strided-ft`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-30",
  "identity": {
    "history_id": "locomo:conv-30",
    "sessions": "b0d21a70d6044e44ff9b6b4d9ecbb008c2fa09d842af2c4a54114c1bcf962bb7",
    "train_records": "af54685e5b988f2f67c3f1d522bbe3b51ea9d8aa2b0be669655b3a27021505d2",
    "validation_records": "f0dd19c24eb61aa96a70434811c23b5843cc612a2bc0c4c31b3d605946301580",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 1024,
      "steps": 100,
      "batch_size": 8,
      "learning_rate": 0.001,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_strided",
      "layers": null,
      "validation_every": 10,
      "patience": 5
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 100,
  "best_step": 70,
  "validation_kl": 0.5612294533673454,
  "train_questions": 148,
  "validation_questions": 17,
  "initialization": {
    "kind": "captured_strided",
    "source_token_count": 15219,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 15219,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 15219,
  "compile_seconds": 281.81768816598924,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 4.696961469433154,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 19286 --steps 0 --batch-size 4 --init captured_strided --device mps --output-dir results/compile/conv-26-strided-all19286`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 19286,
      "steps": 0,
      "batch_size": 4,
      "learning_rate": 0.01,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_strided",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 19286,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 0,
  "best_step": 0,
  "validation_kl": 0.2225082226925426,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "captured_strided",
    "source_token_count": 19286,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 19286,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 19286,
  "compile_seconds": 34.66963608301012,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.5778272680501686,
  "runtime_master_memory_bytes": 473972736,
  "artifact_tensor_bytes": 236986368
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 4096 --steps 0 --batch-size 4 --init captured_strided --device mps --output-dir results/compile/conv-26-strided-all4096`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 4096,
      "steps": 0,
      "batch_size": 4,
      "learning_rate": 0.01,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_strided",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 4096,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 0,
  "best_step": 0,
  "validation_kl": 0.5179895444048775,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "captured_strided",
    "source_token_count": 19286,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 19286,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 19286,
  "compile_seconds": 30.334116999991238,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 0.5055686166665206,
  "runtime_master_memory_bytes": 100663296,
  "artifact_tensor_bytes": 50331648
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-26 --slots 1024 --steps 300 --batch-size 8 --learning-rate 0.001 --patience 10 --init captured_strided --device mps --output-dir results/compile/conv-26-strided-ft300`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-26",
  "identity": {
    "history_id": "locomo:conv-26",
    "sessions": "9c54d6202e8c5f5779e9b1186132477c839ffd8c246fb7145aaf1522437d4d4f",
    "train_records": "e894c62657150dad1b48049726694659ceb424cd7081e32d3f3090ba952598e4",
    "validation_records": "5e3ba4fcbee581c713d03257394a2b1962b2e3b1ccb920a9f3158231b115517c",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 1024,
      "steps": 300,
      "batch_size": 8,
      "learning_rate": 0.001,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_strided",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 290,
  "best_step": 190,
  "validation_kl": 0.32203156252702075,
  "train_questions": 161,
  "validation_questions": 18,
  "initialization": {
    "kind": "captured_strided",
    "source_token_count": 19286,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 19286,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 19286,
  "compile_seconds": 722.5906020830153,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 12.043176701383588,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

Compiler run `scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json --history-id locomo:conv-30 --slots 1024 --steps 300 --batch-size 8 --learning-rate 0.001 --patience 10 --init captured_strided --device mps --output-dir results/compile/conv-30-strided-ft300`

```json
{
  "schema_version": 1,
  "status": "complete",
  "history_id": "locomo:conv-30",
  "identity": {
    "history_id": "locomo:conv-30",
    "sessions": "b0d21a70d6044e44ff9b6b4d9ecbb008c2fa09d842af2c4a54114c1bcf962bb7",
    "train_records": "af54685e5b988f2f67c3f1d522bbe3b51ea9d8aa2b0be669655b3a27021505d2",
    "validation_records": "f0dd19c24eb61aa96a70434811c23b5843cc612a2bc0c4c31b3d605946301580",
    "option_orders": "omitted here; see the run's memory.json",
    "config": {
      "slots": 1024,
      "steps": 300,
      "batch_size": 8,
      "learning_rate": 0.001,
      "tau": 1.0,
      "seed": 42,
      "init": "captured_strided",
      "layers": null,
      "validation_every": 10,
      "patience": 10
    },
    "layers": [
      2,
      6,
      10,
      14,
      18,
      22
    ],
    "reader_revision": "8d1a2371d74692795ed438fef5c425f2978c80f0",
    "reader_dtype": "torch.bfloat16",
    "device": "mps:0",
    "warm_start": null,
    "auxiliary_objective": null,
    "version": 1
  },
  "slots": 1024,
  "layers": [
    2,
    6,
    10,
    14,
    18,
    22
  ],
  "steps_completed": 300,
  "best_step": 300,
  "validation_kl": 0.5158741614397835,
  "train_questions": 148,
  "validation_questions": 17,
  "initialization": {
    "kind": "captured_strided",
    "source_token_count": 15219,
    "source_positions": "omitted here; see the run's memory.json",
    "source_includes_prompt_markup": true,
    "position_offset": 15219,
    "positions_in_capture": "original positions from one full read"
  },
  "position_offset": 15219,
  "compile_seconds": 785.1370841249882,
  "compile_gpu_minutes": null,
  "compile_laptop_minutes": 13.085618068749802,
  "runtime_master_memory_bytes": 25165824,
  "artifact_tensor_bytes": 12582912
}
```

## Captured K/V initialization (Dec 22, 2026)

Idea: start Z from d1's real post-RoPE K/V of one full read of the history,
keeping 1,024 positions at their original RoPE positions (questions are
shifted to start after the source length), not from random or re-encoded
chunks. Scripts: `results/run_captured.sh`, `run_captured_sanity.sh`,
`run_captured_long.sh`. LoCoMo conv-26 (151 q) + conv-30 (81 q), 232 total,
95% CIs from 2,000 bootstrap samples over questions.

| Memory | Steps | conv-26 | conv-30 | All 232 (95% CI) |
| --- | --- | --- | --- | --- |
| Old init (re-encoded chunks), lr 0.01 | best 20 / 80 | 0.583 | 0.531 | 0.565 (0.500-0.629) |
| Captured, evenly spaced, no training | 0 | 0.563 | 0.568 | 0.565 (0.500-0.625) |
| Captured, 16 chunks of 64, no training | 0 | 0.543 | 0.568 | 0.552 (0.487-0.616) |
| Captured, evenly spaced, lr 0.001 | 100 max (best 90 / 70) | 0.642 | 0.617 | 0.634 (0.569-0.694) |
| Captured, evenly spaced, lr 0.001 | 300 max (best 190 / 300) | - | - | 0.591 (0.530-0.655) |

Slot-count check on conv-26, captured, evenly spaced, no training:
1,024 slots 0.563, 4,096 slots 0.669, all 19,286 slots 0.868 (B1 full read
on the same 151 questions: 0.907). The full capture recovering ~96% of B1
confirms the injection and position handling; the loss is from keeping
5% of positions.

Caveat: the 100-step and 300-step runs were both planned, but 100 steps was
only picked as the better one after looking at eval accuracy. Validation
KL on the practice questions kept improving in the 300-step run while eval
accuracy dropped, so practice-question KL is not a reliable stopping signal.
