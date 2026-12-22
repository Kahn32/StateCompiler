# StateCompiler

Compile a long user history into a small trained memory that sits in the
6 global attention layers of Liquid's LFM3, so d1-2B can answer questions
about the history without reading it again.

I built this as a pitch for Liquid AI. It targets Liquid Context (persistent
on-device memory of the user) and two gaps named in the LFM3 report: d1 gets
unreliable on long states, and every d1 call rereads the whole state.

## The idea in one paragraph

LFM3 has 24 layers: 13 short convolutions (see 7 tokens back), 5 sliding
window attention layers (see 256 back) and 6 global attention layers. Put
a long enough gap between the history and the question and the only path
from history to question is the keys and values of those 6 global layers.
So instead of the raw history, I train a small set of K/V slots, `Z`, that
gets prepended in those 6 layers. Model weights stay frozen. The training
signal comes from d1 itself: d1 reads one session at a time (short, so it is
reliable) and answers practice questions; the memory is trained so that d1
reading only `Z` gives the same answer distributions.

## What I measured

All numbers come from [RESULTS.md](RESULTS.md), where each one has the
command that produced it. Hardware: MacBook Pro M4, 16 GB, plus one free
Kaggle T4.

**Does the 6-layer interface hold?** Yes. On a 7.8K-token LoCoMo state, I
captured d1's K/V in the 6 global layers and replayed only that, with a
256-token gap before the question. d1's answers matched the full read on
50/50 questions (mean KL 0.00014). If the cache is built without seeing the
question, agreement is 49/50 and KL is about 0.08, because d1's state tokens
attend to the question.

**Can d1 read a 107K-token history on 16 GB?** No. LongMemEval-S histories run
out of memory on the M4 (MPS) and on a Kaggle T4. On the T4 even the last-32K
truncation runs out of memory. A compiled memory for one history is 12 MiB.

**Does a trained memory answer as well as reading the history?** Not yet.
LoCoMo, conv-26 and conv-30, 232 four-option questions:

| Method | Accuracy (95% CI) | Memory read by d1 |
| --- | --- | --- |
| Full history (B1) | 92.7% (89.2-95.7) | ~209 MiB global K/V |
| Top-3 sessions, Liquid ColBERT (B3) | 91.8% (87.9-95.3) | ~35 MiB + index |
| Compiled memory, 1024 slots, started from captured K/V | 63.4% (56.9-69.4) | 12 MiB |
| Compiled memory, 1024 slots, random-chunk start | 56.5% (50.0-62.9) | 12 MiB |
| No history at all | 49.6% (43.1-56.0) | 0 |

The first version of the memory started from random-ish slots and overfit
within ~20 steps: about 180 practice questions per history is not much
signal for 6.3M free parameters. It beat guessing by about 7 points.

The better start: do one real read of the history, take d1's actual K/V in
the 6 global layers, and keep 1,024 evenly spaced positions at their real
RoPE positions. Untrained, that alone scores 56.5%, the same as the old
trained memory. Fine-tuning it for 100 steps gets 63.4%. Training longer
(300 steps) made it worse, 59.1%, even though loss on the practice
questions kept going down, so that loss is not a good stopping signal.
(I picked the 100-step run after seeing both eval scores, so treat 63.4%
as slightly optimistic.)

How much is lost by keeping fewer positions, conv-26, no training: 1,024
slots 56.3%, 4,096 slots 66.9%, all 19,286 slots 86.8%, against 90.7% for
reading the history. So the injection works; compressing 19K positions
into 1K is where the accuracy goes. Retrieval still wins today. The memory
is about 40x faster per question than B1 on the Mac.

Other checks: our d1 adapter matches Liquid's `system_one` exactly; the
differentiable training readout matches inference to 1e-7; calibration (ECE)
of the memory is no worse than B1.

## What I did not get to

I had a free laptop and free Kaggle time, not a training budget, so I cut scope:

- Memory training ran on 2 of the 10 LoCoMo conversations, at most 300 steps each.
- LongMemEval-S (about 107K tokens per history) only has the feasibility
  result: the full read does not fit on a 16 GB Mac or a 16 GB T4. Training
  memories for it needs self-study generation for 60 histories, which I did
  not run.
- Not run: the notes baseline (B4), the per-layer ablation, living memory
  updates, transfer to LFM3-VL-2B, and energy measurement. The code for each
  is in the repo; none of them have results.

## Running it

Python 3.11 on a Mac with Apple Silicon.

```sh
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,retrieval]'
PYTHONPATH=src python -m unittest discover -s tests
```

`transformers` is pinned to 5.19.0, the version the Liquid checkpoints were
saved with. Newer versions pull in a `kernels` release that breaks their
remote model code.

The pipeline, in order:

```sh
python scripts/prepare_data.py                      # LongMemEval-S subset + LoCoMo
python scripts/make_eval_choices.py                 # needs llama-server with LFM3-1.7B
python scripts/self_study.py --stage generate --datasets locomo10 --output-dir data/self_study/locomo
python scripts/self_study.py --stage label    --datasets locomo10 --output-dir data/self_study/locomo --device mps
python scripts/compile_memory.py --history-id locomo:conv-26 --device mps --output-dir results/compile/conv-26-p1024
python scripts/evaluate_memory.py --memory results/compile/conv-26-p1024/memory.safetensors --device mps
python scripts/run_baselines.py --methods B1_full B3_k3 B3_k5 --retriever colbert --device mps
```

The question generator runs through llama.cpp with Liquid's QAD Q4_0 build:

```sh
llama-server -m LFM3-1.7B-QAD-Q4_0.gguf --alias LiquidAI/LFM3-1.7B --port 8080 -c 32768 -np 4 --jinja
```

Thinking is turned off per request (`enable_thinking: false`), otherwise the
model spends its token budget reasoning before the JSON.

## Layout

```
src/statecompiler/models    d1 adapter, K/V injection, differentiable readout
src/statecompiler/compile   self-study questions, teacher labels, training
src/statecompiler/baselines full history, last 32K, retrieval, notes
src/statecompiler/eval      metrics (accuracy, ECE, Brier, bootstrap CIs)
scripts/                    one script per pipeline step
probes/                     checks run against the real models
kaggle/                     Kaggle job scripts
results/                    measured outputs and logs
```
