#!/bin/zsh
# Captured-K/V initialization: evaluate with no training, then a short fine-tune.
cd /Users/kahn/Downloads/StateCompiler; export PYTHONPATH=src
PY=.venv/bin/python; H=data/cache/histories_locomo.json; T=data/self_study/locomo/training_questions.json
run() { # name history init steps lr
  $PY scripts/compile_memory.py --histories $H --training $T --history-id locomo:$2 --slots 1024 --steps $4 \
    --batch-size 8 --learning-rate $5 --patience 5 --init $3 --device mps --output-dir results/compile/$1 \
    > results/logs/compile_$1.log 2>&1; echo "$1 compile exit $?"
  $PY scripts/evaluate_memory.py --histories $H --memory results/compile/$1/memory.safetensors --device mps \
    --batch-size 8 --output-dir results/memory_eval/$1 > results/logs/eval_$1.log 2>&1; echo "$1 eval exit $?"
}
for c in conv-26 conv-30; do
  run $c-strided-s0 $c captured_strided 0 0.001
  run $c-chunks-s0 $c captured_chunks 0 0.001
done
echo STEP0_DONE
for c in conv-26 conv-30; do
  run $c-strided-ft $c captured_strided 100 0.001
done
echo CAPTURED_DONE
