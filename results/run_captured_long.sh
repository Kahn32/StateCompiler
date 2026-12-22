#!/bin/zsh
cd /Users/kahn/Downloads/StateCompiler; export PYTHONPATH=src
PY=.venv/bin/python; H=data/cache/histories_locomo.json; T=data/self_study/locomo/training_questions.json
for c in conv-26 conv-30; do n=$c-strided-ft300
  $PY scripts/compile_memory.py --histories $H --training $T --history-id locomo:$c --slots 1024 --steps 300 \
    --batch-size 8 --learning-rate 0.001 --patience 10 --init captured_strided --device mps --output-dir results/compile/$n > results/logs/compile_$n.log 2>&1; echo "$n compile exit $?"
  $PY scripts/evaluate_memory.py --histories $H --memory results/compile/$n/memory.safetensors --device mps \
    --batch-size 8 --output-dir results/memory_eval/$n > results/logs/eval_$n.log 2>&1; echo "$n eval exit $?"
done
echo LONG_DONE
