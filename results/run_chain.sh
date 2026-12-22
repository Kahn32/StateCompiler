#!/bin/zsh
# Reduced 4-hour plan: one d1 job at a time on the Mac.
cd /Users/kahn/Downloads/StateCompiler
export PYTHONPATH=src
PY=.venv/bin/python
for h in conv-26 conv-30; do
  $PY scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json \
    --history-id locomo:$h --slots 1024 --steps 200 --batch-size 8 --device mps --output-dir results/compile/$h-p1024 > results/logs/compile_$h.log 2>&1
  echo "compile $h exit $?"
  $PY scripts/evaluate_memory.py --histories data/cache/histories_locomo.json --memory results/compile/$h-p1024/memory.safetensors \
    --device mps --batch-size 8 --output-dir results/memory_eval/$h-p1024 > results/logs/eval_$h.log 2>&1
  echo "eval $h exit $?"
done
$PY scripts/run_baselines.py --histories data/cache/histories_locomo_2.json --methods B1_full B3_k3 B3_k5 --retriever colbert \
  --device mps --revision 8d1a2371d74692795ed438fef5c425f2978c80f0 --output-dir results/locomo_baselines_2 > results/logs/baselines_2.log 2>&1
echo "baselines exit $?"
echo CHAIN_DONE
