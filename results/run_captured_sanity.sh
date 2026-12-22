#!/bin/zsh
cd /Users/kahn/Downloads/StateCompiler; export PYTHONPATH=src
until grep -q CAPTURED_DONE results/logs/captured_chain.log; do sleep 20; done
PY=.venv/bin/python; H=data/cache/histories_locomo.json; T=data/self_study/locomo/training_questions.json
for s in 19286 4096; do n=conv-26-strided-all$s
  $PY scripts/compile_memory.py --histories $H --training $T --history-id locomo:conv-26 --slots $s --steps 0 \
    --batch-size 4 --init captured_strided --device mps --output-dir results/compile/$n > results/logs/compile_$n.log 2>&1; echo "$n compile exit $?"
  $PY scripts/evaluate_memory.py --histories $H --memory results/compile/$n/memory.safetensors --device mps \
    --batch-size 4 --output-dir results/memory_eval/$n > results/logs/eval_$n.log 2>&1; echo "$n eval exit $?"
done
echo SANITY_DONE
