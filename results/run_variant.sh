#!/bin/zsh
cd /Users/kahn/Downloads/StateCompiler; export PYTHONPATH=src
until grep -q CHAIN_DONE results/logs/chain.log; do sleep 20; done
.venv/bin/python scripts/compile_memory.py --histories data/cache/histories_locomo.json --training data/self_study/locomo/training_questions.json \
  --history-id locomo:conv-26 --slots 1024 --steps 300 --batch-size 8 --learning-rate 0.003 --patience 15 --device mps \
  --output-dir results/compile/conv-26-p1024-lr003 > results/logs/compile_conv-26-lr003.log 2>&1; echo "compile exit $?"
.venv/bin/python scripts/evaluate_memory.py --histories data/cache/histories_locomo.json --memory results/compile/conv-26-p1024-lr003/memory.safetensors \
  --device mps --batch-size 8 --output-dir results/memory_eval/conv-26-p1024-lr003 > results/logs/eval_conv-26-lr003.log 2>&1; echo "eval exit $?"
echo VARIANT_DONE
