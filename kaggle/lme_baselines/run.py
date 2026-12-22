# LongMemEval-S baselines on a free Kaggle T4.
# 1. B1 feasibility probe on the shortest history (full read, no truncation).
# 2. B2 (last 32K tokens) for all 60 histories.
# 3. B1 (full history) for all 60 histories, if the probe fit in memory.
# Everything lands in /kaggle/working/out, which Kaggle keeps as output.
import glob, json, os, subprocess, sys, tarfile
from pathlib import Path

import shutil
# Kaggle unpacks code.tar.gz on upload; find the code by its pyproject.toml.
bundle = Path(glob.glob("/kaggle/input/**/histories_lme.json", recursive=True)[0]).parent
code = Path(glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)[0]).parent
work = Path("/kaggle/working/sc")
out = Path("/kaggle/working/out")
out.mkdir(parents=True, exist_ok=True)
if not work.exists():
    shutil.copytree(code, work)
(work / "data/cache").mkdir(parents=True, exist_ok=True)
for src, dst in (("histories_lme.json", "histories.json"), ("eval_choices_lme.json", "eval_choices.json")):
    target = work / "data/cache" / dst
    if not target.exists():
        target.symlink_to(bundle / src)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "accelerate", "safetensors",
                "pyarrow", "pandas", "rank_bm25"], check=True)
env = dict(os.environ, PYTHONPATH=str(work / "src"))
REV = "8d1a2371d74692795ed438fef5c425f2978c80f0"
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)

def run(args, log):
    with open(out / log, "w") as stream:
        code = subprocess.run([sys.executable, *args], cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    print(log, "exit", code, flush=True)
    return code

run(["probes/probe_long_prefill.py", "--device", "cuda", "--output", str(out / "probe_long_prefill_t4.json")], "probe.log")
probe = json.loads((out / "probe_long_prefill_t4.json").read_text())
print(json.dumps(probe, indent=2))
run(["scripts/run_baselines.py", "--methods", "B2_last32k", "--device", "cuda", "--revision", REV,
     "--batch-size", "1", "--output-dir", str(out / "lme_b2")], "b2.log")
if probe["status"] == "ok":
    run(["scripts/run_baselines.py", "--methods", "B1_full", "--device", "cuda", "--revision", REV,
         "--batch-size", "1", "--output-dir", str(out / "lme_b1")], "b1.log")
else:
    print("B1 skipped: the full read did not fit on this GPU. See probe_long_prefill_t4.json.")
