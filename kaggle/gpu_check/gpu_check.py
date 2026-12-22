# Checks the free GPU and that d1-2B loads and answers one Choice question.
import subprocess, sys, time
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "accelerate"], check=True)
import torch
from transformers import AutoModel
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
t = time.time()
m = AutoModel.from_pretrained("LiquidAI/d1-2B", revision="8d1a2371d74692795ed438fef5c425f2978c80f0",
                              trust_remote_code=True, dtype=dtype).to("cuda")
out = m.system_one("Kahn lives in Brampton.", {"q": {"type": "choice", "instructions": "Where does Kahn live?",
                   "criteria": {"A": "Brampton", "B": "Ottawa"}}})
print("dtype", dtype, "load+answer seconds", round(time.time() - t, 1), out)
