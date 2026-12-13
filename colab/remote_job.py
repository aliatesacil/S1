"""The S1 experiment job that runs on the Colab VM (started by colab/start.py).

Trains every requested recipe on the GPU, then runs the KV-cache and number-format
studies on the trained FP32 model, and packs all results into s1_results.tar.gz.
Configuration comes from environment variables (set by colab/train_on_colab.sh):

  S1_RECIPES   comma list (default: fp32,s1,s1_fp32m,s1_fp4,s1_nosr,s1_norot,mxfp4)
  S1_STEPS     training steps per recipe (default 3000)
  S1_D, S1_LAYERS, S1_HEADS, S1_CTX, S1_BS, S1_LR   model / optimisation
  S1_SEED2     1 = also train fp32 with a second seed (run-to-run noise), default 1
  S1_STUDIES   1 = run kv_compress.py and formats_snr.py afterwards, default 1
  S1_WORKDIR   where the bundle was unpacked (default /content)
"""

import os
import subprocess
import sys
import tarfile
import time

WORK = os.environ.get("S1_WORKDIR", "/content")
ROOT = os.path.join(WORK, "S1")
EXP = os.path.join(ROOT, "model", "experiments")
RESULTS = os.path.join(ROOT, "results", "colab")


def env(name, default):
    return os.environ.get(name, str(default))


def sh(cmd):
    """Run a command, streaming its output; return its exit code."""
    print("\n$ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=EXP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, S1_RESULTS=RESULTS, PYTHONUNBUFFERED="1",
                                  S1_CORPUS=os.path.join(ROOT, "data", "corpus.bin")))
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def main():
    t0 = time.time()
    os.makedirs(RESULTS, exist_ok=True)
    try:
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    except FileNotFoundError:
        print("no nvidia-smi: running without a GPU", flush=True)
    py = sys.executable
    train = [py, "train_charlm.py", "--steps", env("S1_STEPS", 3000), "--d", env("S1_D", 256),
             "--layers", env("S1_LAYERS", 6), "--heads", env("S1_HEADS", 8), "--ctx", env("S1_CTX", 256),
             "--bs", env("S1_BS", 32), "--lr", env("S1_LR", 1e-3), "--progress", "100"]
    failed = []
    recipes = [r for r in env("S1_RECIPES", "fp32,s1,s1_fp32m,s1_fp4,s1_nosr,s1_norot,mxfp4").split(",") if r]
    for r in recipes:
        if sh(train + ["--recipes", r]) != 0:
            failed.append(r)
    if env("S1_SEED2", 1) == "1" and "fp32" in recipes:
        if sh(train + ["--recipes", "fp32", "--seed", "1", "--tag", "_seed1"]) != 0:
            failed.append("fp32_seed1")
    if env("S1_STUDIES", 1) == "1" and os.path.exists(os.path.join(RESULTS, "charlm_fp32.pt")):
        for script in (["kv_compress.py", "--device", "auto"], ["formats_snr.py"]):
            if sh([py] + script) != 0:
                failed.append(script[0])
    out = os.path.join(WORK, "s1_results.tar.gz")
    with tarfile.open(out, "w:gz") as tar:
        for name in sorted(os.listdir(RESULTS)):
            if not name.endswith(".pt"):          # results only, not the checkpoint
                tar.add(os.path.join(RESULTS, name), arcname="colab/" + name)
    print("\nresults packed: %s  (%.0f min)" % (out, (time.time() - t0) / 60), flush=True)
    if failed:
        print("FAILED steps: " + ", ".join(failed), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
