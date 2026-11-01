#!/usr/bin/env python3
"""
Python runner for Molab (marimo notebook) to train tinyllm 1B model.
Paste and run this directly in a Molab Python cell.
"""
import os
import sys
import subprocess
import shutil

# 1. Setup Kaggle credentials
os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
token_path = os.path.expanduser("~/.kaggle/access_token")
with open(token_path, "w") as f:
    f.write("KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a")
os.chmod(token_path, 0o600)

# Also write kaggle.json for backward compatibility
with open(os.path.expanduser("~/.kaggle/kaggle.json"), "w") as f:
    f.write('{"username": "arksok", "key": "KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a"}')
os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)

# 2. Environment variables
env = os.environ.copy()
env["KAGGLE_USERNAME"] = "arksok"
env["KAGGLE_KEY"] = "KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a"
env["KAGGLE_API_TOKEN"] = "KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a"

extra_paths = [
    os.path.expanduser("~/.cargo/bin"),
    os.path.expanduser("~/.local/bin"),
    "/usr/local/cuda/bin",
]
env["PATH"] = ":".join(extra_paths) + ":" + env.get("PATH", "")

def run_cmd(cmd, cwd=None):
    print(f"\n>>> Running: {cmd}", flush=True)
    process = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        cwd=cwd
    )
    for line in iter(process.stdout.readline, ''):
        sys.stdout.write(line)
        sys.stdout.flush()
    process.stdout.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Command failed with code {return_code}: {cmd}")

# 3. Ensure kaggle CLI and CUDA CCCL are installed
try:
    subprocess.run(["kaggle", "--version"], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
except Exception:
    print("Installing kaggle CLI...")
    run_cmd(f"{sys.executable} -m pip install --quiet --no-cache-dir kaggle")

try:
    import nvidia.cu13
except Exception:
    pass

run_cmd(f"{sys.executable} -m pip install --quiet --no-cache-dir nvidia-cuda-cccl || true")

# 4. Clone or pull repository
repo_dir = "tinyllm"
if not os.path.isdir(repo_dir):
    run_cmd("git clone https://github.com/rozinanime-sketch/tinyllm.git")
else:
    run_cmd("git pull origin main", cwd=repo_dir)

# 5. Launch Training Pipeline (1.53B SFT by default, or 1B)
model_target = os.environ.get("MODEL_TARGET", "1.5b").lower()
if model_target in ("1.5b", "xxl", "amiya"):
    print("\n" + "=" * 60)
    print("Starting 1.53B SFT Pipeline (RTX PRO 6000 / RTX 5090 Blackwell)")
    print("=" * 60 + "\n", flush=True)
    run_cmd("bash scripts/molab_train_1.5b.sh", cwd=repo_dir)
else:
    print("\n" + "=" * 60)
    print("Starting 1B Training Pipeline (RTX PRO 6000 Blackwell sm_120)")
    print("=" * 60 + "\n", flush=True)
    run_cmd("bash scripts/molab_train_1b.sh", cwd=repo_dir)
