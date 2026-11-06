#!/usr/bin/env python3
"""
Python runner for Molab (marimo notebook) to fine-tune and quantize tinyllm 1.53B model.
Paste and run this directly in a Molab Python cell.
"""
import os
import sys
import subprocess
import shutil

# 1. Авторизация Kaggle
os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
token_path = os.path.expanduser("~/.kaggle/access_token")
with open(token_path, "w") as f:
    f.write("KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a")
os.chmod(token_path, 0o600)

with open(os.path.expanduser("~/.kaggle/kaggle.json"), "w") as f:
    f.write('{"username": "arksok", "key": "KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a"}')
os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)

# 2. Настройка PATH и системного окружения
env = os.environ.copy()
env["KAGGLE_USERNAME"] = "arksok"
env["KAGGLE_KEY"] = "KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a"
env["KAGGLE_API_TOKEN"] = "KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a"
env["STAGES"] = os.environ.get("STAGES", "sft quantize upload")
env["BATCH"] = os.environ.get("BATCH", "1")
env["ACCUM"] = os.environ.get("ACCUM", "32")
env["CTX"] = os.environ.get("CTX", "1024")

extra_paths = [
    "/root/.cargo/bin",
    os.path.expanduser("~/.cargo/bin"),
    os.path.expanduser("~/.local/bin"),
    "/usr/local/cuda/bin",
]
env["PATH"] = ":".join(extra_paths) + ":" + env.get("PATH", "")

GH_PAT = os.environ.get("GITHUB_TOKEN", "").strip()

def run_cmd(cmd, cwd=None):
    display_cmd = cmd.replace(GH_PAT, "GITHUB_PAT") if GH_PAT else cmd
    print(f"\n>>> [Molab] {display_cmd}", flush=True)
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
    rc = process.wait()
    if rc != 0:
        raise RuntimeError(f"Команда завершилась с ошибкой {rc}: {display_cmd}")

# 3. Проверка kaggle CLI и CUDA CCCL
try:
    subprocess.run(["kaggle", "--version"], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
except Exception:
    print("Установка kaggle CLI...")
    run_cmd(f"{sys.executable} -m pip install --quiet --no-cache-dir kaggle")

run_cmd(f"{sys.executable} -m pip install --quiet --no-cache-dir nvidia-cuda-cccl || true")

# 4. Клонирование свежего кода из main
repo_dir = "tinyllm"
if os.path.exists(repo_dir):
    shutil.rmtree(repo_dir)

if GH_PAT:
    clone_url = f"https://oauth2:{GH_PAT}@github.com/rozinanime-sketch/tinyllm.git"
else:
    clone_url = "https://github.com/rozinanime-sketch/tinyllm.git"
run_cmd(f"git clone {clone_url} {repo_dir}")

# 5. Запуск обучения
script = os.environ.get("SCRIPT", "scripts/molab_train.sh")
print("\n" + "=" * 65)
print(f"Запуск в Molab: {script} (stages: {env.get('STAGES', 'all')})")
print("=" * 65 + "\n", flush=True)

run_cmd(f"bash {script}", cwd=repo_dir)
