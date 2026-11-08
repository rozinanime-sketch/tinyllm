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
kaggle_user = os.environ.get("KAGGLE_USERNAME", "arksok")
kaggle_token = os.environ.get("KAGGLE_KEY", os.environ.get("KAGGLE_API_TOKEN", ""))
if not kaggle_token and os.path.exists(os.path.expanduser("~/.kaggle/access_token")):
    with open(os.path.expanduser("~/.kaggle/access_token")) as f:
        kaggle_token = f.read().strip()

if kaggle_token:
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
    token_path = os.path.expanduser("~/.kaggle/access_token")
    with open(token_path, "w") as f:
        f.write(kaggle_token)
    os.chmod(token_path, 0o600)

    with open(os.path.expanduser("~/.kaggle/kaggle.json"), "w") as f:
        f.write(f'{{"username": "{kaggle_user}", "key": "{kaggle_token}"}}')
    os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)

# 2. Настройка PATH и системного окружения
env = os.environ.copy()
env["KAGGLE_USERNAME"] = kaggle_user
env["KAGGLE_KEY"] = kaggle_token
env["KAGGLE_API_TOKEN"] = kaggle_token
env["STAGES"] = os.environ.get("STAGES", "pretrain sft quantize upload")
env["FROM_SCRATCH"] = os.environ.get("FROM_SCRATCH", "1")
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
script = os.environ.get("SCRIPT", "scripts/molab_train_1.5b.sh")
print("\n" + "=" * 65)
print(f"Запуск в Molab: {script} (stages: {env.get('STAGES', 'all')})")
print("=" * 65 + "\n", flush=True)

run_cmd(f"bash {script}", cwd=repo_dir)
