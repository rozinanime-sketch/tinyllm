#!/usr/bin/env python3
"""
⚡ Grok All-in-One Autonomous Agent CLI (Gemini / Antigravity Style).
Powered by xAI Grok (grok-4.20, grok-4.20-reasoning, grok-4.5).

Capabilities:
- Full Code & Workspace Autonomy: reads, writes, edits, tests, compiles, and self-repairs code.
- Remote VPS Management: SSH execution, remote file read/write, sync, hardware & GPU monitoring.
- Web & Docs Access: fetch web APIs, crates.io, GitHub, and online documentation.
- Dual Mode: One-shot CLI execution or full interactive REPL session with persistent history.
"""

import os
import sys
import json
import time
import re
import fnmatch
import difflib
import atexit
import argparse
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import requests

# Terminal UI via Rich (with graceful ANSI fallback)
try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.table import Table
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None

# ANSI color codes
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
BLUE = "\033[94m"
BOLD = "\033[1m"
DIM = "\033[2m"
ITALIC = "\033[3m"
RESET = "\033[0m"

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT_DIR / ".env"
HIST_FILE = Path.home() / ".grok_agent_history"

# ==============================================================================
# Environment Configuration
# ==============================================================================

def load_env():
    """Load configuration from .env file."""
    if ENV_FILE.exists():
        with open(ENV_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k not in os.environ:
                        os.environ[k] = v

def get_vps_config(override_target: Optional[str] = None) -> Dict[str, Any]:
    """Resolve active VPS connection parameters."""
    host = os.environ.get("VPS_HOST", "5.129.248.204")
    user = os.environ.get("VPS_USER", "root")
    port = int(os.environ.get("VPS_PORT", "22"))
    key_path = os.environ.get("VPS_KEY", "")

    if override_target:
        target = override_target.strip()
        if "@" in target:
            u, rest = target.split("@", 1)
            user = u.strip()
        else:
            rest = target
        if ":" in rest:
            h, p = rest.split(":", 1)
            host = h.strip()
            try:
                port = int(p.strip())
            except ValueError:
                pass
        else:
            host = rest.strip()

    return {
        "host": host,
        "user": user,
        "port": port,
        "key_path": key_path,
        "is_configured": bool(host)
    }

# ==============================================================================
# UI Formatting (Gemini/Antigravity style)
# ==============================================================================

def ui_action_start(tool_name: str, desc: str):
    """Print an active tool invocation line."""
    if RICH_AVAILABLE:
        console.print(f"[bold blue]⚙ {tool_name}[/bold blue]: [cyan]{desc}[/cyan]")
    else:
        print(f"{BOLD}{BLUE}⚙ {tool_name}{RESET}: {CYAN}{desc}{RESET}")

def ui_action_success(msg: str, duration: float):
    """Print successful tool execution."""
    if RICH_AVAILABLE:
        console.print(f"  [bold green]✔[/bold green] {msg} [dim]({duration:.2f}s)[/dim]")
    else:
        print(f"  {BOLD}{GREEN}✔{RESET} {msg} {DIM}({duration:.2f}s){RESET}")

def ui_action_failure(msg: str, duration: float):
    """Print failed tool execution with compact preview."""
    lines = msg.strip().splitlines()
    first_line = lines[0] if lines else "Error"
    if RICH_AVAILABLE:
        console.print(f"  [bold red]✘[/bold red] [red]{first_line}[/red] [dim]({duration:.2f}s)[/dim]")
        if len(lines) > 1:
            console.print(f"[dim red]{'\\n'.join(lines[1:7])}[/dim red]")
    else:
        print(f"  {BOLD}{RED}✘{RESET} {RED}{first_line}{RESET} {DIM}({duration:.2f}s){RESET}")
        if len(lines) > 1:
            print(f"{DIM}{'\\n'.join(lines[1:7])}{RESET}")

# ==============================================================================
# Local File & Shell Tools
# ==============================================================================

def resolve_path(p: Optional[str]) -> Path:
    if not p:
        return Path.cwd()
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path

def tool_run_command(command: str, cwd: Optional[str] = None, timeout: int = 120) -> str:
    """Execute bash command in workspace."""
    run_dir = resolve_path(cwd)
    try:
        proc = subprocess.run(
            ["/bin/bash", "-c", command],
            cwd=run_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout
        )
        out = proc.stdout
        err = proc.stderr
        code = proc.returncode

        lines = (out + ("\n" + err if err else "")).splitlines()
        if len(lines) > 160:
            truncated = lines[:40] + [f"... [{len(lines)-140} lines truncated] ..."] + lines[-100:]
            out_preview = "\n".join(truncated)
        else:
            out_preview = out + ("\n" + err if err else "")

        return json.dumps({
            "command": command,
            "exit_code": code,
            "output": out_preview.strip()
        }, ensure_ascii=False)
    except subprocess.TimeoutExpired:
        return json.dumps({"error": f"Command timed out after {timeout}s."})
    except Exception as e:
        return json.dumps({"error": f"Execution error: {e}"})

def tool_read_file(path: str, start_line: Optional[int] = None, end_line: Optional[int] = None) -> str:
    """Read file with line numbers."""
    p = resolve_path(path)
    if not p.exists():
        return json.dumps({"error": f"File '{path}' does not exist."})
    if p.is_dir():
        return json.dumps({"error": f"'{path}' is a directory. Use list_dir."})

    try:
        content = p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return json.dumps({"error": f"Could not read '{path}': {e}"})

    lines = content.splitlines()
    total = len(lines)
    s = max(1, start_line) if start_line else 1
    e = min(total, end_line) if end_line else total
    selected = lines[s - 1:e]

    width = len(str(e))
    formatted = [f"{str(i).rjust(width)} | {line}" for i, line in enumerate(selected, start=s)]

    return json.dumps({
        "path": str(p),
        "lines": f"{s}-{e} of {total}",
        "content": "\n".join(formatted[:400])
    }, ensure_ascii=False)

def tool_write_file(path: str, content: str, overwrite: bool = True) -> str:
    """Write or overwrite file."""
    p = resolve_path(path)
    if p.exists() and not overwrite:
        return json.dumps({"error": f"File '{path}' already exists and overwrite=false."})
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return json.dumps({
            "status": "success",
            "path": str(p),
            "lines": len(content.splitlines()),
            "bytes": len(content.encode("utf-8"))
        })
    except Exception as e:
        return json.dumps({"error": f"Failed to write '{path}': {e}"})

def tool_edit_file(path: str, target: str, replacement: str) -> str:
    """Surgical search & replace in file."""
    p = resolve_path(path)
    if not p.exists():
        return json.dumps({"error": f"File '{path}' does not exist."})
    try:
        content = p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return json.dumps({"error": f"Failed to read '{path}': {e}"})

    if target not in content:
        target_s = target.strip()
        hint = " (Found with different indentation/whitespace. Read file first to check exact characters)." if target_s in content else ""
        return json.dumps({"error": f"Target not found in '{path}'.{hint}"})

    count = content.count(target)
    if count > 1:
        return json.dumps({"error": f"Target appears {count} times in '{path}'. Add more context lines to ensure uniqueness."})

    new_content = content.replace(target, replacement, 1)
    p.write_text(new_content, encoding="utf-8")
    return json.dumps({"status": "success", "path": str(p), "message": "File successfully updated."})

def tool_list_dir(path: str = ".", max_depth: int = 2) -> str:
    """List directory structure."""
    base = resolve_path(path)
    if not base.exists():
        return json.dumps({"error": f"Path '{path}' does not exist."})
    if not base.is_dir():
        return json.dumps({"error": f"'{path}' is a file. Use read_file."})

    ignored = {".git", "node_modules", "target", "__pycache__", ".venv", "venv", ".cache"}
    items = []

    def walk(curr: Path, depth: int):
        if depth > max_depth:
            return
        try:
            entries = sorted(curr.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        except PermissionError:
            return
        for e in entries:
            if e.name.startswith("."):
                continue
            indent = "  " * depth
            if e.name in ignored:
                items.append(f"{indent}📁 {e.name}/ [skipped]")
                continue
            if e.is_dir():
                items.append(f"{indent}📁 {e.name}/")
                walk(e, depth + 1)
            else:
                sz = e.stat().st_size
                sz_str = f"{sz} B" if sz < 1024 else f"{sz/1024:.1f} KB"
                items.append(f"{indent}📄 {e.name} ({sz_str})")

    walk(base, 0)
    return json.dumps({"path": str(base), "tree": "\n".join(items[:200])}, ensure_ascii=False)

def tool_grep_search(pattern: str, path: str = ".", file_glob: Optional[str] = None) -> str:
    """Regex search in workspace files."""
    base = resolve_path(path)
    if not base.exists():
        return json.dumps({"error": f"Path '{path}' does not exist."})

    matches = []
    regex = re.compile(pattern, re.IGNORECASE)
    ignored = {".git", "node_modules", "target", "__pycache__", ".venv", "venv", ".cache"}

    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ignored and not d.startswith(".")]
        for fname in files:
            if file_glob and not fnmatch.fnmatch(fname, file_glob):
                continue
            fpath = Path(root) / fname
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    for idx, line in enumerate(f, start=1):
                        if regex.search(line):
                            rel = fpath.relative_to(base)
                            matches.append(f"{rel}:{idx}: {line.strip()[:160]}")
                            if len(matches) >= 30:
                                break
            except Exception:
                continue
            if len(matches) >= 30:
                break
        if len(matches) >= 30:
            break

    return json.dumps({"pattern": pattern, "results": matches}, ensure_ascii=False)

def tool_file_search(pattern: str, path: str = ".") -> str:
    """Find files by glob pattern."""
    base = resolve_path(path)
    if not base.exists():
        return json.dumps({"error": f"Path '{path}' does not exist."})

    found = []
    ignored = {".git", "node_modules", "target", "__pycache__", ".venv", "venv", ".cache"}
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ignored and not d.startswith(".")]
        for item in dirs + files:
            if fnmatch.fnmatch(item, pattern) or pattern.lower() in item.lower():
                full = Path(root) / item
                found.append(str(full.relative_to(base)))
                if len(found) >= 30:
                    break
        if len(found) >= 30:
            break

    return json.dumps({"pattern": pattern, "files": found}, ensure_ascii=False)

# ==============================================================================
# Remote VPS Tools (SSH & Sync)
# ==============================================================================

def execute_ssh_command(
    command: str,
    host: Optional[str] = None,
    user: Optional[str] = None,
    port: Optional[int] = None,
    key_path: Optional[str] = None,
    stdin_bytes: Optional[bytes] = None,
    timeout: int = 120
) -> Tuple[int, str, str, str]:
    """Execute command on VPS via SSH."""
    cfg = get_vps_config()
    v_host = host or cfg["host"]
    v_user = user or cfg["user"]
    v_port = port or cfg["port"]
    v_key = key_path or cfg["key_path"]

    if not v_host:
        return 1, "", "No VPS host configured. Specify host or set VPS_HOST in .env.", ""

    target_str = f"{v_user}@{v_host}:{v_port}"
    cmd = [
        "ssh",
        "-p", str(v_port),
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=15"
    ]
    if v_key and os.path.exists(os.path.expanduser(v_key)):
        cmd.extend(["-i", os.path.expanduser(v_key)])
    cmd.append(f"{v_user}@{v_host}")
    cmd.append(command)

    try:
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout
        )
        return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace"), target_str
    except subprocess.TimeoutExpired:
        return 124, "", f"Command timed out after {timeout}s.", target_str
    except Exception as e:
        return 1, "", f"SSH error: {e}", target_str

def tool_vps_exec(command: str, host: Optional[str] = None, user: Optional[str] = None, port: Optional[int] = None, timeout: int = 120) -> str:
    """Run bash command on remote VPS server."""
    code, out, err, target = execute_ssh_command(command, host=host, user=user, port=port, timeout=timeout)
    if code == 255 and "Permission denied" in err:
        err += f"\n[SSH authentication failed for {target}. Ensure public key is authorized on VPS]"
    return json.dumps({
        "vps": target,
        "command": command,
        "exit_code": code,
        "stdout": out[:6000],
        "stderr": err[:3000]
    }, ensure_ascii=False)

def tool_vps_read_file(path: str, host: Optional[str] = None, user: Optional[str] = None, port: Optional[int] = None) -> str:
    """Read remote file on VPS."""
    code, out, err, target = execute_ssh_command(f"cat '{path}'", host=host, user=user, port=port)
    if code != 0:
        return json.dumps({"error": f"Failed to read remote '{path}': {err or out}"})
    return json.dumps({"vps": target, "path": path, "content": out[:8000]}, ensure_ascii=False)

def tool_vps_write_file(path: str, content: str, host: Optional[str] = None, user: Optional[str] = None, port: Optional[int] = None) -> str:
    """Write remote file on VPS."""
    cmd = f"mkdir -p \"$(dirname '{path}')\" && cat > '{path}'"
    code, out, err, target = execute_ssh_command(cmd, host=host, user=user, port=port, stdin_bytes=content.encode("utf-8"))
    if code != 0:
        return json.dumps({"error": f"Failed to write remote '{path}': {err or out}"})
    return json.dumps({"status": "success", "vps": target, "path": path, "bytes": len(content.encode("utf-8"))})

def tool_vps_sync(local_path: str, remote_path: str, direction: str = "upload", host: Optional[str] = None, user: Optional[str] = None, port: Optional[int] = None) -> str:
    """Synchronize files between local workspace and remote VPS using rsync."""
    cfg = get_vps_config()
    v_host = host or cfg["host"]
    v_user = user or cfg["user"]
    v_port = port or cfg["port"]
    v_key = cfg["key_path"]

    ssh_opts = f"ssh -p {v_port} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
    if v_key and os.path.exists(os.path.expanduser(v_key)):
        ssh_opts += f" -i {os.path.expanduser(v_key)}"

    remote_target = f"{v_user}@{v_host}:{remote_path}"
    if direction == "upload":
        cmd = ["rsync", "-avz", "-e", ssh_opts, local_path, remote_target]
    else:
        cmd = ["rsync", "-avz", "-e", ssh_opts, remote_target, local_path]

    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
        return json.dumps({
            "status": "success" if proc.returncode == 0 else "error",
            "direction": direction,
            "output": proc.stdout.strip() or proc.stderr.strip()
        })
    except Exception as e:
        return json.dumps({"error": f"Sync failed: {e}"})

def tool_vps_status(host: Optional[str] = None, user: Optional[str] = None, port: Optional[int] = None) -> str:
    """Check VPS health, memory, disk, CPU, and NVIDIA GPU."""
    cmd = (
        'echo "=== HOST & OS ==="; uname -a; '
        'echo "=== UPTIME & LOAD ==="; uptime; '
        'echo "=== RAM ==="; free -h; '
        'echo "=== ROOT DISK ==="; df -h /; '
        'echo "=== GPU ==="; (command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv 2>/dev/null) || echo "No GPU"'
    )
    code, out, err, target = execute_ssh_command(cmd, host=host, user=user, port=port, timeout=25)
    return json.dumps({"vps": target, "status_info": out if code == 0 else err}, ensure_ascii=False)

# ==============================================================================
# Web Fetch Tool (Documentation, Crates.io, APIs)
# ==============================================================================

def tool_web_fetch(url: str, max_chars: int = 12000) -> str:
    """Fetch documentation, APIs, crates.io, or raw web pages."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; GrokAgent/2.0)"}
        r = requests.get(url, headers=headers, timeout=15)
        text = r.text
        if "<html" in text.lower() or "<body" in text.lower():
            text = re.sub(r"<script.*?</script>", "", text, flags=re.DOTALL)
            text = re.sub(r"<style.*?</style>", "", text, flags=re.DOTALL)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
        return json.dumps({
            "url": url,
            "status_code": r.status_code,
            "content": text[:max_chars]
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"Failed to fetch {url}: {e}"})

# ==============================================================================
# Tool Schemas & Registry
# ==============================================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a bash shell command in the local workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command string to run"},
                    "cwd": {"type": "string", "description": "Optional working directory"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a file with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file"},
                    "start_line": {"type": "integer", "description": "Optional start line"},
                    "end_line": {"type": "integer", "description": "Optional end line"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with UTF-8 content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "File content"}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Surgically replace a unique block of text in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "target": {"type": "string", "description": "Exact text to replace"},
                    "replacement": {"type": "string", "description": "New text"}
                },
                "required": ["path", "target", "replacement"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List directory entries and sizes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path"},
                    "max_depth": {"type": "integer", "description": "Depth (default 2)"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search workspace files for regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern"},
                    "path": {"type": "string", "description": "Search root (default '.')"}
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "file_search",
            "description": "Find files by name or glob.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern"}
                },
                "required": ["pattern"]
            }
        }
    },
    # VPS Tools
    {
        "type": "function",
        "function": {
            "name": "vps_exec",
            "description": "Execute a bash command remotely on the VPS server.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Remote bash command"},
                    "host": {"type": "string", "description": "VPS host"},
                    "user": {"type": "string", "description": "VPS user"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "vps_read_file",
            "description": "Read file on remote VPS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Remote file path"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "vps_write_file",
            "description": "Write file on remote VPS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Remote file path"},
                    "content": {"type": "string", "description": "File content"}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "vps_sync",
            "description": "Sync files between local workspace and remote VPS using rsync.",
            "parameters": {
                "type": "object",
                "properties": {
                    "local_path": {"type": "string", "description": "Local path"},
                    "remote_path": {"type": "string", "description": "Remote VPS path"},
                    "direction": {"type": "string", "enum": ["upload", "download"], "description": "upload or download"}
                },
                "required": ["local_path", "remote_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "vps_status",
            "description": "Check VPS health, RAM, disk, CPU, and NVIDIA GPU.",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "VPS host"}
                }
            }
        }
    },
    # Web Tool
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch documentation, crates.io, APIs, or raw web page text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full HTTP/HTTPS URL"}
                },
                "required": ["url"]
            }
        }
    }
]

DISPATCHER = {
    "run_command": tool_run_command,
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "edit_file": tool_edit_file,
    "list_dir": tool_list_dir,
    "grep_search": tool_grep_search,
    "file_search": tool_file_search,
    "vps_exec": tool_vps_exec,
    "vps_read_file": tool_vps_read_file,
    "vps_write_file": tool_vps_write_file,
    "vps_sync": tool_vps_sync,
    "vps_status": tool_vps_status,
    "web_fetch": tool_web_fetch
}

# ==============================================================================
# Agent Prompt & Autonomous Loop
# ==============================================================================

def build_system_prompt() -> str:
    """Build dynamic system prompt with workspace and git context."""
    cwd = Path.cwd()
    git_branch = "unknown"
    try:
        b_res = subprocess.run(["git", "branch", "--show-current"], cwd=cwd, stdout=subprocess.PIPE, text=True, timeout=2)
        if b_res.returncode == 0:
            git_branch = b_res.stdout.strip()
    except Exception:
        pass

    return f"""You are an elite autonomous AI coding agent and systems engineer (Gemini / Antigravity style).
Working directory: {cwd} (Git branch: {git_branch})

CORE PRINCIPLES:
1. TOTAL AUTONOMY & DIRECT ACTION:
   - When the user gives you a request, TAKE IMMEDIATE ACTION using your tools.
   - Do NOT ask the user to manually run commands or edit files when you can do it for them.
   - When modifying code, read existing files first (`read_file`) to inspect exact lines and conventions.
   - Verify all created or modified code with `run_command` (e.g. `cargo check`, `cargo test`, `python3 -m py_compile`).
   - If an error occurs, analyze it, use `edit_file` to fix the problem, and re-test until it works.
2. VPS & REMOTE OPERATIONS:
   - Use `vps_exec`, `vps_read_file`, `vps_write_file`, `vps_sync`, `vps_status` for remote server control.
3. WEB & DOCS ACCESS:
   - Use `web_fetch` to retrieve API docs, crate specs from crates.io, or online references when needed.
4. COMMUNICATION:
   - Deliver clear, high-signal, concise summaries of what was done and verified.
"""

def agent_loop(messages: List[Dict[str, Any]], api_key: str, model: str, max_turns: int = 25) -> Optional[str]:
    """Execute autonomous agent loop."""
    url = "https://api.x.ai/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    turn = 0
    while turn < max_turns:
        turn += 1
        payload = {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "stream": True
        }

        try:
            res = requests.post(url, headers=headers, json=payload, stream=True, timeout=120)
            if res.status_code != 200:
                print(f"\n{RED}xAI API Error ({res.status_code}): {res.text}{RESET}")
                return None

            accumulated_content = []
            accumulated_reasoning = []
            tool_calls_map: Dict[int, Dict[str, Any]] = {}
            in_reasoning = False

            for line in res.iter_lines():
                if not line:
                    continue
                line_str = line.decode("utf-8")
                if not line_str.startswith("data: "):
                    continue
                data_str = line_str[6:].strip()
                if data_str == "[DONE]":
                    break

                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = data.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})

                # Stream reasoning
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if rc:
                    if not in_reasoning:
                        in_reasoning = True
                        sys.stdout.write(f"\n{DIM}{ITALIC}✦ Thinking... ")
                    sys.stdout.write(rc)
                    sys.stdout.flush()
                    accumulated_reasoning.append(rc)

                # Stream content
                cc = delta.get("content")
                if cc:
                    if in_reasoning:
                        in_reasoning = False
                        sys.stdout.write(f"{RESET}\n\n")
                    sys.stdout.write(cc)
                    sys.stdout.flush()
                    accumulated_content.append(cc)

                # Accumulate tool calls
                for tc in delta.get("tool_calls", []):
                    idx = tc.get("index", 0)
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""}
                        }
                    if tc.get("id"):
                        tool_calls_map[idx]["id"] += tc["id"]
                    f = tc.get("function", {})
                    if f.get("name"):
                        tool_calls_map[idx]["function"]["name"] += f["name"]
                    if f.get("arguments"):
                        tool_calls_map[idx]["function"]["arguments"] += f["arguments"]

            if in_reasoning:
                sys.stdout.write(f"{RESET}\n\n")
            elif accumulated_content:
                sys.stdout.write("\n")

            full_text = "".join(accumulated_content)

            # If tool calls requested, execute
            if tool_calls_map:
                tcs_list = [tool_calls_map[i] for i in sorted(tool_calls_map.keys())]
                messages.append({
                    "role": "assistant",
                    "content": full_text or "",
                    "tool_calls": tcs_list
                })

                for tc in tcs_list:
                    call_id = tc["id"]
                    func_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"]

                    try:
                        args = json.loads(raw_args) if raw_args else {}
                    except json.JSONDecodeError:
                        args = {}

                    desc = args.get("command") or args.get("path") or args.get("url") or args.get("pattern") or json.dumps(args, ensure_ascii=False)
                    ui_action_start(func_name, desc)

                    t0 = time.time()
                    handler = DISPATCHER.get(func_name)
                    if handler:
                        try:
                            result_str = handler(**args)
                        except Exception as e:
                            result_str = json.dumps({"error": f"Handler error: {e}"})
                    else:
                        result_str = json.dumps({"error": f"Unknown tool: '{func_name}'"})

                    duration = time.time() - t0

                    try:
                        res_data = json.loads(result_str)
                        if "error" in res_data:
                            ui_action_failure(res_data["error"], duration)
                        elif res_data.get("exit_code", 0) != 0:
                            ui_action_failure(f"Exit {res_data.get('exit_code')}: {res_data.get('output', '')}", duration)
                        else:
                            msg = res_data.get("message") or f"Success ({len(result_str)} bytes)"
                            ui_action_success(msg, duration)
                    except Exception:
                        ui_action_success("Completed", duration)

                    messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": func_name,
                        "content": result_str
                    })

                continue

            if full_text:
                messages.append({"role": "assistant", "content": full_text})
            return full_text

        except KeyboardInterrupt:
            print(f"\n{YELLOW}[Действие прервано пользователем]{RESET}")
            return None
        except Exception as e:
            print(f"\n{RED}Ошибка выполнения агента: {e}{RESET}")
            return None

    print(f"\n{YELLOW}[Достигнут предел итераций ({max_turns})]{RESET}")
    return None

# ==============================================================================
# CLI & REPL Interfaces
# ==============================================================================

def setup_readline():
    try:
        import readline
        if HIST_FILE.exists():
            try:
                readline.read_history_file(str(HIST_FILE))
            except Exception:
                pass
        readline.set_history_length(1000)
        def save():
            try:
                readline.write_history_file(str(HIST_FILE))
            except Exception:
                pass
        atexit.register(save)
    except ImportError:
        pass

def repl(api_key: str, model: str):
    """Interactive REPL session."""
    setup_readline()
    system_prompt = build_system_prompt()
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    cfg = get_vps_config()
    vps_desc = f"{cfg['user']}@{cfg['host']}"

    if RICH_AVAILABLE:
        console.print(Panel(
            f"[bold cyan]Model:[/bold cyan] [green]{model}[/green]  |  "
            f"[bold cyan]Workspace:[/bold cyan] [yellow]{Path.cwd().name}[/yellow]  |  "
            f"[bold cyan]VPS:[/bold cyan] [magenta]{vps_desc}[/magenta]\n"
            f"[dim]Команды: /clear (очистить), /vps (проверить VPS), /tools, /model <имя>, /exit (выход)[/dim]",
            title="[bold blue]⚡ Grok All-in-One Autonomous Agent ⚡[/bold blue]",
            border_style="blue"
        ))
    else:
        print(f"{BOLD}{BLUE}=== Grok All-in-One Autonomous Agent ==={RESET}")
        print(f"Model: {model} | Workspace: {Path.cwd().name} | VPS: {vps_desc}\n")

    current_model = model

    while True:
        try:
            prompt = f"{BOLD}{CYAN}grok > {RESET}"
            user_input = input(prompt).strip()
            if not user_input:
                continue

            if user_input.startswith('"""') or user_input.startswith("'''"):
                buf = [user_input[3:]]
                while True:
                    line = input(f"{DIM}... {RESET}")
                    if line.endswith('"""') or line.endswith("'''"):
                        buf.append(line[:-3])
                        break
                    buf.append(line)
                user_input = "\n".join(buf).strip()

            if user_input in ("/exit", "exit", "quit", ":q"):
                print("Сессия завершена.")
                break
            elif user_input == "/clear":
                messages = [{"role": "system", "content": build_system_prompt()}]
                print(f"{DIM}Контекст очищен.{RESET}\n")
                continue
            elif user_input.startswith("/model"):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1:
                    m = parts[1].strip()
                    current_model = "grok-4.20-0309-reasoning" if m in ("reasoning", "reason") else m
                    print(f"{GREEN}Модель: {current_model}{RESET}\n")
                else:
                    print(f"Текущая модель: {GREEN}{current_model}{RESET}\n")
                continue
            elif user_input == "/tools":
                print(f"\n{BOLD}{CYAN}Доступные инструменты (13):{RESET}")
                for t in TOOLS:
                    print(f"  • {BOLD}{t['function']['name']}{RESET}: {t['function']['description']}")
                print()
                continue
            elif user_input.startswith("/vps"):
                print(f"Проверка связи с VPS {vps_desc}...")
                res = json.loads(tool_vps_status())
                print(res.get("status_info") or res)
                continue
            elif user_input == "/help":
                print(f"{CYAN}Команды: /clear, /vps, /tools, /model <имя>, /exit{RESET}\n")
                continue

            messages.append({"role": "user", "content": user_input})
            print()
            agent_loop(messages, api_key, current_model)
            print()

        except (KeyboardInterrupt, EOFError):
            print("\nСессия завершена.")
            break

def main():
    load_env()

    parser = argparse.ArgumentParser(description="Grok All-in-One Autonomous Agent CLI")
    parser.add_argument("prompt", nargs="*", help="Прямой запрос для выполнения агентом")
    parser.add_argument("-m", "--model", default=None, help="Модель xAI")
    args = parser.parse_args()

    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print(f"{RED}Не найден XAI_API_KEY в .env или переменных окружения.{RESET}")
        sys.exit(1)

    model = args.model or os.getenv("XAI_MODEL", "grok-4.20-non-reasoning")

    # One-shot command execution
    if args.prompt:
        user_query = " ".join(args.prompt)
        messages = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": user_query}
        ]
        agent_loop(messages, api_key, model)
        return

    # Interactive REPL
    repl(api_key, model)

if __name__ == "__main__":
    main()
