#!/usr/bin/env python3
"""
Arknights Lore MCP (Model Context Protocol) Server Runner.
Подключает Claude CLI, Codex, Cursor, Antigravity к каноничной базе Arknights.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/alex/Проекты/tinyllm")
BIN = ROOT / "target/release/tl-rag"


def main():
    if not BIN.exists():
        sys.stderr.write("[MCP] Building tl-rag release binary...\n")
        subprocess.run(["cargo", "build", "--release", "-p", "tl-rag"], cwd=str(ROOT), check=True)

    # Запускаем в рабочем каталоге проекта для корректного доступа к data/store
    os.chdir(str(ROOT))
    os.execv(str(BIN), [str(BIN), "mcp"] + sys.argv[1:])


if __name__ == "__main__":
    main()
