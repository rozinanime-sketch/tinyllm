
Use the local codebase index before scanning repository files.


questions, or use `symbol`, `refs`, `impact`, and `graph` for symbol lookup,
references, change impact, and HTML graph export. Use one session tag per
conversation: unchanged evidence you already received comes back as
`reused: true`, and evidence that changed is listed under `memory.invalidated`.
Before relying on something read earlier, run
stale data.

# Development Tools

## Rust
- Use rust-analyzer for Rust code intelligence when available.
- Run cargo clippy --workspace --all-targets when checking Rust quality.
- Use cargo audit for dependency security checks.
- Use cargo flamegraph only when profiling CPU performance is requested.

## Python
- Use Ruff to lint Python files:
  ruff check .
- Use Ruff to format Python files only when explicitly requested:
  ruff format .
- Use Pyright to check Python types:
  pyright

## General rules
- Do not run every tool after every change.
- Select tools relevant to the modified files.
- Prefer targeted checks over full workspace checks.
- Do not automatically modify files to fix warnings.
- Report errors separately from warnings.
- Never expose API keys, tokens or secrets in logs.
