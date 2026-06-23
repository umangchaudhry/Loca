# Loca (package: `localagent`)

Loca is a local, Claude-Code-like coding agent that runs LLMs on your own machine
via llama.cpp — shell, file edits, web, skills, sub-agents, memory, MCP, hooks.

**📖 Full documentation is in the [top-level README](../README.md)** — first-time
setup, model recommendations (what to download for 32 / 48 / 128 GB), the
models-folder workflow, permissions, and configuration.

## Quick install (from the repository root)

```bash
./install.sh                 # venv + llama.cpp + `loca` on your PATH + ~/.loca/models
loca --pull qwen3-coder-30b  # download a model from Hugging Face (~18 GB)
loca                         # run it
```

## Develop

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m localagent --version
```

MIT.
