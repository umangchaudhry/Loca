#!/usr/bin/env bash
#
# Loca installer — sets up everything needed to run Loca on a Mac:
#   1. an isolated Python venv with the `loca` package
#   2. llama.cpp (the `llama-server` binary that runs local .gguf models)
#   3. a `loca` command on your PATH (~/.local/bin/loca)
#   4. the models folder (~/.loca/models)
#
# Re-runnable (idempotent). After it finishes:  loca --pull qwen3.6-35b  &&  loca
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$HERE"   # the package now lives at the repo root
BIN="$HOME/.local/bin"
MODELS="$HOME/.loca/models"

echo "==> Installing Loca from $PKG"

# 1. Python ----------------------------------------------------------------
if ! command -v python3 >/dev/null 2>&1; then
  echo "✗ python3 not found. Install Python 3.10+ (e.g. https://www.python.org/downloads/)." >&2
  exit 1
fi
echo "    python3: $(python3 --version)"

# 2. venv + editable package ----------------------------------------------
python3 -m venv "$PKG/.venv"
"$PKG/.venv/bin/pip" install -q --upgrade pip
"$PKG/.venv/bin/pip" install -q -e "$PKG[web,pdf]"
echo "✓ Loca installed (isolated venv at $PKG/.venv)"

# 3. llama-server (runs local .gguf models) -------------------------------
# Prefer an existing binary on PATH; otherwise download a prebuilt one into
# ~/.loca/bin (no Homebrew required).
if command -v llama-server >/dev/null 2>&1; then
  echo "✓ llama-server already present: $(command -v llama-server)"
else
  echo "==> Downloading a prebuilt llama-server (no Homebrew needed)…"
  if "$PKG/.venv/bin/loca" --setup-llama; then
    :
  else
    echo "⚠ Auto-download failed. Alternatives:"
    echo "    brew install llama.cpp                 # if you use Homebrew"
    echo "    https://github.com/ggml-org/llama.cpp  # build/download manually"
    echo "  Or skip local models and point Loca at an OpenAI-compatible endpoint."
  fi
fi

# 4. PATH symlink + models folder -----------------------------------------
mkdir -p "$BIN" "$MODELS"
ln -sf "$PKG/.venv/bin/loca" "$BIN/loca"
echo "✓ Linked loca → $BIN/loca"
echo "✓ Models folder: $MODELS"

case ":$PATH:" in
  *":$BIN:"*) ;;
  *) echo "⚠ $BIN is not on your PATH. Add it:"
     echo "    echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc && source ~/.zshrc" ;;
esac

cat <<'EOF'

Done ✓  Next steps:
  1. Get a model (pick for your RAM; downloads from Hugging Face):
       loca --pull qwen3.6-35b         # ~22GB · best all-round, needs 48GB+
       loca --pull gpt-oss-20b         # ~12GB · fast tier, fits 32GB+
     …or just drop any .gguf into ~/.loca/models yourself.
  2. See what's available:   loca --models
  3. Start it:               loca
EOF
