#!/bin/sh
# imagine.sh ["your prompt" [seed]]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HF_HUB_OFFLINE=1 PYTHONPATH="$ROOT/Python" exec "$ROOT/.venv/bin/python" "$ROOT/Scripts/make.py" "$@"
