#!/bin/sh
# Start the JSON-lines inference server: Scripts/engine.sh [project-folder]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHONPATH="$ROOT/Python" exec "$ROOT/.venv/bin/python" -m imagineml.server "$@"
