#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PY="$SCRIPT_DIR/.venv/bin/python"
cmd="${1:-help}"

case "$cmd" in
  setup)
    uv sync
    "$PY" -m dexcharge.release mark setup
    ;;
  quick)
    "$PY" -m dexcharge.release quick
    ;;
  evaluate)
    "$PY" -m dexcharge.release evaluate
    ;;
  demo)
    "$PY" -m dexcharge.release demo
    ;;
  validate)
    "$PY" -m dexcharge.release validate
    ;;
  all)
    bash "$SCRIPT_DIR/run.sh" setup
    bash "$SCRIPT_DIR/run.sh" evaluate
    bash "$SCRIPT_DIR/run.sh" demo
    bash "$SCRIPT_DIR/run.sh" validate
    ;;
  help|*)
    echo "usage: bash run.sh {setup|quick|evaluate|demo|validate|all}"
    ;;
esac
