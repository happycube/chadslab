#!/bin/bash
# Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, its checkpoint directory) through the OpenAI-compatible
# server on the GPU: every expert on the card, text and images (docs/INKLING2.md). A reclank server already
# on the port is stopped first (so this is also the restart). The longest context on a 24 GB card: --ctx 131072.
#
#     scripts/serve_inkling2.sh                              # in the foreground on 127.0.0.1:8080
#     HOST=0.0.0.0 KEY=secret scripts/serve_inkling2.sh -d   # detached: waits until it serves
#     scripts/serve_inkling2.sh -d --ctx 131072              # other arguments go to the server
#
# INKLING     the checkpoint directory (default ~/models/Inkling-2-Mini)
# HOST PORT   127.0.0.1, 8080
# LOG         the server's log with -d (default ~/.cache/reclank/serve_inkling2.log)
# KEY, PY (a Python with the regex module: the tokenizer's pattern) and the machine's settings:
# scripts/serve_lib.sh.
set -u
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=scripts/serve_lib.sh
. scripts/serve_lib.sh

DETACH=0
if [ "${1:-}" = "-d" ] || [ "${1:-}" = "--detach" ]; then DETACH=1; shift; fi
INKLING=${INKLING:-$HOME/models/Inkling-2-Mini}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
LOG=${LOG:-$HOME/.cache/reclank/serve_inkling2.log}
[ -f "$INKLING/config.json" ] || { echo "serve_inkling2: no checkpoint at $INKLING (INKLING=...)" >&2; exit 1; }
"$PY" -c "import regex" 2> /dev/null || { echo "serve_inkling2: $PY has no regex module (pip install regex)" >&2; exit 2; }

serve_stop_port "$PORT"
serve_run "$LOG" -m server --model "$(realpath "$INKLING")" --host "$HOST" --port "$PORT" --backend cuda "$@"
