#!/bin/bash
# EmbeddingGemma 2 (text, images and audio in one space of 768 floats) through the OpenAI-compatible embedding
# server (python -m server.embed: POST /v1/embeddings) on the CPU, its own port, beside a chat server on the GPU.
# Its 1.5 GB of weights load from the files in seconds (no keeper). A reclank server already on the port is
# stopped first (so this is also the restart). Audio inputs need ffmpeg.
#
#     scripts/serve_embedgemma.sh                                # in the foreground on 127.0.0.1:8082
#     HOST=0.0.0.0 KEY=secret scripts/serve_embedgemma.sh -d     # detached: waits until it serves
#     DEVICE=gpu scripts/serve_embedgemma.sh -d                  # the text model on the GPU (BF12), the towers too
#     scripts/serve_embedgemma.sh -d --task query                # other arguments go to the server
#
#     curl -s http://127.0.0.1:8082/v1/embeddings -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
#          -d '{"input": ["a query"], "task": "query"}'
#
# EMBED       the checkpoint (default ~/models/embeddinggemma-2; python -m reclank.setup --model embeddinggemma2
#             --download fetches it)
# DEVICE      cpu (default) or gpu
# THREADS     the CPU threads of the towers (--cpu-threads; default the server's: one a physical core)
# HOST PORT   127.0.0.1, 8082
# LOG         the server's log with -d (default ~/.cache/reclank/serve_embedgemma.log)
# KEY, PY and the machine's settings: scripts/serve_lib.sh.
set -u
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=scripts/serve_lib.sh
. scripts/serve_lib.sh

DETACH=0
if [ "${1:-}" = "-d" ] || [ "${1:-}" = "--detach" ]; then DETACH=1; shift; fi
EMBED=${EMBED:-$HOME/models/embeddinggemma-2}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8082}
LOG=${LOG:-$HOME/.cache/reclank/serve_embedgemma.log}
[ -f "$EMBED/config.json" ] || { echo "serve_embedgemma: no checkpoint at $EMBED (EMBED=...)" >&2; exit 1; }

serve_stop_port "$PORT"

args=(-m server.embed -m "$EMBED" --host "$HOST" --port "$PORT")
case "${DEVICE:-cpu}" in
    cpu) ;;
    gpu) args+=(--gpu) ;;
    *) echo "serve_embedgemma: DEVICE=cpu or gpu" >&2; exit 1 ;;
esac
[ -n "${THREADS:-}" ] && args+=(--cpu-threads "$THREADS")
serve_run "$LOG" "${args[@]}" "$@"
