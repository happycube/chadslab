#!/bin/bash
# Gemma 4 26B-A4B (the QAT q4_0 GGUF) through the OpenAI-compatible server on the GPU, its weights from a
# weightkeeper: the q4_0 assistant as the MTP drafter when it is there (3 drafts, the server's defaults), images
# when the mmproj file is beside the model. The server's defaults size the rest to the card (a 24 GB card holds
# every expert; a smaller one keeps the hot experts and runs the rest on the CPU; below 12 GB a shorter context).
# A reclank server already on the port is stopped first (so this is also the restart, and it takes the place of
# serve_bolt.sh's on the same port), and so are the keepers of other models unless KEEP_OTHERS=1.
#
#     scripts/serve_gemma26b.sh                              # in the foreground on 127.0.0.1:8080
#     HOST=0.0.0.0 KEY=secret scripts/serve_gemma26b.sh -d   # detached: waits until it serves
#     DRAFTER=off MMPROJ=off scripts/serve_gemma26b.sh -d    # plain text
#     scripts/serve_gemma26b.sh -d --ctx 65536               # other arguments go to the server
#
# GEMMA       the GGUF (default ~/models/gemma-4-26B/gemma-4-26B_q4_0-it.gguf)
# DRAFTER     the assistant GGUF (default ~/models/assistants/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant-
#             q4_0.gguf; off: none)
# MMPROJ      the vision encoder (default mmproj-BF16.gguf beside GEMMA; off: no images); MEDIA_GPU=0 runs it on
#             the CPU (its ~2 GB of the GPU left to the experts; an image ~10 s on the CPU)
# HOST PORT   127.0.0.1, 8080
# KEEPER=0    the weights from the file, no keeper; KEEP_OTHERS=1: the other keepers stay
# LOG         the server's log with -d (default ~/.cache/reclank/serve_gemma26b.log; the keeper's beside it)
# KEY, PY and the machine's settings: scripts/serve_lib.sh.
set -u
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=scripts/serve_lib.sh
. scripts/serve_lib.sh

DETACH=0
if [ "${1:-}" = "-d" ] || [ "${1:-}" = "--detach" ]; then DETACH=1; shift; fi
GEMMA=${GEMMA:-$HOME/models/gemma-4-26B/gemma-4-26B_q4_0-it.gguf}
DRAFTER=${DRAFTER:-$HOME/models/assistants/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant-q4_0.gguf}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
LOG=${LOG:-$HOME/.cache/reclank/serve_gemma26b.log}
[ -f "$GEMMA" ] || { echo "serve_gemma26b: no GGUF at $GEMMA (GEMMA=...)" >&2; exit 1; }
GEMMA=$(realpath "$GEMMA")
MMPROJ=${MMPROJ:-$(dirname "$GEMMA")/mmproj-BF16.gguf}
[ "${MEDIA_GPU:-1}" = "0" ] && export RECLANK_MEDIA_GPU=0

serve_stop_port "$PORT"
serve_keeper "$GEMMA" gemma "$(dirname "$LOG")/weightkeeper_gemma26b.log"

args=(-m server -m "$GEMMA" --host "$HOST" --port "$PORT" --backend cuda)
[ "$DRAFTER" != "off" ] && [ -f "$DRAFTER" ] && args+=(--drafter "$DRAFTER")
[ "$MMPROJ" != "off" ] && [ -f "$MMPROJ" ] && args+=(--mmproj "$MMPROJ")
serve_run "$LOG" "${args[@]}" "$@"
