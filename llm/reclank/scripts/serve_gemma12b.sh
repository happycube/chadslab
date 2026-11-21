#!/bin/bash
# Gemma 4 12B through the OpenAI-compatible server on the GPU: by default the BF12 file of the unquantized QAT
# checkpoint (scripts/convert_gemma4_bf12.py: its bfloat16 values as stored, 18.3 GB; the whole of a 24 GB
# card's room after it goes to the context, the 262144 tokens of the model in about 2.6 GB), the 12B's MTP
# assistant as the drafter (3 drafts, the server's defaults), images and audio when an mmproj file is beside
# the model. GEMMA= a Q4_0 GGUF (unsloth's UD-Q4_K_XL: 6.7 GB, ~1.6x the decode) runs the same way. A
# reclank server already on the port is stopped first (so this is also the restart, and it takes the place of
# serve_bolt.sh's or serve_gemma26b.sh's on the same port).
#
#     scripts/serve_gemma12b.sh                              # in the foreground on 127.0.0.1:8080
#     HOST=0.0.0.0 KEY=secret scripts/serve_gemma12b.sh -d   # detached: waits until it serves
#     DRAFTER=off MMPROJ=off scripts/serve_gemma12b.sh -d    # plain text
#     scripts/serve_gemma12b.sh -d --ctx 131072              # other arguments go to the server
#
# GEMMA       the GGUF (default ~/models/gemma-4-12B-BF12/gemma-4-12B-it-qat-BF12.gguf)
# DRAFTER     the assistant GGUF (default ~/models/assistants/gemma-4-12B-it-qat-q4_0-unquantized-assistant-
#             bf16.gguf; off: none)
# MMPROJ      the media encoder (default the first mmproj*.gguf beside GEMMA; off: no images or audio);
#             MEDIA_GPU=0 runs it on the CPU
# HOST PORT   127.0.0.1, 8080
# LOG         the server's log with -d (default ~/.cache/reclank/serve_gemma12b.log)
# KEY, PY and the machine's settings: scripts/serve_lib.sh. The weights load from the file (the page cache
# keeps them after the first start: no weightkeeper, which holds a dense model's matrices only with --dense).
set -u
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=scripts/serve_lib.sh
. scripts/serve_lib.sh

DETACH=0
if [ "${1:-}" = "-d" ] || [ "${1:-}" = "--detach" ]; then DETACH=1; shift; fi
GEMMA=${GEMMA:-$HOME/models/gemma-4-12B-BF12/gemma-4-12B-it-qat-BF12.gguf}
DRAFTER=${DRAFTER:-$HOME/models/assistants/gemma-4-12B-it-qat-q4_0-unquantized-assistant-bf16.gguf}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
LOG=${LOG:-$HOME/.cache/reclank/serve_gemma12b.log}
[ -f "$GEMMA" ] || { echo "serve_gemma12b: no GGUF at $GEMMA (GEMMA=...)" >&2; exit 1; }
GEMMA=$(realpath "$GEMMA")
if [ -z "${MMPROJ:-}" ]; then
    MMPROJ=$(find "$(dirname "$GEMMA")" -maxdepth 1 -name 'mmproj*.gguf' | sort | head -n 1)
fi
[ "${MEDIA_GPU:-1}" = "0" ] && export RECLANK_MEDIA_GPU=0

serve_stop_port "$PORT"

args=(-m server -m "$GEMMA" --host "$HOST" --port "$PORT" --backend cuda)
[ "$DRAFTER" != "off" ] && [ -f "$DRAFTER" ] && args+=(--drafter "$DRAFTER")
[ -n "$MMPROJ" ] && [ "$MMPROJ" != "off" ] && [ -f "$MMPROJ" ] && args+=(--mmproj "$MMPROJ")
serve_run "$LOG" "${args[@]}" "$@"
