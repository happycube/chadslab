#!/bin/bash
# Nemotron 3.5 Bolt through the OpenAI-compatible server, its weights from a weightkeeper: the
# LiLiCorr drafter when its directory is there, the image encoder on the CPU (--mmproj-gpu off: the
# GPU's memory stays with the hot experts), a 262144-position cache. A reclank server already on the
# port is stopped first (so this is also the restart), and so are the keepers of other models, whose
# memory Bolt's keeper needs.
#
#     scripts/serve_bolt.sh                                  # in the foreground on 127.0.0.1:8080
#     HOST=0.0.0.0 KEY=secret scripts/serve_bolt.sh -d       # detached: waits until it serves
#     CTX=fit scripts/serve_bolt.sh -d                       # every expert on the GPU, a shorter context
#     scripts/serve_bolt.sh -d --image-budget 512            # other arguments go to the server
#
# BOLT          the checkpoint (default ~/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB)
# DRAFTER       the drafter (default $BOLT-LiLiCorr; off: none)
# HOST PORT CTX 127.0.0.1, 8080, 262144; CTX=fit: the largest context up to 262144 that keeps every
#               expert on the GPU (--ctx-fit: ~110K on a 24 GB card, with the drafter's reserve; FIT_MAX
#               the cap), else 262144 with the experts that fit (93% on the P6000)
# KEEPER=0      the weights from the files, no keeper; KEEP_OTHERS=1: the other keepers stay
# LOG           the server's log with -d (default ~/.cache/reclank/serve_bolt.log; the keeper's
#               beside it)
# KEY, PY and the machine's settings: scripts/serve_lib.sh.
set -u
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=scripts/serve_lib.sh
. scripts/serve_lib.sh

DETACH=0
if [ "${1:-}" = "-d" ] || [ "${1:-}" = "--detach" ]; then DETACH=1; shift; fi
BOLT=${BOLT:-$HOME/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
CTX=${CTX:-262144}
LOG=${LOG:-$HOME/.cache/reclank/serve_bolt.log}
[ -f "$BOLT/config.json" ] || { echo "serve_bolt: no checkpoint at $BOLT (BOLT=...)" >&2; exit 1; }
BOLT=$(realpath "$BOLT")
DRAFTER=${DRAFTER:-$BOLT-LiLiCorr}

serve_stop_port "$PORT"
serve_keeper "$BOLT" bolt "$(dirname "$LOG")/weightkeeper_bolt.log"

args=(-m server -m "$BOLT" --host "$HOST" --port "$PORT" --backend cuda --mmproj-gpu off)
if [ "$CTX" = "fit" ]; then args+=(--ctx "${FIT_MAX:-262144}" --ctx-fit); else args+=(--ctx "$CTX"); fi
[ "$DRAFTER" != "off" ] && [ -f "$DRAFTER/config.json" ] && args+=(--drafter "$DRAFTER")
serve_run "$LOG" "${args[@]}" "$@"
