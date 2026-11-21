# shellcheck shell=bash
# The common part of the serve_*.sh scripts (serve_bolt.sh, serve_gemma26b.sh, serve_embedgemma.sh), sourced by
# each from the root of the tree: the machine's settings, the Python, the API key, and the functions
#
#     serve_stop_port PORT                 stop the reclank server on the port (anything else there: exit)
#     serve_keeper CHECKPOINT NAME LOG     the checkpoint's weightkeeper kept or started (the keepers of other
#                                          models stopped first unless KEEP_OTHERS=1: their memory); KEEPER=0: none
#     serve_run LOG ARG...                 $PY ARG... in the foreground, or with DETACH=1 in the background, waiting
#                                          until it serves
#
# The settings of a machine (the GPUs to use, the CUDA compiler of the builds, RECLANK_* defaults) go in
# ~/.config/reclank/env (or the file RECLANK_ENV names), sourced first when it exists.
# PY   the Python with reclank's requirements (default: the active venv's, else .venv's here, else
#      ~/.venvs/reclank's, else python3)
# KEY  the API key; else RECLANK_API_KEY; else the first line of ~/.config/reclank/api_key; else the
#      server's default (server/http.py)

ENVF=${RECLANK_ENV:-$HOME/.config/reclank/env}
# shellcheck disable=SC1090
[ -f "$ENVF" ] && . "$ENVF"
if [ -z "${PY:-}" ]; then
    for p in "${VIRTUAL_ENV:-/nonexistent}/bin/python" .venv/bin/python "$HOME/.venvs/reclank/bin/python"; do
        [ -x "$p" ] && { PY=$p; break; }
    done
    PY=${PY:-python3}
fi
command -v "$PY" > /dev/null || { echo "no Python at $PY (PY=...)" >&2; exit 2; }
if [ -z "${KEY:-}" ]; then
    KEY=${RECLANK_API_KEY:-}
    [ -z "$KEY" ] && [ -f "$HOME/.config/reclank/api_key" ] && KEY=$(head -n 1 "$HOME/.config/reclank/api_key")
fi
# (no key given: the server's default, not an empty one, which would turn the check off)
if [ -n "$KEY" ]; then export RECLANK_API_KEY=$KEY; else unset RECLANK_API_KEY; fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
SERVE=${SERVE:-$(basename "$0" .sh)}

serve_stop_port() {
    local port=$1 pid
    pid=$(ss -ltnpH "sport = :$port" 2>/dev/null | grep -o 'pid=[0-9]*' | head -n 1 | cut -d= -f2)
    [ -z "$pid" ] && return 0
    if ! tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q -- "-m server"; then
        echo "$SERVE: port $port is taken by pid $pid: $(tr '\0' ' ' < "/proc/$pid/cmdline" | cut -c1-120)" >&2
        exit 1
    fi
    echo "$SERVE: stopping the server on port $port (pid $pid)"
    kill "$pid"
    for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
    while kill -0 "$pid" 2>/dev/null; do sleep 1; done
    return 0
}

serve_keeper() {
    local ckpt name klog have=0 f kpid path kname
    ckpt=$(realpath -m "$1"); name=$2; klog=$3
    [ "${KEEPER:-1}" = "0" ] && return 0
    mkdir -p "$(dirname "$klog")"
    # (--list: NAME pid PID MODEL GB "GB" [locked] CHECKPOINT (SOCKET), or "no weightkeeper running")
    while read -r -a f; do
        [ ${#f[@]} -ge 7 ] && [[ ${f[2]} =~ ^[0-9]+$ ]] || continue
        kname=${f[0]}; kpid=${f[2]}; path=${f[${#f[@]}-2]}
        if [ "$(realpath -m "$path")" = "$ckpt" ]; then have=1; continue; fi
        [ "${KEEP_OTHERS:-0}" = "1" ] && continue
        echo "$SERVE: stopping the keeper $kname (pid $kpid, ${f[5]} GB: $path)"
        if [ "$kname" = "(default)" ]; then "$PY" scripts/weightkeeper.py --stop > /dev/null
        else "$PY" scripts/weightkeeper.py --stop --name "$kname" > /dev/null; fi
        while kill -0 "$kpid" 2>/dev/null; do sleep 1; done
        sleep 5                          # (its memory back before the next keeper counts it)
    done < <("$PY" scripts/weightkeeper.py --list 2>/dev/null)
    [ "$have" = "1" ] && return 0
    local named="" try kp
    "$PY" scripts/weightkeeper.py --status > /dev/null 2>&1 && named="--name $name"   # (the default socket is taken)
    for try in 1 2 3; do
        echo "$SERVE: starting the keeper of $(basename "$ckpt") (its log: $klog)"
        # shellcheck disable=SC2086
        setsid nohup "$PY" scripts/weightkeeper.py "$ckpt" $named > "$klog" 2>&1 < /dev/null &
        kp=$!
        until grep -q -E "ready in|not enough memory|Traceback" "$klog" 2>/dev/null || ! kill -0 $kp 2>/dev/null; do
            sleep 2
        done
        grep -q "ready in" "$klog" && break
        grep -E "not enough memory|Error" "$klog" | tail -n 1 >&2
        [ $try -lt 3 ] && sleep 10
    done
    grep -q "ready in" "$klog" || { echo "$SERVE: the keeper did not start (KEEPER=0: from the files)" >&2; exit 1; }
    grep "ready in" "$klog"
}

serve_run() {
    local log=$1 sp
    shift
    if [ "${DETACH:-0}" = "0" ]; then
        exec "$PY" "$@"
    fi
    mkdir -p "$(dirname "$log")"
    setsid nohup "$PY" "$@" > "$log" 2>&1 < /dev/null &
    sp=$!
    echo "$SERVE: the server starting (pid $sp, its log: $log)"
    until grep -q -E "server http://" "$log" 2>/dev/null || ! kill -0 $sp 2>/dev/null; do sleep 2; done
    if ! grep -q "server http://" "$log"; then
        echo "$SERVE: the server stopped:" >&2
        tail -n 20 "$log" >&2
        exit 1
    fi
    grep -E "^ready in|^GPU:|^MTP:|loaded in|server http" "$log" | cut -c1-240
}
