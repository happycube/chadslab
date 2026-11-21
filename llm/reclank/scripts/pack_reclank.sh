#!/bin/bash
# A copy of this tree with its libraries built here, for a machine that cannot build them: the CUDA
# library of a GPU arch and the C library of a CPU tier go in its prebuilt/ folder, which reclank takes
# before it looks for a compiler (backends/libs.py). Pascal needs CUDA 12 (13 stops at sm_75), and CUDA
# 12.8's headers do not build with Ubuntu 26.04's glibc 2.43 and gcc 15; a machine with a fixed
# toolkit packs for one without.
#
#     scripts/pack_reclank.sh                          sm_61 + avx512_vnni, avx512, avx2 into ~/reclank-sm61.tar.gz
#     ARCHS="61 86" TIERS="avx512_vnni avx2" OUT=/tmp/r.tar.gz scripts/pack_reclank.sh
#
# The tree is the files of git here (tracked, and new ones not ignored) as they are in the working tree; the
# libraries are built from that copy itself, so their keys are those of the copy. A library still matches
# after the copy is edited only where the edit leaves its sources alone (Python, docs); an edit of a
# kernel makes the copy build again, which needs the compiler.
#
# ARCHS   the CUDA archs (default 61)        TIERS  the CPU tiers (default avx512_vnni avx512 avx2: the CPU's
#         own tier, and RECLANK_CPU=avx512 or avx2 in place of it with nothing to build)
# OUT     the archive (default ~/reclank-sm<archs>.tar.gz)
# The compilers are this machine's: ~/.config/reclank/env (RECLANK_CUDA, NVCC_CCBIN) is sourced first.
set -eu
cd "$(dirname "$0")/.." || exit 1
ENVF=${RECLANK_ENV:-$HOME/.config/reclank/env}
# shellcheck disable=SC1090
[ -f "$ENVF" ] && . "$ENVF"
ARCHS=${ARCHS:-61}
TIERS=${TIERS:-avx512_vnni avx512 avx2}
OUT=${OUT:-$HOME/reclank-sm$(echo "$ARCHS" | tr ' ' '-').tar.gz}
if [ -z "${PY:-}" ]; then
    for p in "${VIRTUAL_ENV:-/nonexistent}/bin/python" .venv/bin/python "$HOME/.venvs/reclank/bin/python"; do
        [ -x "$p" ] && { PY=$p; break; }
    done
    PY=${PY:-python3}
fi
TMP=$(mktemp -d "${TMPDIR:-/tmp}/reclank-pack.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
T=$TMP/reclank
mkdir -p "$T"
echo "pack: the tree into $T"
git ls-files -z --cached --others --exclude-standard . | while IFS= read -r -d '' f; do
    [ -e "$f" ] && printf '%s\0' "$f"
done | tar --null -T - -cf - | tar -xf - -C "$T"
rev=$(git rev-parse --short HEAD)
dirty=$(git status --porcelain -- . | grep -c . || true)

# the builds in the copy (its own cache: the objects' keys have its paths, and ~/.cache stays clean)
export RECLANK_LIBS_DIR=$TMP/libs
for a in $ARCHS; do
    echo "pack: CUDA sm_$a"
    (cd "$T" && PYTHONPATH=. "$PY" -m reclank.backends.cuda.build --prebuilt prebuilt "$a")
done
for t in $TIERS; do
    echo "pack: CPU $t"
    (cd "$T" && PYTHONPATH=. "$PY" -m reclank.backends.cpu.build --prebuilt prebuilt "$t")
done

# the check: each library found with no toolkit at all (a toolkit that does not exist)
unset RECLANK_LIBS_DIR
for a in $ARCHS; do
    (cd "$T" && PYTHONPATH=. RECLANK_CUDA=/nonexistent/nvcc RECLANK_LIBS_DIR=$TMP/none "$PY" -c "
from reclank.backends.cuda import build
p = build.build(($a, ''))
assert '/prebuilt/' in str(p), p
print('pack: found', p.name)")
done
# (and loaded: its symbols resolve, its constructors run; a tier this CPU lacks may not load here)
for t in $TIERS; do
    (cd "$T" && PYTHONPATH=. CC=/nonexistent/cc RECLANK_LIBS_DIR=$TMP/none "$PY" -c "
from reclank.backends.cpu import build
p = build.build('$t')
assert p is not None and '/prebuilt/' in str(p), p
print('pack: found', p.name)")
    if ! (cd "$T" && PYTHONPATH=. "$PY" -c "
import ctypes, sys
from reclank.backends.cpu import build
ctypes.CDLL(str(build.build('$t')))
print('pack: loaded the $t library')"); then
        best=$(cd "$T" && PYTHONPATH=. "$PY" -c "from reclank.backends.cpu import build; print(build.best_tier())")
        [ "$t" = "$best" ] && exit 1
        echo "pack: (the $t library did not load on this CPU, whose tier is $best)"
    fi
done

cat > "$T/prebuilt/README.txt" <<EOF
Libraries built on $(hostname) on $(date +%F) from this copy of the tree (git $rev, $dirty files
changed from it): CUDA sm $ARCHS, CPU tiers $TIERS. reclank loads them in place of building (no
nvcc, no C compiler needed) while the copy's C and CUDA sources are unchanged: see
reclank/backends/libs.py. RECLANK_PREBUILT=off builds from the sources instead.

$(cd "$T/prebuilt" && ls -l *.so | awk '{print $5, $9}')

On the other machine (the NVIDIA driver installed: nvidia-smi works):

    sudo apt install python3-numpy python3-jinja2 python3-pil python3-regex
    tar -xzf $(basename "$OUT") && cd reclank
    python3 -m reclank.setup                # the report: the GPU, "toolkits prebuilt ..."
    python3 -c "from reclank.backends.cuda import runtime; runtime.lib(); print('CUDA library loaded')"

The servers (each script's head lists its settings; -d: in the background, waiting until it serves; a server
already on the port is stopped first, so the two chat models take each other's place on 8080):

    CTX=fit scripts/serve_bolt.sh -d        # Nemotron 3.5 Bolt + its LiLiCorr drafter, GPU, port 8080
                                            #   (BOLT=its folder; CTX=fit: every expert on the card)
    scripts/serve_gemma26b.sh -d            # Gemma 4 26B q4_0 + its q4_0 drafter + images, GPU, port 8080
                                            #   (GEMMA=the GGUF, DRAFTER=, MMPROJ=)
    scripts/serve_gemma12b.sh -d            # Gemma 4 12B BF12 (convert_gemma4_bf12.py) + its drafter + images,
                                            #   GPU, port 8080 (GEMMA= a Q4_0 GGUF runs the same way)
    scripts/serve_embedgemma.sh -d          # EmbeddingGemma 2 on the CPU, port 8082 (EMBED=its folder)

HOST=0.0.0.0 serves the network; KEY=... the API key (else ~/.config/reclank/api_key, else change-me).
With more than one GPU, CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=N pick the card (in
~/.config/reclank/env, which the scripts source).
EOF
tar -czf "$OUT" -C "$TMP" reclank
echo "pack: $OUT ($(du -h "$OUT" | cut -f1)); git $rev, $dirty changed files"
