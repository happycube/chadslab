#!/bin/bash
# A CUDA 12 toolkit that builds on glibc 2.41 and later (Ubuntu 26.04: glibc 2.43, gcc 15), for Pascal and
# Maxwell, which CUDA 13 no longer builds. glibc now declares cospi, sinpi and rsqrt (and their float forms)
# noexcept, and CUDA 12.8's crt/math_functions.h declares them without it: every unit fails with
# "exception specification is incompatible". This makes a shadow of the toolkit: symlinks to every file,
# but a copy of nvcc (it finds its toolkit from its own path) and a patched math_functions.h. CUDA 12.8 also
# takes gcc 14 at most: NVCC_CCBIN=/usr/bin/g++-14 (sudo apt install g++-14).
#
#     scripts/cuda12_glibcfix.sh                     /usr/local/cuda-12.8 -> ~/.local/cuda-12.8-glibcfix
#     scripts/cuda12_glibcfix.sh /usr/local/cuda-12.6 ~/cuda126fix
#
# Then, in ~/.config/reclank/env (start.sh and the serve scripts source it):
#     export RECLANK_CUDA=$HOME/.local/cuda-12.8-glibcfix/bin/nvcc
#     export NVCC_CCBIN=/usr/bin/g++-14
set -eu
SRC=${1:-/usr/local/cuda-12.8}
SRC=$(realpath "$SRC")
VER=$(basename "$SRC" | sed 's/^cuda-//')
DST=${2:-$HOME/.local/cuda-$VER-glibcfix}
H=targets/x86_64-linux/include/crt/math_functions.h
[ -x "$SRC/bin/nvcc" ] || { echo "no nvcc in $SRC/bin" >&2; exit 1; }
[ -f "$SRC/$H" ] || { echo "no $H in $SRC" >&2; exit 1; }
PAT='^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +(rsqrtf?|sinpif?|cospif?)\((double|float) x\));'
n=$(grep -cE "$PAT" "$SRC/$H" || true)
if [ "$n" = "0" ]; then
    echo "$SRC/$H has no such declarations without noexcept: this toolkit needs no fix"
    exit 0
fi
[ -e "$DST" ] && { echo "$DST exists (remove it first)" >&2; exit 1; }
mkdir -p "$DST"
cp -rs "$SRC/." "$DST/"
for f in bin/nvcc bin/nvcc.profile; do
    rm "$DST/$f"
    cp "$SRC/$f" "$DST/$f"
done
rm "$DST/$H"
sed -E "s/$PAT/\\1 noexcept (true);/" "$SRC/$H" > "$DST/$H"
echo "$DST: $n declarations of $H made noexcept"
# a check: a unit that includes the math headers, with the newest g++ nvcc takes
CC=${NVCC_CCBIN:-}
if [ -z "$CC" ]; then
    for c in g++-14 g++-13 g++-12; do command -v $c > /dev/null && { CC=$(command -v $c); break; }; done
fi
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
printf '#include <cmath>\n__global__ void k(float *x) { x[0] = cospif(x[0]) + rsqrtf(x[1]); }\nint main() { return 0; }\n' > "$T/t.cu"
if "$DST/bin/nvcc" ${CC:+-ccbin "$CC"} -gencode arch=compute_61,code=sm_61 -Wno-deprecated-gpu-targets -c -o "$T/t.o" "$T/t.cu"; then
    echo "check: sm_61 builds with $DST/bin/nvcc${CC:+ and $CC}"
else
    echo "check: the build failed (a gcc newer than this CUDA takes? NVCC_CCBIN=/usr/bin/g++-14)" >&2
    exit 1
fi
