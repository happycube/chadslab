"""The cache of the built libraries (the CPU tiers and the CUDA archs).

The libraries go to ~/.cache/reclank/libs/<machine>/ (RECLANK_LIBS_DIR sets
another directory), out of the source tree: the tree can be on a network
mount, where a build is slow and two machines could share a stale library.
The name of a library has a hash of its sources, flags, and compiler, so a
change of any of them makes a new file.

A prebuilt library (built on another machine for the same files: a copy of
the tree for a machine whose compilers cannot build it) is found before any
build: RECLANK_PREBUILT names its folders (":" between them; 0 or off: none),
else <tree>/prebuilt when it exists. Its name has a hash of the sources and of
the flags that choose the code alone (no compiler, no paths of the machine),
so a change of the sources stops it from matching, and the build runs as
before. python -m reclank.backends.cuda.build --prebuilt DIR [ARCH] (and the
CPU's --prebuilt DIR [TIER]) writes one; scripts/pack_reclank.sh makes the
copy of the tree with them.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

# the tree: the folder of reclank/, server/ and start.sh
ROOT = Path(__file__).resolve().parents[2]
# the folder of the C and CUDA sources (cpu/csrc, cuda/csrc, include): the names in the keys
BACKENDS = Path(__file__).resolve().parent


def prebuilt_dirs():
    """The folders of the prebuilt libraries (see the module text)."""
    v = os.environ.get("RECLANK_PREBUILT")
    if v is not None:
        if v.strip().lower() in ("", "0", "off", "none"):
            return []
        return [Path(p).expanduser() for p in v.split(os.pathsep) if p]
    d = ROOT / "prebuilt"
    return [d] if d.is_dir() else []


def source_key(paths, words):
    """The key of a prebuilt library: the names (from backends/) and texts of its sources and the words
    that choose its code (the tier or the arch, the defines)."""
    h = hashlib.sha256()
    for p in paths:
        h.update(str(Path(p).resolve().relative_to(BACKENDS)).encode() + b"\0" + Path(p).read_bytes() + b"\0")
    h.update("\0".join(words).encode())
    return h.hexdigest()[:16]


def find_prebuilt(name):
    """The prebuilt library of that file name, or None."""
    for d in prebuilt_dirs():
        p = d / name
        if p.is_file():
            return p
    return None


def copy_prebuilt(lib, out_dir, name):
    """Copy the built library lib into out_dir as name (the packer's step); return the path."""
    import shutil
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dst = out / name
    shutil.copyfile(lib, dst)
    return dst


def lib_dir():
    d = os.environ.get("RECLANK_LIBS_DIR")
    return Path(d) if d else Path.home() / ".cache" / "reclank" / "libs" / platform.machine()


def lib_ready(lib):
    """lib exists: mark it used now (its mtime orders the sweep). Return True
    when it exists."""
    try:
        os.utime(lib)
        return True
    except OSError:
        return False


def sweep_libs(lib, prefix, keep):
    """Keep the newest keep libraries of the prefix next to lib
    (RECLANK_LIBS_KEEP, else keep; lib always stays), and remove the
    temporary files of more than an hour. A process that loaded a removed
    library keeps its mapping."""
    keep = int(os.environ.get("RECLANK_LIBS_KEEP", keep))
    try:
        libs = sorted((p for p in lib.parent.glob(prefix + "*.so")
                       if p.name[len(prefix):-3].isalnum() and len(p.name) == len(lib.name)),
                      key=lambda p: p.stat().st_mtime, reverse=True)
        for p in libs[keep:]:
            if p != lib:
                p.unlink()
                src = p.with_suffix(".c")
                if src.exists():
                    src.unlink()
        now = time.time()
        for p in lib.parent.glob("*.tmp"):
            if now - p.stat().st_mtime > 3600:
                p.unlink()
    except OSError:
        pass


def build_cpus():
    """The CPUs a compiler may use: those of the process when it started (the taskset). Once the CPU
    library is loaded, OMP_PROC_BIND has bound the main thread to one CPU (cops.place_cpus has the set
    from before), and a compiler that thread starts inherits that one CPU: the CUDA library then built
    in 10 min in place of 3 (nvcc -split-compile on one core)."""
    cops = sys.modules.get("reclank.backends.cpu.cops")
    if cops is not None and getattr(cops, "_lib", None) is not None:
        try:
            cpus = cops.place_cpus()
            if cpus:
                return cpus
        except Exception:
            pass
    return os.sched_getaffinity(0)


@contextlib.contextmanager
def wide_affinity():
    """The calling thread on build_cpus() while it starts compilers (a child takes the mask of the
    thread that starts it), then back on its own CPUs."""
    old = os.sched_getaffinity(0)
    want = build_cpus()
    if want != old:
        os.sched_setaffinity(0, want)
    try:
        yield
    finally:
        if want != old:
            os.sched_setaffinity(0, old)


def build_lib(cmd_of, lib, prefix, keep):
    """Build lib with the command cmd_of(tmp) and return it. The temporary
    file has the pid in its name, so two processes that build the same lib
    do not write one file; the rename is atomic. Then sweep_libs."""
    lib.parent.mkdir(parents=True, exist_ok=True)
    tmp = lib.with_name("%s.%d.tmp" % (lib.name, os.getpid()))
    try:
        with wide_affinity():
            r = subprocess.run(cmd_of(tmp), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("the build of %s failed:\n%s" % (lib.name, r.stderr[-4000:]))
        os.replace(tmp, lib)
    finally:
        if tmp.exists():
            tmp.unlink()
    sweep_libs(lib, prefix, keep)
    return lib
