"""The CUDA library: the toolkit, the arch of the GPU, the flags, and the build.

The code is in csrc/ (REFACTOR_PLAN.md, section 4.3), in units (translation units, no relocatable
device code): each .cu of csrc/kernels (the kernels of one subject and their host entry points) and
runtime/rt.cu (the runtime files: the runner, the launches, the graphs, the copies, the API). Each
unit includes rc_all.cuh first: every interface (each kernel file's .cuh: its macros, types, device
functions and the declarations of its kernels, host functions and variables; runtime/head.cuh,
runtime/caps.cuh) in the order of the files. The headers shared with the CPU are in ../include.

- The units build in parallel, each to an object cached by a hash of its source, every header, the
  toolkit and the flags (lib_dir()/cuda_obj): a change of one kernel file builds its unit and the link
  (hy4.cu: 6 s), a change of a header every unit (86 s on 48 cores; the one unit of before: 187 s,
  and 10 min when its nvcc ran on the one CPU of the main thread: libs.wide_affinity).
- A __device__ variable has a copy in each unit: the host sets those it writes through RC_SYM and
  RC_TO_SYMBOL (runtime/head.cuh). A template kernel's code is in the unit of its definition: the
  forms another unit launches are explicit instantiations at the end of its .cu (--instances writes
  the missing ones; the link names them).
- RECLANK_CUDA_UNITY=1: the one translation unit reclank_cuda.cu (every interface, every kernel file,
  the runtime unit) as before.
- The arch: RECLANK_GPU_ARCH (86 or sm_86; a suffix "a" asks for the
  arch-specific target, sm_120a), else the compute capability of the GPU
  RECLANK_GPU_DEVICE (nvidia-smi).
- The toolkit: RECLANK_CUDA (auto, 12, 13, or the path of an nvcc), else
  NVCC when it builds the arch, else the newest toolkit that builds it
  (/usr/local/cuda-13*, /usr/local/cuda-12*, the PATH). CUDA 13 stops at
  sm_75; Pascal (sm_61) needs CUDA 12.
- The build gives the machine code of an explicit arch (-gencode
  code=sm_XY, not native; no PTX but for RECLANK_GPU_ARCH, see flags), and
  the name of the library has the arch and a hash of the objects (or of the
  sources, the toolkit, and the flags).
- The optimizer and ptxas of a unit in parallel (nvcc -split-compile, CUDA 11.8 on):
  RECLANK_CUDA_SPLIT threads (default 16 for the one unit, 4 for each of the units; 1: none).

- A prebuilt library of these sources (backends/libs.py: RECLANK_PREBUILT, else <tree>/prebuilt) is
  taken before any toolkit is looked for: a machine whose toolkit cannot build the arch runs a copy of
  the tree made on one that can (scripts/pack_reclank.sh).
- CUDA 12 on a newer system (toolchain): glibc 2.41 and later declares cospi, sinpi and rsqrt (and their
  float forms) noexcept, and CUDA 12.8's crt/math_functions.h does not, so every unit failed
  ("exception specification is incompatible"; Ubuntu 26.04, glibc 2.43): the build makes a shadow of
  the toolkit with that header fixed (lib_dir()/cuda_fix, as scripts/cuda12_glibcfix.sh) and runs its
  nvcc. And a g++ newer than the toolkit's crt/host_config.h takes (CUDA 12.8: gcc 14; Ubuntu 26.04:
  15) gives way to the newest g++-N it takes (-ccbin; sudo apt install g++-14), unless NVCC_CCBIN is
  set. RECLANK_CUDA_FIX=0: neither.

    python -m reclank.backends.cuda.build --explain      the toolkit and the arch
    python -m reclank.backends.cuda.build --build [ARCH] build it
    python -m reclank.backends.cuda.build --prebuilt DIR [ARCH]   build it and copy it into DIR as the
                                                         prebuilt library of these sources
    python -m reclank.backends.cuda.build --instances    write the missing explicit instantiations
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from reclank.backends.libs import (build_cpus, build_lib, copy_prebuilt, find_prebuilt, lib_dir, lib_ready,
                                    prebuilt_dirs, source_key, wide_affinity)

CSRC = Path(__file__).resolve().parent / "csrc"
INCLUDE = Path(__file__).resolve().parents[1] / "include"
UNITY = CSRC / "reclank_cuda.cu"
RT = CSRC / "runtime" / "rt.cu"
# The lowest arch of each toolkit (major version).
MIN_ARCH = {11: 35, 12: 50, 13: 75}


def nvcc_version(nvcc):
    """(major, minor) of an nvcc, or None."""
    try:
        out = subprocess.check_output([nvcc, "--version"], text=True)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"release (\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def toolkits():
    """The nvcc of each toolkit on the machine: [(path, (major, minor))],
    the newest first."""
    cands = []
    for p in ([os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc")] if os.environ.get("CUDA_HOME") else []) \
            + sorted(glob.glob("/usr/local/cuda-*/bin/nvcc"), reverse=True) \
            + [shutil.which("nvcc") or "", "/usr/local/cuda/bin/nvcc"]:
        if p and os.path.exists(p):
            real = os.path.realpath(p)
            if real not in [os.path.realpath(c) for c, _ in cands]:
                v = nvcc_version(p)
                if v:
                    cands.append((p, v))
    return sorted(cands, key=lambda c: c[1], reverse=True)


def device_arch(device=None):
    """The arch to build: RECLANK_GPU_ARCH, else the compute capability of
    the GPU (86 for 8.6). Return (number, suffix) or None."""
    a = os.environ.get("RECLANK_GPU_ARCH", "").lower().replace("sm_", "")
    if a:
        m = re.fullmatch(r"(\d+)([a-z]?)", a)
        if not m:
            raise ValueError("RECLANK_GPU_ARCH=%s: a number like 86 or 120a" % a)
        return int(m.group(1)), m.group(2)
    device = int(os.environ.get("RECLANK_GPU_DEVICE", "0") if device is None else device)
    # the CUDA index through CUDA_VISIBLE_DEVICES (a number, as nvidia-smi
    # counts with CUDA_DEVICE_ORDER=PCI_BUS_ID, or a GPU-... UUID): with
    # CUDA_VISIBLE_DEVICES=1 the process runs on GPU 1, and nvidia-smi -i 0
    # gave the arch of GPU 0 (the 3060 then ran the 1070's sm_61 build, and
    # its tensor-core kernels trapped)
    which = str(device)
    vis = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    if vis and device < len(vis):
        which = vis[device]
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader",
                                       "-i", which], text=True, stderr=subprocess.DEVNULL)
        major, minor = out.strip().split(".")
        return int(major) * 10 + int(minor), ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def builds(version, arch):
    return arch is None or arch >= MIN_ARCH.get(version[0], 0)


def pick_nvcc(arch):
    """The nvcc for the arch (see the module text)."""
    want = os.environ.get("RECLANK_CUDA", "auto").lower()
    tks = toolkits()
    if want not in ("", "auto"):
        if os.path.exists(want):
            return want, nvcc_version(want)
        for p, v in tks:
            if str(v[0]) == want:
                return p, v
        raise RuntimeError("RECLANK_CUDA=%s: no such toolkit (%s)" % (want, ", ".join(
            "%s %d.%d" % (p, *v) for p, v in tks)))
    env = os.environ.get("NVCC")
    if env and os.path.exists(env):
        v = nvcc_version(env)
        if v and builds(v, arch):
            return env, v
    for p, v in tks:
        if builds(v, arch):
            return p, v
    raise RuntimeError("no CUDA toolkit builds sm_%s (%s)" % (arch, ", ".join(
        "%s %d.%d" % (p, *v) for p, v in tks) or "none"))


def sources():
    return sorted(CSRC.rglob("*.cu")) + sorted(CSRC.rglob("*.cuh")) + sorted(INCLUDE.glob("*.h"))


def units():
    """The translation units: each .cu of csrc/kernels, and the runtime unit."""
    return sorted(CSRC.joinpath("kernels").rglob("*.cu")) + [RT]


def headers():
    """Every file a unit includes besides its own .cu (the runtime unit: the runtime files too)."""
    return sorted(CSRC.rglob("*.cuh")) + sorted(INCLUDE.glob("*.h"))


def unity():
    return os.environ.get("RECLANK_CUDA_UNITY", "0") == "1"


def flags(arch, suffix="", ptx=False, cc=None):
    # the machine code of the arch alone, not the compute_XY PTX that
    # -arch=sm_XY adds: the driver compiles that PTX at the load for each newer
    # GPU of the process, though this copy never runs there (the M4000's sm_52
    # copy beside the 3060: 98 s in rc_gpu_ex_open for each new library, then
    # from ~/.nv/ComputeCache). ptx (RECLANK_GPU_ARCH: an arch asked for, maybe
    # not the GPU's, MAXWELL_PLAN.md section 5) keeps it.
    if not arch:
        a = ["-arch=native"]
    elif ptx:
        a = ["-arch=sm_%d%s" % (arch, suffix)]
    else:
        a = ["-gencode", "arch=compute_%d%s,code=sm_%d%s" % (arch, suffix, arch, suffix)]
    out = ["-O3"] + a + ["-shared", "-Xcompiler", "-fPIC", "-Wno-deprecated-gpu-targets",
                         "-I", str(INCLUDE), "-I", str(CSRC)]
    # an older GPU on this one (caps.cu): the kernels of that GPU, so a
    # tensor-core kernel that runs anyway traps (port.cuh, RC_NO_SM80); cc
    # (an expert device's, devices.py RECLANK_EXPERT_CC) else RECLANK_GPU_CC,
    # and the library's caps no higher (RC_GPU_CC)
    cc = str(cc or os.environ.get("RECLANK_GPU_CC", ""))
    if cc.isdigit() and 0 < int(cc):
        out.append("-DRC_GPU_CC=%d" % int(cc))
    if cc.isdigit() and 0 < int(cc) < 80:
        out.append("-DRC_NO_SM80")
    # below 61 (Maxwell) the dp4a of port.cuh too: its scalar form, which
    # traps unless RECLANK_GPU_DP4A_EMU=1 (a wrong dispatch shows)
    if cc.isdigit() and 0 < int(cc) < 61:
        out.append("-DRC_NO_DP4A")
    # the source lines in the kernels (Nsight Compute's source view; a library
    # of its own: the flags are in its key)
    if os.environ.get("RECLANK_GPU_LINEINFO") == "1":
        out.append("-lineinfo")
    # Pascal (sm_6x) keeps the global loads in L2 only: -dlcm=ca caches them
    # in L1 too, as Volta and later do by default. The kernels that read x for
    # each row of weights then read it from L1 (the hot int4 experts of the 26B
    # on the GTX 1070, a warp a row: 187 -> 117 us). The flag handshake with
    # the CPU reads volatile (k_await): not cached. RECLANK_GPU_DLCM=0: off.
    if arch and arch < 70 and os.environ.get("RECLANK_GPU_DLCM", "1") != "0":
        out += ["-Xptxas", "-dlcm=ca"]
    return out


def split_flags(version, default=16):
    """-split-compile of the build (see the module text), or none."""
    env = os.environ.get("RECLANK_CUDA_SPLIT", "")
    # (a fixed default: the count is in the flags, so in the key of the library)
    n = int(env) if env.isdigit() else default
    return ["-split-compile=%d" % n] if n > 1 and tuple(version) >= (11, 8) else []


_PRE = {}       # (arch, suffix) -> the thread of prebuild that builds that library


def prebuild(archs):
    """Start the builds of the libraries of archs ((arch, suffix) each) in threads, now: beside the
    build of the CPU library (backends/cpu/cops.py) and each other. build() of one of them waits for
    its thread (no second nvcc of the same library)."""
    import threading
    for a in archs:
        if a is None or a in _PRE:
            continue

        def run(a=a):
            try:
                build(a)
            except Exception:       # (the build of the caller gives the error)
                pass
        t = _PRE[a] = threading.Thread(target=run, name="build-sm%s%s" % a, daemon=True)
        t.start()


def _arch_of(arch, ptx, cc):
    if arch is None:
        da = device_arch()
        arch, suffix = da if da else (None, "")
        ptx = bool(os.environ.get("RECLANK_GPU_ARCH"))
    else:
        arch, suffix = arch
    return arch, suffix, ptx


def _tag(arch, suffix, fl, cc):
    tag = ("sm%d%s" % (arch, suffix)) if arch else "native"
    if "-DRC_NO_SM80" in fl:
        tag += "_cc" + cc
    return tag


# (CUDA 12's declarations of the functions glibc 2.41 declares noexcept: scripts/cuda12_glibcfix.sh's pattern)
_NOEXCEPT = re.compile(r"^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (?:double|float) +(?:rsqrtf?|sinpif?|cospif?)"
                       r"\((?:double|float) x\));", re.M)


def _target_header(top, name):
    """The toolkit's header crt/name (targets/<the platform>/include), or None."""
    hs = sorted(glob.glob(str(top / "targets" / "*" / "include" / "crt" / name)))
    return Path(hs[0]) if hs else None


def _glibc_fixed(nvcc, version):
    """nvcc, or the nvcc of a shadow of its toolkit with crt/math_functions.h fixed when this glibc declares cospi,
    sinpi and rsqrt noexcept and the header does not (the module text): lib_dir()/cuda_fix/<toolkit>_<key>, every
    file a symlink to the toolkit's but bin/nvcc and bin/nvcc.profile (copies: nvcc finds its toolkit from its own
    path) and the header, made once."""
    if version[0] != 12:
        return nvcc
    top = Path(os.path.realpath(nvcc)).parents[1]
    h = _target_header(top, "math_functions.h")
    if h is None:
        return nvcc
    text = h.read_text(errors="replace")
    if not _NOEXCEPT.search(text):
        return nvcc
    libc = glob.glob("/usr/include/*/bits/mathcalls.h") + glob.glob("/usr/include/bits/mathcalls.h")
    if not any("cospi" in Path(f).read_text(errors="replace") for f in libc):
        return nvcc
    key = hashlib.sha256(str(top).encode() + b"|" + h.read_bytes()).hexdigest()[:12]
    dst = lib_dir() / "cuda_fix" / ("%s_%s" % (top.name, key))
    if (dst / ".done").exists():
        return str(dst / "bin" / "nvcc")
    tmp = dst.with_name("%s.%d.tmp" % (dst.name, os.getpid()))
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        subprocess.run(["cp", "-rs", str(top) + "/.", str(tmp) + "/"], check=True, capture_output=True)
        for f in ("bin/nvcc", "bin/nvcc.profile"):
            (tmp / f).unlink()
            shutil.copy2(top / f, tmp / f)
        rel = h.relative_to(top)
        (tmp / rel).unlink()
        (tmp / rel).write_text(_NOEXCEPT.sub(r"\1 noexcept (true);", text))
        (tmp / ".done").write_text("%s with %s fixed (backends/cuda/build.py _glibc_fixed)\n" % (top, rel))
        try:
            os.rename(tmp, dst)
        except OSError:         # (another process made it first)
            if not (dst / ".done").exists():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("the CUDA build: %s's crt/math_functions.h fixed for this glibc (noexcept cospi, sinpi, rsqrt): the "
          "toolkit's shadow %s" % (top, dst), file=sys.stderr, flush=True)
    return str(dst / "bin" / "nvcc")


def _host_cc(nvcc):
    """["-ccbin", g++-N] when the default g++ is newer than the toolkit's crt/host_config.h takes: the newest g++-N
    it takes, on the PATH; else [] (NVCC_CCBIN or a -ccbin of NVCC_PREPEND_FLAGS / NVCC_APPEND_FLAGS set: theirs)."""
    if os.environ.get("NVCC_CCBIN") or "-ccbin" in (os.environ.get("NVCC_PREPEND_FLAGS", "") +
                                                     os.environ.get("NVCC_APPEND_FLAGS", "")):
        return []
    h = _target_header(Path(os.path.realpath(nvcc)).parents[1], "host_config.h")
    m = re.search(r"__GNUC__ > (\d+)\s+#error -- unsupported GNU version", h.read_text(errors="replace")) if h else None
    if not m or not shutil.which("g++"):
        return []
    top = int(m.group(1))
    try:
        have = int(subprocess.check_output(["g++", "-dumpversion"], text=True).split(".")[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    if have <= top:
        return []
    for v in range(top, top - 6, -1):
        cxx = shutil.which("g++-%d" % v)
        if cxx:
            return ["-ccbin", cxx]
    print("the CUDA build: g++ %d is newer than %s takes (gcc %d at most): sudo apt install g++-%d, or NVCC_CCBIN" % (
        have, nvcc, top, top), file=sys.stderr, flush=True)
    return []


def toolchain(nvcc, version):
    """(nvcc, the host compiler's flags) of the build (the module text; RECLANK_CUDA_FIX=0: (nvcc, []))."""
    if os.environ.get("RECLANK_CUDA_FIX", "1") == "0":
        return nvcc, []
    nvcc = _glibc_fixed(nvcc, version)
    return nvcc, _host_cc(nvcc)


def build(arch=None, ptx=False, cc=None):
    """Build the library when needed; return its path. arch (arch, suffix) with ptx: its PTX too
    (the driver compiles it for a newer GPU); cc: as flags'."""
    cc = str(cc or os.environ.get("RECLANK_GPU_CC", ""))
    arch, suffix, ptx = _arch_of(arch, ptx, cc)
    if arch and prebuilt_dirs():
        pre = find_prebuilt(prebuilt_name(arch, suffix, ptx, cc))
        if pre is not None:
            return pre
    t = _PRE.get((arch, suffix))
    if t is not None:
        import threading
        if t is not threading.current_thread():
            t.join()
    nvcc, version = pick_nvcc(arch)
    nvcc, host = toolchain(nvcc, version)
    if unity():
        fl = flags(arch, suffix, ptx, cc) + split_flags(version) + host
        text = "".join(p.read_text() for p in sources())
        key = hashlib.sha256((text + "|%d.%d|" % version + nvcc + "|" + " ".join(fl))
                             .encode()).hexdigest()[:16]
        prefix = "libreclank_cuda_%s_unity_" % _tag(arch, suffix, fl, cc)
        lib = lib_dir() / (prefix + key + ".so")
        if lib_ready(lib):
            return lib
        return build_lib(lambda tmp: [nvcc] + fl + ["-o", str(tmp), str(UNITY)], lib, prefix, 8)
    fl = flags(arch, suffix, ptx, cc)
    objs = _objects(nvcc, version, fl, _tag(arch, suffix, fl, cc), host)
    key = hashlib.sha256("|".join(str(o) for o in objs).encode()).hexdigest()[:16]
    prefix = "libreclank_cuda_%s_" % _tag(arch, suffix, fl, cc)
    lib = lib_dir() / (prefix + key + ".so")
    if lib_ready(lib):
        return lib
    link = [f for f in fl if f not in ("-O3",)] + host + ["-Xlinker", "--no-undefined"]
    try:
        return build_lib(lambda tmp: [nvcc] + link + ["-o", str(tmp)] + [str(o) for o in objs], lib, prefix, 8)
    except RuntimeError as exc:
        miss = missing_instances(objs)
        if miss:
            raise RuntimeError("%s\nthe template kernels other units launch need explicit instantiations in "
                               "their unit:\n%s\n(python -m reclank.backends.cuda.build --instances writes "
                               "them)" % (exc, "\n".join("%s: %s" % (u.relative_to(CSRC), line)
                                                         for u, line in miss[:40]))) from None
        raise


def prebuilt_name(arch, suffix="", ptx=False, cc=""):
    """The file name of the prebuilt library of arch (backends/libs.py): its tag, and the key of the
    sources and of the flags without the include folders (the paths of this machine) and the toolkit."""
    cc = str(cc or "")
    fl = flags(arch, suffix, ptx, cc)
    words = [f for i, f in enumerate(fl) if f != "-I" and (i == 0 or fl[i - 1] != "-I")]
    return "libreclank_cuda_%s_src%s.so" % (_tag(arch, suffix, fl, cc), source_key(sources(), words))


def _objects(nvcc, version, fl, tag, host=()):
    """The object of each unit, built when its key is new (in parallel); their paths in units() order."""
    common = "".join(p.read_text() for p in headers()) + "|%d.%d|" % version + nvcc
    # (-Xfatbin -compress-all: the device code of each object compressed, as the one unit's link did: 9 MB,
    # 45 MB without)
    # (-static-global-template-stub=false: another unit launches a template kernel through its stub; nvcc
    # 12.8 has the option, 13 makes the stubs static by default; before 12.8 they are not, no option)
    stub = ["-static-global-template-stub=false"] if _nvcc_has(nvcc, "-static-global-template-stub") else []
    cfl = [f for f in fl if f != "-shared"] + list(host) + ["-c"] + stub + ["-Xfatbin", "-compress-all"] + \
        split_flags(version, 4)
    rt_text = "".join(p.read_text() for p in sorted((CSRC / "runtime").glob("*.cu")))
    odir = lib_dir() / "cuda_obj" / tag
    odir.mkdir(parents=True, exist_ok=True)
    jobs, objs = [], []
    for u in units():
        rel = str(u.relative_to(CSRC))
        text = rt_text if u == RT else u.read_text()
        key = hashlib.sha256((rel + "|" + text + "|" + common + "|" + " ".join(cfl)).encode()).hexdigest()[:16]
        o = odir / ("%s_%s.o" % (rel[:-3].replace("/", "_"), key))
        objs.append(o)
        if not lib_ready(o):
            jobs.append((u, o))

    def one(job):
        u, o = job
        tmp = o.with_name("%s.%d.tmp" % (o.name, os.getpid()))
        try:
            with wide_affinity():
                r = subprocess.run([nvcc] + cfl + ["-o", str(tmp), str(u)], capture_output=True, text=True,
                                   cwd=str(CSRC))
            if r.returncode != 0:
                return "%s:\n%s" % (u.relative_to(CSRC), r.stderr[-3000:])
            os.replace(tmp, o)
            return None
        finally:
            if tmp.exists():
                tmp.unlink()
    if jobs:
        # the longest units first (the source's size), so the last to start are short
        jobs.sort(key=lambda j: -j[0].stat().st_size)
        with ThreadPoolExecutor(max(1, min(len(jobs), len(build_cpus())))) as ex:
            errs = [e for e in ex.map(one, jobs) if e]
        if errs:
            raise RuntimeError("the build of the CUDA units failed:\n" + "\n".join(errs))
        _sweep_objects(odir)
    return objs


_HELP = {}


def _nvcc_has(nvcc, opt):
    """True when nvcc --help names the option opt."""
    if nvcc not in _HELP:
        _HELP[nvcc] = subprocess.run([nvcc, "--help"], capture_output=True, text=True).stdout
    return opt in _HELP[nvcc]


def _sweep_objects(odir, keep=4):
    """Keep the newest keep objects of each unit."""
    by = {}
    for p in odir.glob("*.o"):
        by.setdefault(p.name.rsplit("_", 1)[0], []).append(p)
    for ps in by.values():
        ps.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in ps[keep:]:
            try:
                p.unlink()
            except OSError:
                pass


def _syms(o, defined):
    out = subprocess.run(["nm", "-C", "--defined-only" if defined else "-u", str(o)], capture_output=True,
                         text=True).stdout
    return {ln.split(" ", 2)[-1] if defined else ln.strip().split(" ", 1)[-1] for ln in out.splitlines()
            if ln.strip()}


def missing_instances(objs):
    """The template kernels a unit uses and no unit defines: [(the unit of the definition, the line of
    an explicit instantiation)]."""
    defined, used = set(), set()
    for o in objs:
        defined |= _syms(o, True)
        used |= _syms(o, False)
    miss = sorted(s for s in used - defined if re.match(r"void k_\w+<.*>\(.*\)$", s))
    out = []
    owners = {}
    for s in miss:
        name = re.match(r"void (\w+)<", s).group(1)
        if name not in owners:
            pat = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\((?:[^()]|\([^()]*\))*\)\s*)?%s\s*\("
                             % name)
            owners[name] = next((u for u in units() if u != RT and pat.search(u.read_text())), None)
        if owners[name] is not None:
            out.append((owners[name], "template __global__ %s;" % s))
    return out


def write_instances():
    """Append the missing explicit instantiations to their units (after a build of the objects)."""
    arch, suffix, ptx = _arch_of(None, False, "")
    nvcc, version = pick_nvcc(arch)
    nvcc, host = toolchain(nvcc, version)
    fl = flags(arch, suffix, ptx, "")
    objs = _objects(nvcc, version, fl, _tag(arch, suffix, fl, ""), host)
    by = {}
    for u, line in missing_instances(objs):
        by.setdefault(u, []).append(line)
    for u, lines in by.items():
        text = u.read_text()
        head = "/* The forms of this unit's template kernels that other units launch (build.py --instances). */"
        if head not in text:
            text = text.rstrip("\n") + "\n\n" + head + "\n"
        u.write_text(text.rstrip("\n") + "\n" + "\n".join(lines) + "\n")
        print("%s: %d" % (u.relative_to(CSRC), len(lines)))
    return sum(len(v) for v in by.values())


def main(argv):
    if "--explain" in argv:
        da = device_arch()
        print("arch: %s" % ("sm_%d%s" % da if da else "native (no nvidia-smi)"))
        for p, v in toolkits():
            print("toolkit %d.%d %s%s" % (v[0], v[1], p, "" if builds(v, da and da[0]) else
                                          " (does not build this arch)"))
        nvcc, version = pick_nvcc(da and da[0])
        fixed, host = toolchain(nvcc, version)
        print("picked:", nvcc)
        if fixed != nvcc or host:
            print("built with: %s %s" % (fixed, " ".join(host)))
        return 0
    if "--instances" in argv:
        print("instantiations written:", write_instances())
        return 0
    if "--build" in argv or "--prebuilt" in argv:
        rest = [a for a in argv[1:] if not a.startswith("-")]
        out = None
        if "--prebuilt" in argv:
            i = argv.index("--prebuilt")
            if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
                print("--prebuilt DIR [ARCH]")
                return 2
            out = argv[i + 1]
            rest.remove(out)
        arch = None
        if rest:
            m = re.fullmatch(r"(?:sm_)?(\d+)([a-z]?)", rest[0])
            arch = (int(m.group(1)), m.group(2))
        if out is None:
            print(build(arch))
            return 0
        # (the build of this machine's toolkit, not a prebuilt one: RECLANK_PREBUILT off for it)
        os.environ["RECLANK_PREBUILT"] = "off"
        cc = os.environ.get("RECLANK_GPU_CC", "")
        a, suffix, ptx = _arch_of(arch, False, cc)
        if not a:
            print("--prebuilt: no arch (give one: --prebuilt DIR 61)")
            return 2
        print(copy_prebuilt(build((a, suffix), ptx, cc), out, prebuilt_name(a, suffix, ptx, cc)))
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
