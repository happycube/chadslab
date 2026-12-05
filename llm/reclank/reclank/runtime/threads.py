"""The threads of the process and its memory policy, before NumPy and
OpenMP make their threads: setup() runs once, at the import of reclank
(reclank/__init__.py). It only sets defaults: a variable that is set wins.
"""
import os as _os


def _default_threads():
    """Return a default OpenMP thread count for this machine.

    Use one thread for each physical core. A memory-bound kernel gives a small
    return from a second thread on the same core. The count follows the CPUs
    that the process may use. Thus a container limit is respected.
    """
    try:
        allowed = len(_os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = _os.cpu_count() or 1
    cores = 0
    try:
        pairs = set()
        pid = cid = None
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("physical id"):
                    pid = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    cid = line.split(":", 1)[1].strip()
                elif not line.strip() and pid is not None and cid is not None:
                    pairs.add((pid, cid))
                    pid = cid = None
        cores = len(pairs)
    except OSError:
        pass
    if cores:
        return min(allowed, cores)
    return allowed


def team_threads():
    """The team of a CPU program that sets its own (program header word 3):
    the CPUs of the taskset (cops.place_cpus; OMP_PROC_BIND binds the main
    thread to one of them, and OMP_NUM_THREADS is 1 beside a GPU)."""
    from reclank.backends.cpu import cops
    return len(cops.place_cpus()) or len(_os.sched_getaffinity(0))


def task_threads():
    """The team of the CPU's part of a GPU run (the cold experts of a step): half the CPUs of the
    process on a machine of two or more NUMA nodes (the 2-socket Xeon: 22 of 47 gave the CPU part
    of a Nemotron layer 0.38 ms, 44 0.56), else all but one. The CPUs of the process (its taskset, as
    OpenMP's places have them), not of the calling thread: the runtime binds the main thread to one
    CPU."""
    try:
        from reclank.runtime.moe_parts import allowed
        n = len(allowed())
    except Exception:
        n = len(_os.sched_getaffinity(0))
    try:
        from reclank.runtime import numa
        many = numa.enabled()
    except Exception:
        many = False
    return max(1, n // 2 if many else n - 1)


def _no_numa_balancing():
    """numa.no_numa_balancing before NumPy and OpenMP make their threads (a
    thread takes the memory policy of the thread that makes it)."""
    import ctypes
    import glob
    import platform
    if _os.environ.get("RECLANK_NUMA_BALANCE") == "1" or _os.environ.get("RECLANK_NUMA") == "0":
        return
    if platform.machine() != "x86_64" or len(glob.glob("/sys/devices/system/node/node[0-9]*")) < 2:
        return
    try:
        ctypes.CDLL(None, use_errno=True).syscall(238, 4, None, ctypes.c_ulong(0))  # MPOL_LOCAL
    except (AttributeError, OSError):
        pass


def setup():
    """The defaults of the thread counts, the binding of the OpenMP threads,
    the CPUs of the start, and the NUMA policy."""
    # A long prompt spends a large part of its time in the attention matrix
    # products. One BLAS thread is too few for them. Many threads fight the OpenMP
    # threads of the int4 kernel. A small count is the compromise: it gives the
    # prompt about 7 per cent and leaves the decode unchanged. Set the values
    # before NumPy loads. OMP_NUM_THREADS follows the physical core count. Set it
    # yourself to override the value, for example OMP_NUM_THREADS=6 on a small
    # machine.
    _os.environ.setdefault("OPENBLAS_NUM_THREADS", str(min(8, _default_threads())))
    _os.environ.setdefault("OMP_NUM_THREADS", str(_default_threads()))
    # Keep each OpenMP thread on one core. The threads then keep their caches and
    # the pages that they read, and the OS does not move them. The runner of the
    # parts (reclank/models/gemma4/parts.py) needs it: on jackal, a step of the 26B in 2 parts
    # takes 45.5 ms with it and 52.1 ms without it. A step of one program changes
    # by less than the noise. Set the variables yourself to override the values.
    _os.environ.setdefault("OMP_PLACES", "cores")
    _os.environ.setdefault("OMP_PROC_BIND", "close")
    # The CPUs of the process before any thread is pinned (the main thread is
    # pinned later): the GPU library takes the CPU of its copy workers from them
    # (gpu.cu gg_worker_bind: the last of the node of the GPU, outside the teams).
    try:
        _os.environ.setdefault("RECLANK_START_CPUS",
                               ",".join(str(c) for c in sorted(_os.sched_getaffinity(0))))
    except (AttributeError, OSError):
        pass
    _no_numa_balancing()
