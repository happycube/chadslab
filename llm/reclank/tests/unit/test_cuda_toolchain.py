"""The CUDA build's toolchain (backends/cuda/build.py toolchain) on a fake CUDA 12 toolkit: the shadow with
crt/math_functions.h fixed when glibc declares cospi noexcept (its other files symlinks, nvcc a copy, made once), a
toolkit with the fix already none; -ccbin of the newest g++-N the toolkit's host_config.h takes when g++ is newer,
none when NVCC_CCBIN is set. No compiler runs."""
import glob
import os
from pathlib import Path

import pytest

from reclank.backends.cuda import build as B

DECL = ("extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x);\n"
        "extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  rsqrtf(float x);\n"
        "extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sin(double x);\n")
HOST = "#if __GNUC__ > 14\n\n#error -- unsupported GNU version! gcc versions later than 14 are not supported!\n#endif\n"


def toolkit(root, decl=DECL):
    top = root / "cuda-12.8"
    inc = top / "targets" / "x86_64-linux" / "include" / "crt"
    inc.mkdir(parents=True)
    (inc / "math_functions.h").write_text(decl)
    (inc / "host_config.h").write_text(HOST)
    (top / "bin").mkdir()
    (top / "bin" / "nvcc").write_text("#!/bin/sh\n")
    (top / "bin" / "nvcc.profile").write_text("TOP = $(_HERE_)/..\n")
    (top / "version.json").write_text("{}")
    return top


glibc_cospi = any("cospi" in Path(f).read_text(errors="replace")
                  for f in glob.glob("/usr/include/*/bits/mathcalls.h") + glob.glob("/usr/include/bits/mathcalls.h"))


@pytest.mark.skipif(not glibc_cospi, reason="this glibc does not declare cospi")
def test_shadow_fixes_the_header(tmp_path, monkeypatch):
    monkeypatch.setenv("RECLANK_LIBS_DIR", str(tmp_path / "libs"))
    top = toolkit(tmp_path)
    nvcc = B._glibc_fixed(str(top / "bin" / "nvcc"), (12, 8))
    shadow = Path(nvcc).parents[1]
    assert shadow != top and (shadow / ".done").exists()
    h = (shadow / "targets" / "x86_64-linux" / "include" / "crt" / "math_functions.h").read_text()
    assert "cospi(double x) noexcept (true);" in h and "rsqrtf(float x) noexcept (true);" in h
    assert "sin(double x);" in h                    # (the others as they were)
    assert not os.path.islink(nvcc) and os.path.islink(shadow / "version.json")
    assert B._glibc_fixed(str(top / "bin" / "nvcc"), (12, 8)) == nvcc      # (made once)
    # the toolkit untouched; CUDA 13 and a fixed header: no shadow
    assert "noexcept" not in (top / "targets" / "x86_64-linux" / "include" / "crt" / "math_functions.h").read_text()
    assert B._glibc_fixed(str(top / "bin" / "nvcc"), (13, 0)) == str(top / "bin" / "nvcc")
    fixed = toolkit(tmp_path / "b", DECL.replace("x);", "x) noexcept (true);"))
    assert B._glibc_fixed(str(fixed / "bin" / "nvcc"), (12, 8)) == str(fixed / "bin" / "nvcc")


def test_host_compiler(tmp_path, monkeypatch):
    top = toolkit(tmp_path)
    nvcc = str(top / "bin" / "nvcc")
    have = {"g++": "/usr/bin/g++", "g++-13": "/usr/bin/g++-13", "g++-14": "/usr/bin/g++-14"}
    monkeypatch.setattr(B.shutil, "which", lambda n: have.get(n))
    monkeypatch.delenv("NVCC_CCBIN", raising=False)
    monkeypatch.delenv("NVCC_PREPEND_FLAGS", raising=False)
    monkeypatch.delenv("NVCC_APPEND_FLAGS", raising=False)
    monkeypatch.setattr(B.subprocess, "check_output", lambda *a, **k: "15\n")
    assert B._host_cc(nvcc) == ["-ccbin", "/usr/bin/g++-14"]
    monkeypatch.setattr(B.subprocess, "check_output", lambda *a, **k: "14\n")
    assert B._host_cc(nvcc) == []
    monkeypatch.setattr(B.subprocess, "check_output", lambda *a, **k: "15\n")
    monkeypatch.setenv("NVCC_CCBIN", "/usr/bin/g++-13")
    assert B._host_cc(nvcc) == []
    monkeypatch.setenv("RECLANK_CUDA_FIX", "0")
    assert B.toolchain(nvcc, (12, 8)) == (nvcc, [])
