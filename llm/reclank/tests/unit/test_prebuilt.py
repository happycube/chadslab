"""The prebuilt libraries (backends/libs.py): a library of RECLANK_PREBUILT whose name has the key of these
sources is taken before any compiler is looked for; with another key, or RECLANK_PREBUILT off, the build
runs as before. No compiler runs here: the builds are replaced by stubs that fail."""
import pytest

from reclank.backends import libs
from reclank.backends.cpu import build as cbuild
from reclank.backends.cuda import build as gbuild


def _no_build(*a, **k):
    raise AssertionError("a build ran")


def test_cpu_prebuilt_taken(tmp_path, monkeypatch):
    monkeypatch.setenv("RECLANK_PREBUILT", str(tmp_path))
    monkeypatch.setattr(cbuild, "compiler", _no_build)
    lib = tmp_path / cbuild.prebuilt_name("avx512_vnni")
    lib.write_bytes(b"")
    assert cbuild.build("avx512_vnni") == lib
    # another tier: its own name, not this file
    assert cbuild.prebuilt_name("avx2") != lib.name
    with pytest.raises(AssertionError):
        cbuild.build("avx2")


def test_cuda_prebuilt_taken(tmp_path, monkeypatch):
    monkeypatch.setenv("RECLANK_PREBUILT", str(tmp_path))
    monkeypatch.delenv("RECLANK_GPU_CC", raising=False)
    monkeypatch.delenv("RECLANK_GPU_DLCM", raising=False)
    monkeypatch.setattr(gbuild, "pick_nvcc", _no_build)
    lib = tmp_path / gbuild.prebuilt_name(61)
    lib.write_bytes(b"")
    assert gbuild.build((61, "")) == lib
    assert lib.name.startswith("libreclank_cuda_sm61_src")
    # the PTX form is another library
    with pytest.raises(AssertionError):
        gbuild.build((61, ""), ptx=True)
    # off: the build runs
    monkeypatch.setenv("RECLANK_PREBUILT", "off")
    with pytest.raises(AssertionError):
        gbuild.build((61, ""))


def test_keys_without_paths(monkeypatch):
    """The key has no path of this machine: the same sources elsewhere give the same name."""
    seen = []
    real = libs.source_key

    def spy(paths, words):
        seen.append(list(words))
        return real(paths, words)
    monkeypatch.setattr(gbuild, "source_key", spy)
    monkeypatch.setattr(cbuild, "source_key", spy)
    gbuild.prebuilt_name(61)
    cbuild.prebuilt_name("avx2")
    for words in seen:
        assert not any(str(libs.ROOT) in w for w in words), words


def test_key_follows_sources(tmp_path, monkeypatch):
    a = tmp_path / "a.c"
    a.write_text("int x;")
    monkeypatch.setattr(libs, "BACKENDS", tmp_path)
    k1 = libs.source_key([a], ["-O3"])
    a.write_text("int y;")
    assert libs.source_key([a], ["-O3"]) != k1
    assert libs.source_key([a], ["-O2"]) != libs.source_key([a], ["-O3"])
