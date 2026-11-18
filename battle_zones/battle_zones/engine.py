"""Build / load the patched MAgent2 C++ engine.

The stock ``magent2`` wheel cannot change the HP-regeneration rate per grid cell,
so ``battle_zones`` ships a minimally patched copy of the MAgent2 0.3.4 engine
(see ``csrc/``; every change is tagged ``[battle_zones]``).  The patch adds one
config key, ``recover_map``: a float array of shape (height, width) holding the
HP-regeneration multiplier of every cell.

The shared library is compiled with ``g++`` the first time it is needed (about
10 seconds) and cached.  After loading, ``magent2.gridworld`` is pointed to the
patched library, so the whole stock Python API of ``magent2`` keeps working.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import shutil
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_HERE, "csrc")
_LIB_NAME = "libmagent_zones.so"
_LIB = None


def _sources():
    files = []
    for pattern in ("*.cc", "gridworld/*.cc", "utility/*.cc"):
        files += sorted(glob.glob(os.path.join(_CSRC, pattern)))
    return files


def _source_hash() -> str:
    h = hashlib.sha1()
    for pattern in ("*.cc", "*.h", "gridworld/*", "utility/*"):
        for f in sorted(glob.glob(os.path.join(_CSRC, pattern))):
            with open(f, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:12]


def _candidate_dirs():
    yield _HERE
    yield os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "battle_zones"
    )
    yield os.path.join("/tmp", "battle_zones")


def build(out_path: str, verbose: bool = False) -> str:
    """Compile the patched engine into ``out_path``."""
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("battle_zones needs a C++ compiler (g++) to build its engine")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + f".tmp{os.getpid()}"
    cmd = [
        cxx, "-O3", "-std=c++11", "-shared", "-fPIC", "-w",
        # keep every C++ symbol private so the stock libmagent.so (already
        # loaded by `import magent2`) can never interpose on our code
        "-fvisibility=hidden", "-Wl,-Bsymbolic",
        *_sources(), "-o", tmp,
    ]
    if verbose:
        print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=_CSRC)
    os.replace(tmp, out_path)
    with open(out_path + ".hash", "w") as fh:
        fh.write(_source_hash())
    return out_path


def library_path(build_if_missing: bool = True, verbose: bool = False) -> str:
    want = _source_hash()
    for d in _candidate_dirs():
        p = os.path.join(d, _LIB_NAME)
        try:
            with open(p + ".hash") as fh:
                if os.path.exists(p) and fh.read().strip() == want:
                    return p
        except OSError:
            pass
    if not build_if_missing:
        raise FileNotFoundError("patched MAgent engine not built")
    last_err = None
    for d in _candidate_dirs():
        try:
            if verbose:
                print(f"[battle_zones] compiling engine into {d} ...", file=sys.stderr)
            return build(os.path.join(d, _LIB_NAME), verbose=verbose)
        except (OSError, subprocess.CalledProcessError) as e:  # e.g. read-only dir
            last_err = e
    raise RuntimeError(f"could not build the battle_zones engine: {last_err}")


def load_engine(verbose: bool = False):
    """Load the patched engine and make ``magent2`` use it. Idempotent."""
    global _LIB
    if _LIB is not None:
        return _LIB
    import magent2.c_lib
    import magent2.gridworld

    lib = ctypes.CDLL(library_path(verbose=verbose))
    magent2.gridworld._LIB = lib
    magent2.c_lib._LIB = lib
    _LIB = lib
    return lib


def set_recover_map(gridworld, recover_map) -> None:
    """Upload a (height, width) float32 regeneration-multiplier map to a GridWorld."""
    import numpy as np

    lib = load_engine()
    buf = np.ascontiguousarray(recover_map, dtype=np.float32)
    lib.env_config_game(
        gridworld.game, b"recover_map", buf.ctypes.data_as(ctypes.c_void_p)
    )
