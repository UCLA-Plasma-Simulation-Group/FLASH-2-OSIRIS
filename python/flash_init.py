"""Functions that OSIRIS calls to initialise a run from FLASH data.

flash2osiris.py copies this file into the run directory, next to flash_init_data/. The deck
names the functions: set_fields, and density_X, uth_X, ufl_X for every species X.
Put the run directory in PYTHONPATH. Needs only numpy.

The arrays in flash_init_data/ are in OSIRIS units, on the uniform grid that meta.json
describes, indexed [x1] or [x1, x2]. They are memory-mapped, so the MPI ranks of one node
share a single copy.
"""
import json
import os

import numpy as np

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flash_init_data")
with open(os.path.join(_DIR, "meta.json")) as _f:
    META = json.load(_f)
_LO, _H, _N = (META[k] for k in ("lo", "spacing", "n"))
_PERIOD = [h * (n - 1) if p else 0.0 for h, n, p in zip(_H, _N, META["periodic"])]
_arrays = {}


def _array(name):
    if name not in _arrays:
        _arrays[name] = np.load(os.path.join(_DIR, name + ".npy"), mmap_mode="r")
    return _arrays[name]


def interpolate(name, *x):
    """Linear interpolation of one array at the OSIRIS positions x1[, x2].

    Positions outside the grid (guard cells) take the edge value, or wrap if periodic.
    """
    a = _array(name)
    i, w = [], []
    for d, xd in enumerate(x):
        s = (np.asarray(xd, float) - _LO[d]) / _H[d]
        if _PERIOD[d]:
            s = np.mod(s, _N[d] - 1)
        s = np.clip(s, 0.0, _N[d] - 1)
        i0 = np.minimum(s.astype(np.int64), _N[d] - 2)
        i.append(i0)
        w.append(s - i0)
    if len(x) == 1:
        return a[i[0]] * (1 - w[0]) + a[i[0] + 1] * w[0]
    (i1, i2), (w1, w2) = i, w
    return ((a[i1, i2] * (1 - w2) + a[i1, i2 + 1] * w2) * (1 - w1)
            + (a[i1 + 1, i2] * (1 - w2) + a[i1 + 1, i2 + 1] * w2) * w1)


def set_fields(STATE):
    """E and B at t = 0. OSIRIS calls this once per component, with its staggered positions."""
    shape = STATE["data"].shape                        # reversed: (n2, n1)
    bnd = STATE["x_bnd"]
    x = [np.linspace(bnd[d, 0], bnd[d, 1], n) for d, n in enumerate(shape[::-1])]
    if len(x) == 2:
        x = np.meshgrid(*x, indexing="xy")
    STATE["data"] = np.asarray(interpolate(STATE["fld"], *x), dtype=np.float64)


def _density(name):
    def density(STATE):
        STATE["nx"] = np.array(_N)
        STATE["xmin"] = np.array(_LO, dtype=np.float64)
        STATE["xmax"] = np.array([lo + h * (n - 1) for lo, h, n in zip(_LO, _H, _N)])
        STATE["data"] = np.ascontiguousarray(_array(f"n_{name}").T, dtype=np.float64)
    return density


def _momentum(arrays):
    def momentum(STATE):
        x = STATE["x"]                                 # (number of particles, x dimensions)
        pos = [x[:, d] for d in range(x.shape[1])]
        u = np.empty((x.shape[0], 3))
        for k, name in enumerate(arrays):
            u[:, k] = u[:, 0] if k and name == arrays[0] else interpolate(name, *pos)
        STATE["u"] = u
    return momentum


for _s in META["species"]:
    globals()[f"density_{_s}"] = _density(_s)
    globals()[f"uth_{_s}"] = _momentum([f"uth_{_s}"] * 3)
    _flow = "ue" if _s == META["species"][0] else "ui"
    globals()[f"ufl_{_s}"] = _momentum([f"{_flow}{_k}" for _k in (1, 2, 3)])
