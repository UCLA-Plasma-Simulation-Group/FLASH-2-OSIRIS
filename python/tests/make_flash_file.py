"""Write small FLASH-format HDF5 files for the tests.

write_flash() builds a PARAMESH block tree (parents included, Morton order) and stores the
datasets that FLASH 4 writes. yt opens these files, which is how the reader is cross-checked.
"""
import h5py
import numpy as np


def _rows(table, width=80):
    """FLASH name/value tables: space-padded names, compound records."""
    out = {}
    for kind, d in table.items():
        vt = f"S{width}" if kind == "string" else {"integer": "<i4", "logical": "<i4",
                                                  "real": "<f8"}[kind]
        rec = np.empty(len(d), dtype=[("name", f"S{width}"), ("value", vt)])
        for i, (k, v) in enumerate(d.items()):
            rec[i] = (k.ljust(width).encode(), v.ljust(width).encode() if kind == "string" else v)
        out[kind] = rec
    return out


def write_flash(path, fields, lo, hi, nroot, nb, refine=None, lmax=1, geometry="cartesian",
                unitsystem="cgs", time=1.0e-9, dtype="f8"):
    """fields: {name: function(x1, x2, x3) -> array}, evaluated at cell centres.

    refine(lo, hi, level) -> bool says whether a block is split (up to level lmax).
    """
    lo, hi = np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
    d = len(lo)
    nroot, nb = np.atleast_1d(nroot), np.atleast_1d(nb)
    blocks = []                                # [level, integer position, parent, children]

    def add(level, pos, parent):
        me = len(blocks)
        blocks.append([level, np.array(pos), parent, []])
        size = (hi - lo) / (nroot * 2 ** (level - 1))
        blo = lo + size * pos
        if level < lmax and refine is not None and refine(blo, blo + size, level):
            for c in range(2 ** d):
                off = np.array([(c >> k) & 1 for k in range(d)])
                blocks[me][3].append(add(level + 1, 2 * np.array(pos) + off, me))
        return me

    for c in range(int(np.prod(nroot))):
        add(1, np.array(np.unravel_index(c, nroot[::-1])[::-1]), -1)
    n = len(blocks)
    nb3 = np.ones(3, int)
    nb3[:d] = nb
    bbox = np.zeros((n, 3, 2))
    bbox[:, d:, 1] = 1.0 if d < 3 else 0.0
    data = {k: np.zeros((n, nb3[2], nb3[1], nb3[0])) for k in fields}
    gid = np.full((n, 2 * d + 1 + 2 ** d), -1, dtype="i4")
    for b, (level, pos, parent, kids) in enumerate(blocks):
        size = (hi - lo) / (nroot * 2 ** (level - 1))
        bbox[b, :d, 0], bbox[b, :d, 1] = lo + size * pos, lo + size * (pos + 1)
        ax = [lo[k] + size[k] * (pos[k] + (np.arange(nb[k]) + 0.5) / nb[k]) for k in range(d)]
        ax += [np.array([0.0])] * (3 - d)
        z, y, x = np.meshgrid(ax[2], ax[1], ax[0], indexing="ij")
        for k, fun in fields.items():
            data[k][b] = fun(x, y, z)
        gid[b, 2 * d] = parent + 1 if parent >= 0 else -1
        if kids:
            gid[b, 2 * d + 1:] = np.array(kids) + 1
    with h5py.File(path, "w") as f:
        sc = {"integer": {"nxb": nb3[0], "nyb": nb3[1], "nzb": nb3[2], "dimensionality": d,
                          "globalnumblocks": n, "nstep": 100},
              "real": {"time": time, "dt": 1e-13},
              "string": {"geometry": geometry}, "logical": {"corners": 0}}
        rp = {"integer": {f"nblock{a}": int(nroot[k]) if k < d else 1
                          for k, a in enumerate("xyz")} | {"lrefine_min": 1, "lrefine_max": lmax},
              "real": {f"{a}{m}": float((lo if m == "min" else hi)[k]) if k < d
                       else (0.0 if m == "min" else 1.0)
                       for k, a in enumerate("xyz") for m in ("min", "max")},
              "string": {"geometry": geometry, "unitsystem": unitsystem, "basenm": "test_"},
              "logical": {"usehydro": 1}}
        for kind, rec in _rows(sc).items():
            f[f"{kind} scalars"] = rec
        for kind, rec in _rows(rp).items():
            f[f"{kind} runtime parameters"] = rec
        f["unknown names"] = np.array([[k.ljust(4).encode()] for k in fields], dtype="S4")
        f["bounding box"] = bbox
        f["coordinates"] = bbox.mean(2)
        f["block size"] = bbox[:, :, 1] - bbox[:, :, 0]
        f["node type"] = np.array([2 if b[3] else 1 for b in blocks], dtype="i4")
        f["refine level"] = np.array([b[0] for b in blocks], dtype="i4")
        f["gid"] = gid
        info = np.zeros(1, dtype=[("file format version", "<i4"), ("setup call", "S400")])
        info["file format version"] = 9
        f["sim info"] = info
        for k, v in data.items():
            f[k] = v.astype(dtype)
    return path
