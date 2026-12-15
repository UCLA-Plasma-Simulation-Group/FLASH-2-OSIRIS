#!/usr/bin/env python3
"""Read FLASH plot files and checkpoints (HDF5), without yt.

    from flash_reader import FlashFile
    f = FlashFile("MagShockZ_hdf5_chk_0005")
    print(f.summary())
    line = f.lineout(["ne", "te", "bx"], start=(0, 0.07, 0), end=(0, 0.7, 0))
    cut  = f.slice(["ne", "vy"], plane="xy", at=0.0)

Every field stored in the file can be read by its FLASH name ("dens", "tele", "magx",
"cham", ...). These derived fields are also available, in Gaussian units and eV:

    rho            mass density [g/cm^3]
    ne, ni         electron and ion number density [cm^-3] (from dens, ye and sumy)
    zbar, abar     mean ion charge (ye/sumy) and mean ion mass in amu (1/sumy)
    te, ti         electron and ion temperature [eV]
    v1, v2, v3     velocity [cm/s]           (vx, vy, vz are the same thing)
    b1, b2, b3     magnetic field [Gauss]    (bx, by, bz are the same thing)

Components 1, 2, 3 are FLASH's own: x, y, z in Cartesian geometry, r, z, phi in 2D
cylindrical geometry, r, theta, phi in 1D spherical geometry.

Command line:  python flash_reader.py FILE [--lineout ... | --plot FIELD ...]
Needs numpy and h5py (matplotlib only for --plot).
"""
import argparse
import re

import h5py
import numpy as np

N_A = 6.02214076e23          # 1/mol
KB_EV = 8.617333262e-5       # eV/K

_ALIAS = {"vx": "v1", "vy": "v2", "vz": "v3", "bx": "b1", "by": "b2", "bz": "b3"}
_AXES = {"cartesian": "xyz", "cylindrical": "rzp", "spherical": "rtp", "polar": "rpz"}


def _text(x):
    return x.decode("ascii", "ignore").strip() if isinstance(x, bytes) else str(x).strip()


class FlashFile:
    """One FLASH HDF5 output file. Data are read from disk only when asked for."""

    def __init__(self, path):
        self.path = str(path)
        try:
            self.h5 = h5py.File(self.path, "r")
        except FileNotFoundError:
            raise ValueError(f"no such file: {self.path}") from None
        except OSError:
            raise ValueError(f"{self.path} is not an HDF5 file") from None
        if "bounding box" not in self.h5 or "unknown names" not in self.h5:
            raise ValueError(f"{path} is not a FLASH HDF5 plot file or checkpoint "
                             "(no 'bounding box' / 'unknown names' datasets)")
        self.params = self._table("runtime parameters")
        self.scalars = self._table("scalars")
        if "simulation parameters" in self.h5:                      # FLASH 2 files
            rec = self.h5["simulation parameters"][()]
            rec = rec[0] if getattr(rec, "shape", ()) else rec
            for n in rec.dtype.names:
                self.scalars.setdefault(n.lower().replace("number of steps", "nstep"), rec[n])
        self.fields = [_text(n) for n in self.h5["unknown names"][()].ravel()]
        self.time = float(self.scalars.get("time", np.nan))
        self.step = int(self.scalars.get("nstep", -1))
        self._setup_mesh()
        self._setup_units()

    # ---------------------------------------------------------------- file structure
    def _table(self, kind):
        out = {}
        for typ in ("integer", "real", "logical", "string"):
            name = f"{typ} {kind}"
            if name in self.h5:
                for key, val in self.h5[name][()]:
                    out[_text(key).lower()] = _text(val) if typ == "string" else val.item()
        return out

    def _setup_mesh(self):
        nb = [int(self.scalars.get(k, self.params.get(k, 1))) for k in ("nxb", "nyb", "nzb")]
        self.ndim = int(self.scalars.get("dimensionality", sum(n > 1 for n in nb)))
        d = self.ndim
        self.nb = np.array(nb[:d])                                  # cells per block
        geo = self.scalars.get("geometry", self.params.get("geometry", "cartesian"))
        self.geometry = geo.strip("'\" ").lower()
        if self.geometry not in _AXES:
            raise ValueError(f"unknown FLASH geometry '{self.geometry}'")
        self.axes = _AXES[self.geometry]
        box = np.asarray(self.h5["bounding box"][()], dtype=float)[:, :d, :]
        n = len(box)
        ntype = self.h5["node type"][()].ravel() if "node type" in self.h5 else np.ones(n)
        level = self.h5["refine level"][()].ravel() if "refine level" in self.h5 else np.ones(n)
        self.nblocks = n
        self.leaf = np.flatnonzero(ntype == 1)
        self.level = level.astype(int)
        lo, hi = box[self.leaf, :, 0], box[self.leaf, :, 1]
        self.lo, self.hi = lo.min(0), hi.max(0)                     # domain edges
        self.width = self.hi - self.lo
        # For each refinement level: blocks per axis, and a sorted block-position -> id table
        self._lev = {}
        for L in sorted(set(self.level[self.leaf]), reverse=True):
            sel = self.level[self.leaf] == L
            size = hi[sel] - lo[sel]
            if np.ptp(size, axis=0).max() > 1e-3 * size.min():
                raise ValueError("blocks of one refinement level differ in size: "
                                 "non-uniform (stretched) FLASH grids are not supported")
            nblk = np.rint(self.width / np.median(size, axis=0)).astype(np.int64)
            pos = np.rint((lo[sel] - self.lo) / self.width * nblk).astype(np.int64)
            key = np.ravel_multi_index(pos.T, nblk)
            order = np.argsort(key)
            self._lev[int(L)] = (nblk, key[order], self.leaf[sel][order])
        covered = (np.prod(hi - lo, axis=1)).sum() / np.prod(self.width)
        if abs(covered - 1) > 1e-3:
            raise ValueError(f"leaf blocks cover {covered:.4f} of the domain instead of 1: "
                             "the file is damaged or uses an unsupported mesh")

    def _setup_units(self):
        """Factor from the file's magnetic field to Gauss (same rule as yt)."""
        us = str(self.params.get("unitsystem", "cgs")).strip("'\" ").lower()
        factor = {"cgs": 1.0, "si": np.sqrt(4 * np.pi / 1e7), "none": np.sqrt(4 * np.pi)}
        if us not in factor:
            raise ValueError(f"unknown unitSystem '{us}' in {self.path}")
        self.unit_system, self.b_to_gauss = us, factor[us]

    def cell_size(self, level=None):
        """Cell size [cm] on a refinement level (default: the finest one in the file)."""
        L = max(self._lev) if level is None else level
        return self.width / (self._lev[L][0] * self.nb)

    # ---------------------------------------------------------------- fields
    def has(self, name):
        try:
            self._primitives(name)
            return True
        except KeyError:
            return False

    def available(self):
        """All names that can be passed to sample, lineout, slice and volume."""
        derived = "rho ne ni zbar abar te ti v1 v2 v3 b1 b2 b3".split()
        return self.fields + [d for d in derived if self.has(d) and d not in self.fields]

    def _primitives(self, name):
        """(stored fields needed, function that combines them) for a raw or derived field."""
        name = _ALIAS.get(name, name)
        if name in self.fields:
            return [name], lambda a: a
        temp = {"te": ("tele", "temp"), "ti": ("tion", "temp")}
        vel = {"v1": "velx", "v2": "vely", "v3": "velz"}
        mag = {"b1": "magx", "b2": "magy", "b3": "magz"}
        table = {
            "rho": (["dens"], lambda d: d),
            "ne": (["dens", "ye"], lambda d, y: N_A * d * y),
            "ni": (["dens", "sumy"], lambda d, s: N_A * d * s),
            "zbar": (["ye", "sumy"], lambda y, s: y / s),
            "abar": (["sumy"], lambda s: 1.0 / s)}
        if name in temp:
            for f in temp[name]:
                if f in self.fields:
                    return [f], lambda t: KB_EV * t
            need = [temp[name][0]]
        elif name in vel:
            need, fun = [vel[name]], lambda v: v
        elif name in mag:
            need, fun = [mag[name]], lambda b: b * self.b_to_gauss
        elif name in table:
            need, fun = table[name]
        else:
            raise KeyError(f"no field '{name}' in {self.path}; it has {' '.join(self.fields)}")
        missing = [f for f in need if f not in self.fields]
        if missing:
            raise KeyError(f"field '{name}' needs {missing}, which {self.path} does not "
                           f"contain (it has {' '.join(self.fields)})")
        return need, fun

    def _read_blocks(self, field, ids):
        """Blocks `ids` (sorted, unique) of a stored field, reading runs of nearby blocks."""
        data = self.h5[field]
        out = np.empty((len(ids),) + data.shape[1:])
        cuts = np.flatnonzero(np.diff(ids) > 8) + 1
        for part in np.split(np.arange(len(ids)), cuts):
            first, last = ids[part[0]], ids[part[-1]]
            out[part] = data[first:last + 1][ids[part] - first]
        return out

    def _locate(self, t):
        """Leaf block and level that contain each point; t in [0,1)^ndim is domain-relative."""
        block = np.full(len(t), -1, dtype=np.int64)
        lev = np.zeros(len(t), dtype=int)
        for L, (nblk, key, ids) in self._lev.items():               # finest level first
            todo = np.flatnonzero(block < 0)
            if not len(todo):
                break
            k = np.ravel_multi_index(np.floor(t[todo] * nblk).astype(np.int64).T, nblk)
            j = np.minimum(np.searchsorted(key, k), len(key) - 1)
            hit = key[j] == k
            block[todo[hit]], lev[todo[hit]] = ids[j[hit]], L
        return block, lev

    def _cell_values(self, names, t):
        """Value of the leaf cell that holds each point (piecewise constant)."""
        block, lev = self._locate(t)
        ncell = np.array([self._lev[L][0] * self.nb for L in range(max(self._lev) + 1)
                          if L in self._lev])
        row = {L: i for i, L in enumerate(sorted(self._lev))}
        n = ncell[[row[L] for L in lev]]
        idx = (np.floor(t * n).astype(np.int64)) % self.nb           # cell inside its block
        idx = np.concatenate([idx, np.zeros((len(t), 3 - self.ndim), int)], axis=1)
        ids, inv = np.unique(block, return_inverse=True)
        stored, out = {}, {}
        for name in names:
            need, fun = self._primitives(name)
            for f in need:
                if f not in stored:
                    stored[f] = self._read_blocks(f, ids)[inv, idx[:, 2], idx[:, 1], idx[:, 0]]
            out[name] = np.asarray(fun(*[stored[f] for f in need]), dtype=float)
        return out, lev, n

    def sample(self, names, points, method="linear"):
        """Fields at arbitrary points [cm], shape (npoints, ndim).

        method "linear" interpolates between cell centres (across refinement jumps the finer
        side is averaged first); "cell" returns the value of the cell that holds the point.
        Points must lie inside the domain. Within half a cell of the domain edge the value of
        the edge cell is used. Returns {name: array}.
        """
        one = isinstance(names, str)
        names = [names] if one else list(names)
        p = np.asarray(points, dtype=float).reshape(len(points), -1)[:, :self.ndim]
        t = (p - self.lo) / self.width
        if (t < -1e-6).any() or (t > 1 + 1e-6).any():
            bad = p[np.flatnonzero(((t < -1e-6) | (t > 1 + 1e-6)).any(1))[0]]
            raise ValueError(f"point {bad} cm is outside the FLASH domain "
                             f"{self.lo} .. {self.hi} cm")
        top = np.nextafter(1.0, 0.0)
        t = np.clip(t, 0.0, top)
        if method == "cell":
            out = self._cell_values(names, t)[0]
        elif method == "linear":
            _, lev = self._locate(t)
            n = np.array([self._lev[L][0] * self.nb for L in lev], dtype=float)
            s = t * n - 0.5
            i0 = np.floor(s)
            w = s - i0
            out = {k: np.zeros(len(t)) for k in names}
            for corner in np.ndindex(*(2,) * self.ndim):
                c = np.array(corner)
                weight = np.prod(np.where(c, w, 1 - w), axis=1)
                tc = (np.clip(i0 + c, 0, n - 1) + 0.5) / n          # neighbour cell centre
                val, lc, _ = self._cell_values(names, np.minimum(tc, top))
                fine = np.flatnonzero(lc > lev)                     # finer side: average it
                if len(fine):
                    acc = {k: 0.0 for k in names}
                    for sub in np.ndindex(*(2,) * self.ndim):
                        ts = tc[fine] + (np.array(sub) - 0.5) * 0.5 / n[fine]
                        v = self._cell_values(names, ts)[0]
                        for k in names:
                            acc[k] = acc[k] + v[k] / 2 ** self.ndim
                    for k in names:
                        val[k][fine] = acc[k]
                for k in names:
                    out[k] += weight * val[k]
        else:
            raise ValueError("method must be 'linear' or 'cell'")
        for k in names:
            if not np.isfinite(out[k]).all():
                raise ValueError(f"field '{k}' has NaN or infinite values in this region")
        return out[names[0]] if one else out

    def local_cell_size(self, points):
        """Smallest cell edge [cm] of the leaf cell that holds each point."""
        t = np.clip((np.asarray(points, float)[:, :self.ndim] - self.lo) / self.width,
                    0, np.nextafter(1.0, 0.0))
        _, lev = self._locate(t)
        size = {L: self.cell_size(L).min() for L in self._lev}
        return np.array([size[L] for L in lev])

    # ---------------------------------------------------------------- cuts
    def lineout(self, names, start, end, n=None, method="linear"):
        """Fields along a straight line. Adds 's', the distance from `start` in cm, and 'points'.

        n: number of points (default: two per finest cell crossed by the line).
        """
        a, b = (np.asarray(x, float).ravel()[:self.ndim] for x in (start, end))
        length = float(np.linalg.norm(b - a))
        if length == 0:
            raise ValueError("start and end of the lineout are the same point")
        if n is None:
            probe = a + np.linspace(0, 1, 2001)[:, None] * (b - a)
            n = int(np.ceil(2 * length / self.local_cell_size(probe).min())) + 1
        u = np.linspace(0, 1, n)
        pts = a + u[:, None] * (b - a)
        names = [names] if isinstance(names, str) else list(names)
        return {"s": u * length, "points": pts, **self.sample(names, pts, method)}

    def slice(self, names, plane="xy", at=0.0, bounds=None, spacing=None, method="linear"):
        """Fields on a plane, on a uniform grid.

        plane: the two axes of the cut, e.g. "xy", "yz", or "zr" for 2D cylindrical data.
               Arrays come back indexed [first axis, second axis].
        at: position along the third axis (3D data only).
        bounds: ((lo, hi), (lo, hi)) in cm for the two axes (default: the whole domain).
        spacing: grid spacing in cm (default: the finest cell size in the file).
        """
        i, j = (self.axes.index(c) for c in plane)
        if max(i, j) >= self.ndim or i == j:
            raise ValueError(f"plane '{plane}' does not exist in this {self.ndim}D "
                             f"{self.geometry} file (axes {self.axes[:self.ndim]})")
        dom = [(self.lo[k], self.hi[k]) for k in (i, j)]
        bounds = [tuple(b) if b is not None else dom[m]
                  for m, b in enumerate(bounds or (None, None))]
        fine = self.cell_size()
        grid = []
        for (lo, hi), k in zip(bounds, (i, j)):
            h = spacing or fine[k]
            grid.append(np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / h - 1e-6)) + 1)))
        g1, g2 = np.meshgrid(*grid, indexing="ij")
        pts = np.full((g1.size, self.ndim), float(at))
        pts[:, i], pts[:, j] = g1.ravel(), g2.ravel()
        names = [names] if isinstance(names, str) else list(names)
        val = self.sample(names, pts, method)
        return {plane[0]: grid[0], plane[1]: grid[1],
                **{k: v.reshape(g1.shape) for k, v in val.items()}}

    def volume(self, names, level=None, bounds=None):
        """Fields on a uniform grid of one refinement level, as [i, j, k] arrays of cell values.

        Returns the cell-centre coordinates (under the axis names) and the fields. Finer data
        are sampled, not averaged, so use the finest level unless memory is short.
        """
        h = self.cell_size(level)
        bounds = bounds or [(None, None)] * self.ndim
        axes = []
        for k, (lo, hi) in enumerate(bounds):
            x = self.lo[k] + (np.arange(round(self.width[k] / h[k])) + 0.5) * h[k]
            keep = (x >= (self.lo[k] if lo is None else lo)) & (x <= (self.hi[k] if hi is None
                                                                     else hi))
            axes.append(x[keep])
        mesh = np.meshgrid(*axes, indexing="ij")
        names = [names] if isinstance(names, str) else list(names)
        val = self.sample(names, np.stack([m.ravel() for m in mesh], 1), "cell")
        return {**{self.axes[k]: axes[k] for k in range(self.ndim)},
                **{k: v.reshape(mesh[0].shape) for k, v in val.items()}}

    # ---------------------------------------------------------------- information
    def summary(self):
        ax = self.axes
        lev = sorted(self._lev)
        lines = [f"{self.path}",
                 f"  time {self.time:.6g} s, step {self.step}",
                 f"  {self.ndim}D {self.geometry}, unitSystem {self.unit_system}"
                 f" (stored B x {self.b_to_gauss:.4g} = Gauss)",
                 f"  {self.nblocks} blocks ({len(self.leaf)} leaf) of "
                 f"{' x '.join(map(str, self.nb))} cells, refinement levels {lev[0]}..{lev[-1]}"]
        for k in range(self.ndim):
            lines.append(f"  {ax[k]}: {self.lo[k]:.6g} .. {self.hi[k]:.6g} cm, finest cell "
                         f"{self.cell_size()[k]:.4g} cm")
        derived = [d for d in self.available() if d not in self.fields]
        lines += [f"  stored fields:  {' '.join(self.fields)}",
                  f"  derived fields: {' '.join(derived)}"]
        return "\n".join(lines)

    def close(self):
        self.h5.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def point(text):
    """'0,0.07,0' -> array([0, 0.07, 0])"""
    return np.array([float(v) for v in text.split(",")])


def allow_negative_values(parser):
    """Let argparse accept values such as -0.4,0.3,0 (it takes them for options)."""
    parser._negative_number_matcher = re.compile(r"^-[\d.]")
    return parser


def main(argv=None):
    ap = allow_negative_values(argparse.ArgumentParser(
        description="Show what a FLASH file contains, extract a lineout, or plot a slice."))
    ap.add_argument("file")
    ap.add_argument("--fields", default="ne,te,ti,b1,b2,b3,v1,v2,v3",
                    help="comma-separated fields for --lineout")
    ap.add_argument("--lineout", nargs=2, type=point, metavar=("START", "END"),
                    help="two points in cm, e.g. 0,0.07,0 0,0.7,0; written as text to -o")
    ap.add_argument("--plot", metavar="FIELD", help="plot this field on a plane")
    ap.add_argument("--plane", help="axes of the plot (default xy, or zr for cylindrical data)")
    ap.add_argument("--at", type=float, default=0.0, help="position along the third axis [cm]")
    ap.add_argument("--linear", action="store_true", help="linear instead of log colour scale")
    ap.add_argument("-o", "--output", help="output file (text for --lineout, image for --plot)")
    a = ap.parse_args(argv)
    try:
        show(a)
    except (ValueError, KeyError) as err:
        raise SystemExit(f"error: {err.args[0]}")


def show(a):
    f = FlashFile(a.file)
    print(f.summary())
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plane = a.plane or ("zr" if f.geometry == "cylindrical" else "xy")
        cut = f.slice(a.plot, plane, a.at, method="cell")
        x, y, v = cut[plane[0]], cut[plane[1]], cut[a.plot]
        log = not a.linear and v.min() > 0
        fig, axis = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
        im = axis.pcolormesh(x, y, v.T, norm="log" if log else "linear", shading="nearest",
                             cmap="viridis", rasterized=True)
        if a.lineout:
            i, j = (f.axes.index(c) for c in plane)
            axis.plot(*zip(*[(p[i], p[j]) for p in a.lineout]), "r-o", ms=3, lw=1.2)
        axis.set(xlabel=f"{plane[0]} [cm]", ylabel=f"{plane[1]} [cm]", aspect="equal",
                 title=f"{a.plot}, t = {f.time:.4g} s")
        fig.colorbar(im, ax=axis)
        out = a.output or f"{a.plot}.png"
        fig.savefig(out, dpi=150)
        print(f"wrote {out}")
    elif a.lineout:
        names = a.fields.split(",")
        line = f.lineout(names, *a.lineout)
        out = a.output or "lineout.txt"
        np.savetxt(out, np.column_stack([line["s"]] + [line[k] for k in names]),
                   header="s[cm] " + " ".join(names), fmt="%.7e")
        print(f"wrote {out} ({len(line['s'])} points)")


if __name__ == "__main__":
    main()
