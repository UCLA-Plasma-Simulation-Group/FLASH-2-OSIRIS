#!/usr/bin/env python3
"""Check that OSIRIS started with the plasma that flash2osiris.py wrote.

    python compare_init.py RUN_DIR [--plot]

Compares the first dump (t = 0) of the fields, charge densities, flow and thermal momenta
with flash_init_data/, and prints the rms difference relative to the peak of each quantity.
Densities, flows and temperatures carry particle noise; fields do not.
"""
import argparse
import glob
import json
import os

import h5py
import numpy as np


def osiris_grid(path):
    """(data indexed [x1, x2], axes in c/w_p) of an OSIRIS grid dump."""
    with h5py.File(path, "r") as f:
        name = next(k for k in f if isinstance(f[k], h5py.Dataset))
        d = f[name][()]
        lims = [f[f"AXIS/AXIS{i + 1}"][()] for i in range(d.ndim)]
        time = float(np.ravel(f.attrs["TIME"])[0])
        try:                                         # position of the value inside its cell
            off = np.ravel(f.attrs["OFFSET_X"]).astype(float)[:d.ndim]
        except KeyError:
            off = np.zeros(d.ndim)
    if len(off) < d.ndim:
        off = np.zeros(d.ndim)
    d = d.T
    ax = [lo + (np.arange(n) + o) * (hi - lo) / n for (lo, hi), n, o in zip(lims, d.shape, off)]
    return d, ax, time


def expected(run, name, ax):
    """A flash_init_data array at the positions ax (linear interpolation, edge values outside)."""
    with open(os.path.join(run, "flash_init_data", "meta.json")) as fh:
        meta = json.load(fh)
    a = np.load(os.path.join(run, "flash_init_data", name + ".npy")).astype(float)
    for d, x in enumerate(ax):
        g = meta["lo"][d] + meta["spacing"][d] * np.arange(meta["n"][d])
        a = np.apply_along_axis(lambda c: np.interp(x, g, c), d, a)
    return a


def compare(run):
    """[(quantity, file, peak, rms difference / peak, max difference / peak)] at t = 0."""
    with open(os.path.join(run, "flash_init_data", "meta.json")) as fh:
        species = json.load(fh)["species"]
    jobs = [(f"{c}{k}", f"MS/FLD/{c}{k}", 1) for c in "eb" for k in (1, 2, 3)]
    for s in species:
        jobs.append((f"n_{s}", f"MS/DENSITY/{s}/charge", -1 if s == "e" else 1))
        flow = "ue" if s == "e" else "ui"
        for k in (1, 2, 3):
            jobs.append((f"{flow}{k}", f"MS/UDIST/{s}/ufl{k}", 1))
            jobs.append((f"uth_{s}", f"MS/UDIST/{s}/uth{k}", 1))
    rows, data = [], {}
    for name, folder, sign in jobs:
        files = sorted(glob.glob(os.path.join(run, folder, "*.h5")))
        if not files:
            continue
        got, ax, time = osiris_grid(files[0])
        if time != 0:
            raise SystemExit(f"{files[0]} is at t = {time}, not 0")
        want = expected(run, name, ax)
        use = np.ones(got.shape, bool)
        if "UDIST" in folder:                        # only where the species is present
            s = folder.split("/")[2]
            n = expected(run, f"n_{s}", ax)
            use = n > 1e-3 * n.max()
        inner = tuple(slice(3, -3) for _ in got.shape)     # boundary cells hold half the charge
        diff = np.where(use, sign * got - want, 0)[inner]
        vec = name[:-1] if name[-1] in "123" and name[0] in "ebu" else None
        peak = np.abs(want[inner][use[inner]]).max()
        if vec:                                      # scale components by the whole vector
            peak = max(np.abs(expected(run, f"{vec}{k}", ax)).max() for k in (1, 2, 3))
        label = folder.replace("MS/", "").replace("DENSITY/", "").replace("UDIST/", "")
        rows.append((label, files[0], peak, np.sqrt(np.mean(diff ** 2)) / (peak or 1),
                     np.abs(diff).max() / (peak or 1)))
        data[label] = (ax, sign * got, want)
    return rows, data


def main():
    ap = argparse.ArgumentParser(description="Compare the OSIRIS t = 0 dump with FLASH.")
    ap.add_argument("run")
    ap.add_argument("--plot", action="store_true", help="write compare_init.png (1D runs)")
    a = ap.parse_args()
    rows, data = compare(a.run)
    if not rows:
        raise SystemExit(f"no t = 0 dumps under {a.run}/MS: run OSIRIS first")
    print(f"{'quantity':14s}{'peak':>12s}{'rms diff/peak':>15s}{'max diff/peak':>15s}")
    for label, _, peak, rms, mx in rows:
        print(f"{label:14s}{peak:12.4g}{rms:15.2e}{mx:15.2e}")
    if a.plot and len(next(iter(data.values()))[0]) == 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = 4
        fig, axes = plt.subplots(-(-len(data) // cols), cols, figsize=(16, 2.6 * len(data) / cols
                                 + 1), sharex=True, constrained_layout=True)
        for p, (label, (ax, got, want)) in zip(axes.flat, data.items()):
            p.plot(ax[0], got, lw=0.8, color="tab:orange", label="OSIRIS t = 0")
            p.plot(ax[0], want, lw=1.2, color="k", ls="--", label="FLASH")
            p.set_title(label, fontsize=9)
        for p in axes.flat[len(data):]:
            p.axis("off")
        axes.flat[0].legend(fontsize=8)
        fig.supxlabel("x1 [c/wp]")
        fig.savefig(os.path.join(a.run, "compare_init.png"), dpi=120)
        print(f"wrote {a.run}/compare_init.png")


if __name__ == "__main__":
    main()
