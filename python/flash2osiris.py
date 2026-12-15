#!/usr/bin/env python3
"""Turn a FLASH output file into an OSIRIS run directory (1D lineout or 2D slice).

    python flash2osiris.py MagShockZ_hdf5_chk_0005 -o run1d \\
        --line 0,0.1,0 0,0.7,0 --n0 5e18 --rqm-factor 100 \\
        --species al,abar=:27.5 --species si,abar=27.5:

The run directory gets os-stdin (the deck), flash_init.py and flash_init_data/ (the profiles,
in OSIRIS units) and conversion_report.txt. docs/user_guide.md explains every option,
the normalisation and the limits. From Python, call convert() with the same options.
"""
import argparse
import json
import os
import shutil
import textwrap
from dataclasses import dataclass, field

import numpy as np

from flash_reader import FlashFile, allow_negative_values, point

C = 2.99792458e10            # cm/s
QE = 4.80320471e-10          # statC
ME = 9.1093837015e-28        # g
MEC2 = 510998.95             # eV
AMU = 1822.888486            # atomic mass unit / electron mass

# Limits of the function parser (os-fparser.f90): characters, and pieces of a fit (3 constants
# each) in the development branch and in the open-source release (a858fe1, 2024).
PARSER = {"dev": (2048, 48), "open": (1024, 21)}
MAX_KNOTS = 100              # p_num_x_max in os-psource-std.f03


# =========================================================================================
# Input
# =========================================================================================
@dataclass
class Species:
    """One OSIRIS ion species and the part of the FLASH plasma that it stands for.

    field: FLASH mass-fraction variable (e.g. "cham"); needs A
    abar, zbar: (low, high) windows on the mean ion mass [amu] and the mean charge
    A, Z: ion mass [amu] and charge; by default they come from the FLASH data
    """
    name: str
    field: str = None
    A: float = None
    Z: float = None
    abar: tuple = None
    zbar: tuple = None

    @classmethod
    def parse(cls, text):
        """'al,field=cham,A=26.98' or 'al,abar=:27.5,zbar=5:9'"""
        name, *opts = [t.strip() for t in text.split(",")]
        kw = {}
        for o in opts:
            key, _, val = o.partition("=")
            if key in ("abar", "zbar"):
                lo, sep, hi = val.partition(":")
                if not sep:
                    raise ValueError(f"'{o}': give a window as low:high, e.g. abar=:27.5")
                kw[key] = (float(lo or "-inf"), float(hi or "inf"))
            elif key in ("A", "Z"):
                kw[key] = float(val)
            elif key == "field":
                kw[key] = val
            else:
                raise ValueError(f"unknown species option '{o}' (field, A, Z, abar, zbar)")
        return cls(name, **kw)


@dataclass
class Report:
    """Everything the user should know; printed, written to a file, and put in the deck."""
    lines: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def add(self, text=""):
        self.lines.append(text)

    def warn(self, text):
        self.warnings.append(text)

    def text(self):
        out = list(self.lines)
        if self.warnings:
            out += ["", "WARNINGS"]
            for w in self.warnings:
                out += textwrap.wrap(w, 92, initial_indent="  * ", subsequent_indent="    ")
        return "\n".join(out)


# =========================================================================================
# Geometry: where the OSIRIS axes lie in the FLASH domain
# =========================================================================================
class Frame:
    """Maps OSIRIS positions to FLASH points and FLASH vectors to OSIRIS components.

    Vectors are rotated in the local right-handed triad of the FLASH geometry. FLASH orders
    2D cylindrical components (r, z, phi), which is left-handed, so they are reordered to
    (r, phi, z) first.
    """

    def __init__(self, f, line=None, plane=None, at=0.0, x1=None, x2=None, slab=False):
        self.flash = f
        cyl = f.geometry == "cylindrical"
        if f.geometry == "spherical" and f.ndim > 1 or f.geometry == "polar" or (
                cyl and f.ndim == 3):
            raise ValueError(f"{f.ndim}D {f.geometry} FLASH data are not supported")
        self.order = (0, 2, 1) if cyl else (0, 1, 2)      # FLASH component of each triad axis
        self.coordinates = "cartesian"
        unit = {c: np.eye(3)[self.order.index(k)] for k, c in enumerate(f.axes)}
        if line is not None:
            a, b = (np.asarray(p, float).ravel()[:f.ndim] for p in line)
            if len(a) < f.ndim or len(b) < f.ndim:
                raise ValueError(f"points need {f.ndim} coordinates for this file")
            self.length = [float(np.linalg.norm(b - a))]
            if not self.length[0]:
                raise ValueError("start and end of the line are the same point")
            d = np.zeros(3)
            d[:f.ndim] = (b - a) / self.length[0]
            e1 = d[list(self.order)]
            ref = unit["p"] if cyl else np.eye(3)[2]       # x3 is phi, or z where possible
            if abs(e1 @ ref) > 0.999999:
                e2 = np.eye(3)[0]
            else:
                e2 = np.cross(ref, e1)
                e2 /= np.linalg.norm(e2)
            self.origin_cm, self.start = [0.0], a
            self._dir = [d[:f.ndim]]
            self.what = f"line from {_pt(a)} to {_pt(b)} cm"
        else:
            if f.ndim < 2:
                raise ValueError("a 2D run needs 2D or 3D FLASH data; use --line")
            plane = plane or ("zr" if cyl else "xy")
            i, j = (f.axes.index(c) for c in plane)
            if i == j or max(i, j) >= f.ndim:
                raise ValueError(f"plane '{plane}' does not exist in this file")
            rng = [x1 or (f.lo[i], f.hi[i]), x2 or (f.lo[j], f.hi[j])]
            if cyl and not slab:
                if plane != "zr":
                    raise ValueError("OSIRIS cylindrical runs have x1 = z, x2 = r: use plane zr")
                if rng[1][0] != 0:
                    raise ValueError("OSIRIS cylindrical runs must start at r = 0")
                self.coordinates = "cylindrical"
            self.length = [hi - lo for lo, hi in rng]
            if min(self.length) <= 0:
                raise ValueError("the box is empty: give ranges as low high")
            self.origin_cm = [lo for lo, _ in rng]
            e1, e2 = unit[plane[0]], unit[plane[1]]
            self.start = np.zeros(f.ndim)
            if f.ndim == 3:
                self.start[3 - i - j] = at
            self._dir = [np.eye(f.ndim)[i], np.eye(f.ndim)[j]]
            self.what = (f"plane {plane}" + (f" at {f.axes[3 - i - j]} = {at:g} cm"
                         if f.ndim == 3 else "")
                         + f", {plane[0]} = {rng[0][0]:g} .. {rng[0][1]:g} cm"
                         + f", {plane[1]} = {rng[1][0]:g} .. {rng[1][1]:g} cm")
        self.R = np.array([e1, e2, np.cross(e1, e2)])
        self.ndim = len(self.length)

    def points(self, *x):
        """FLASH points [cm] for OSIRIS-axis positions [cm]."""
        return self.start + sum(xd.ravel()[:, None] * d for xd, d in zip(x, self._dir))

    def rotate(self, v1, v2, v3):
        """FLASH components 1, 2, 3 -> OSIRIS components 1, 2, 3."""
        v = (v1, v2, v3)
        return [sum(self.R[m, k] * v[self.order[k]] for k in range(3)) for m in range(3)]

    def axis_text(self):
        names = [self.flash.axes[k] for k in self.order]
        out = []
        for m in range(3):
            t = " ".join(f"{self.R[m, k]:+.3g} {names[k]}" for k in range(3)
                         if abs(self.R[m, k]) > 1e-9)
            out.append(f"x{m + 1} = {t}".replace("+1 ", "+").replace("-1 ", "-"))
        return ", ".join(out).replace("p", "phi")


def _pt(p):
    return "(" + ", ".join(f"{v:g}" for v in p) + ")"


# =========================================================================================
# FLASH plasma -> OSIRIS units
# =========================================================================================
def split_species(sp, ne, zbar, abar, frac, trace, rep):
    """Share the electrons of every point among the species.

    Returns charge densities Z_s n_s that add up to ne, and sets sp.A and sp.Z. FLASH stores
    one mean charge per cell, so in a mixed cell the electrons are shared in proportion to
    n_s Z_s, with Z_s taken from the cells where the species is (nearly) pure. Where a species
    holds less than `trace` of the charge it is dropped in favour of the others, so that OSIRIS
    does not load particles of negligible weight.
    """
    ni = ne / np.maximum(zbar, 1e-30)
    member = []
    for s in sp:
        w = np.ones_like(ne)
        if s.field:
            w = np.clip(frac[s.field], 0, 1)
        for val, win in ((abar, s.abar), (zbar, s.zbar)):
            if win:
                w = w * ((val >= win[0]) & (val < win[1]))
        if not (w * ne).any():
            raise ValueError(f"species '{s.name}' is not present in this region of the FLASH "
                             "file: check its field or window, or leave it out")
        member.append(w)
    for s, w in zip(sp, member):
        pure = w > 0.9 if s.field and (w > 0.9).any() else w > 0
        if s.A is None:
            if s.field:
                raise ValueError(f"species '{s.name}': give A with field={s.field}")
            s.A = float(np.average(abar[pure], weights=(w * ni)[pure]))
        per_charge = np.average((s.A if s.field else abar[pure]) / zbar[pure],
                                weights=(w * ne)[pure])
        if s.Z is None:
            s.Z = float(s.A / per_charge)
    share = np.array([w * s.Z / s.A if s.field else w for s, w in zip(sp, member)])
    total = share.sum(0)
    lost = ne[total <= 0].sum() / ne.sum()
    if lost > 1e-3:
        raise ValueError(f"{100 * lost:.1f}% of the electrons belong to no species: "
                         "widen the species windows or add a species")
    if not any(s.field for s in sp) and total.max() > 1:
        raise ValueError("the species windows overlap")
    share = share / np.where(total > 0, total, 1)
    share[share < trace] = 0.0
    q = share / np.where(total > 0, share.sum(0), 1) * ne
    for s, qs, w in zip(sp, q, member):
        here = qs > 1e-3 * qs.max()
        local = (abar / zbar)[here & (w > 0.9)] if (here & (w > 0.9)).any() else None
        if local is not None:
            lo, hi = np.percentile(local * s.Z / s.A, [2, 98])
            rep.add(f"  {s.name:10s} A = {s.A:.4g}, Z = {s.Z:.4g}, real m/q = "
                    f"{AMU * s.A / s.Z:.5g} m_e/e; FLASH mass per charge is {lo:.2f} .. "
                    f"{hi:.2f} times that")
            if lo < 0.8 or hi > 1.25:
                rep.warn(f"the ionisation of '{s.name}' varies in this region, and an OSIRIS "
                         f"species has one m/q: its mass density is off by a factor "
                         f"{1 / hi:.2f} .. {1 / lo:.2f} in places. Charge density is exact. "
                         f"Split it with zbar windows, or set Z for the part that matters.")
    return q


def curl_b(b, x, coordinates):
    """curl B with only the derivatives that the OSIRIS run has (so that it starts with
    curl B = J). b: three arrays; x: the axes. 1D, 2D Cartesian, or 2D (z, r)."""
    d1 = [np.gradient(bk, x[0], axis=0) for bk in b]
    zero = np.zeros_like(b[0])
    if b[0].ndim == 1:
        return [zero, -d1[2], d1[1]]
    if coordinates == "cylindrical":
        r = x[1][None, :]
        j1 = np.gradient(b[2] * r, x[1], axis=1) / np.where(r > 0, r, 1)
        j1[:, 0] = 2 * b[2][:, 1] / x[1][1]                  # limit on the axis
    else:
        j1 = np.gradient(b[2], x[1], axis=1)
    return [j1, -d1[2], d1[1] - np.gradient(b[0], x[1], axis=1)]


def divergence(v, x, coordinates):
    out = np.gradient(v[0], x[0], axis=0)
    if v[0].ndim == 2:
        if coordinates == "cylindrical":
            r = x[1][None, :]
            out = out + np.gradient(v[1] * r, x[1], axis=1) / np.where(r > 0, r, np.inf)
        else:
            out = out + np.gradient(v[1], x[1], axis=1)
    return out


def extract(frame, species, n0=None, rqm_factor=1.0, b1="mean", efield="ideal", drift=True,
            spacing=None, trace=1e-3, rep=None):
    """Sample FLASH on the box and convert to OSIRIS units.

    Returns a dict: axes x [c/w_p], arrays (n_*, uth_*, ui1..3, ue1..3, e1..3, b1..3) and the
    normalisation. rqm_factor f divides the ion masses; velocities are multiplied by sqrt(f)
    so that Mach numbers, beta and Te/Ti keep their FLASH values.
    """
    rep = rep or Report()
    f = frame.flash
    if not (f.has("ne") or any(s.field for s in species)):
        raise ValueError("the file has no 'ye'/'sumy', so the electron density is unknown; "
                         "give the species as field=...,A=...,Z=...")
    # ---- sample, on a uniform grid fine enough to keep the FLASH cells
    if spacing is None:
        probe = [np.linspace(0, L, 401 if frame.ndim > 1 else 4001) + o
                 for L, o in zip(frame.length, frame.origin_cm)]
        g = np.meshgrid(*probe, indexing="ij")
        cell = f.local_cell_size(frame.points(*g)).min()
        spacing = cell / (2 if frame.ndim == 1 else 1)
    ax = [np.linspace(0, L, max(3, int(np.ceil(L / spacing)) + 1)) + o
          for L, o in zip(frame.length, frame.origin_cm)]
    mesh = np.meshgrid(*ax, indexing="ij")
    shape = mesh[0].shape
    opt = [k for k in ("v1", "v2", "v3", "b1", "b2", "b3") if f.has(k)]
    need = ["te", "ti"] + opt + sorted({s.field for s in species if s.field})
    has_ye = f.has("ne") and f.has("zbar")
    need += ["ne", "zbar", "abar"] if has_ye else ["rho"]
    d = {k: v.reshape(shape) for k, v in f.sample(need, frame.points(*mesh)).items()}
    for k in ("v1", "v2", "v3", "b1", "b2", "b3"):
        d.setdefault(k, np.zeros(shape))
    if not has_ye:                                  # ionisation given by the user
        if any(s.A is None or s.Z is None or not s.field for s in species):
            raise ValueError("without 'ye' and 'sumy' every species needs field, A and Z")
        per = [d[s.field] / s.A for s in species]
        ion = sum(per)
        chg = sum(p * s.Z for p, s in zip(per, species))
        d["ne"] = 6.02214076e23 * d["rho"] * chg
        d["zbar"], d["abar"] = chg / ion, sum(d[s.field] for s in species) / ion
    ne = d["ne"]
    if ne.min() <= 0:
        raise ValueError("the electron density is zero or negative in places")

    # ---- normalisation
    n0 = float(n0 or ne.max())
    wp = np.sqrt(4 * np.pi * n0 * QE ** 2 / ME)
    skin = C / wp
    B0 = ME * C * wp / QE
    sf = np.sqrt(rqm_factor)
    x = [a / skin for a in ax]

    rep.add("SPECIES")
    q = split_species(species, ne, d["zbar"], d["abar"], d, trace, rep) / n0
    v = [c * sf / C for c in frame.rotate(d["v1"], d["v2"], d["v3"])]
    b = [c / B0 for c in frame.rotate(d["b1"], d["b2"], d["b3"])]
    if frame.coordinates == "cylindrical":          # regular on the axis
        for a in (v[1], v[2], b[1], b[2]):
            a[:, 0] = 0.0

    # ---- fields that the reduced geometry can hold
    bmax = np.sqrt(sum(c ** 2 for c in b)).max()
    if frame.ndim == 1 and bmax > 0:
        change = np.ptp(b[0]) / bmax
        if b1 == "mean":
            b[0] = np.full(shape, b[0].mean())
            if change > 0.05:
                rep.warn(f"B1 varies by {100 * change:.0f}% of max|B| along the line. In 1D, "
                         "div B = 0 needs a constant B1, so the average is used "
                         "(--b1 flash keeps the FLASH values).")
        elif b1 == "zero":
            b[0] = np.zeros(shape)
        elif b1 != "flash":
            raise ValueError("b1 must be mean, flash or zero")
    speed = np.sqrt(sum(c ** 2 for c in v))
    if speed.max() >= 0.9:
        fmax = 0.04 * rqm_factor / speed.max() ** 2
        raise ValueError(f"rqm_factor = {rqm_factor:g} scales the flow to {speed.max():.2f} c. "
                         f"Use at most {fmax:.3g} to keep it below 0.2 c")
    if efield == "ideal":
        e = [-(v[1] * b[2] - v[2] * b[1]), -(v[2] * b[0] - v[0] * b[2]),
             -(v[0] * b[1] - v[1] * b[0])]
    elif efield == "none":
        e = [np.zeros(shape) for _ in range(3)]
    else:
        raise ValueError("efield must be ideal or none")
    nel = q.sum(0)
    j = curl_b(b, x, frame.coordinates) if drift else [np.zeros(shape)] * 3
    ve = [vk - jk / np.maximum(nel, 1e-30) for vk, jk in zip(v, j)]

    # ---- momenta (OSIRIS wants gamma*beta) and thermal momenta
    out = {"n_e": nel}
    for s, qs in zip(species, q):
        out[f"n_{s.name}"] = qs
        out[f"uth_{s.name}"] = np.sqrt(d["ti"] / (s.A * AMU / rqm_factor * MEC2))
    out["uth_e"] = np.sqrt(d["te"] / MEC2)
    for tag, vel in (("ui", v), ("ue", ve)):
        g2 = 1 - sum(c ** 2 for c in vel)
        if g2.min() <= 0.05:
            raise ValueError("the electron drift that carries curl B is relativistic where the "
                             "density is low: use --no-drift or shrink the box")
        for k in range(3):
            out[f"{tag}{k + 1}"] = vel[k] / np.sqrt(g2)
    for k in range(3):
        out[f"b{k + 1}"], out[f"e{k + 1}"] = b[k], e[k]
    for tag in ("ui", "ue", "b", "e"):              # remove rounding noise of zero components
        small = 1e-9 * vector_peak(out, tag)
        for k in (1, 2, 3):
            a = out[f"{tag}{k}"]
            out[f"{tag}{k}"] = np.where(np.abs(a) < small, 0.0, a)
    for k, a in out.items():
        if k.startswith("uth") and a.min() <= 0:
            raise ValueError(f"{k} is zero in places: FLASH temperature is not positive")

    jmag = np.sqrt(sum(c ** 2 for c in j))
    vth = out["uth_e"]
    if (jmag / nel / vth).max() > 1:
        rep.warn(f"the electron drift that carries curl B reaches "
                 f"{(jmag / nel / vth).max():.1f} electron thermal speeds: expect "
                 "current-driven instabilities there")
    info = dict(n0=n0, wp=wp, skin=skin, B0=B0, rqm_factor=rqm_factor, spacing_cm=spacing,
                divB=float((np.abs(divergence(b, x, frame.coordinates))).max()),
                divE=float((np.abs(divergence(e, x, frame.coordinates)) / nel).max()),
                te=d["te"], ti=d["ti"], bmax=float(bmax), vmax=float(speed.max()))
    return {"x": x, "arrays": out, "info": info}


# =========================================================================================
# Deck pieces
# =========================================================================================
def fit_knots(x, ys, max_knots, tol):
    """Greedy piecewise-linear fit shared by several curves.

    ys: list of (values, error scale). Adds the worst point until every curve is within tol.
    Returns the knot indices and the largest scaled error.
    """
    idx = [0, len(x) - 1]
    while True:
        err = np.zeros(len(x))
        for y, scale in ys:
            err = np.maximum(err, np.abs(np.interp(x, x[idx], y[idx]) - y) / scale)
        worst = int(err.argmax())
        if err[worst] <= tol or len(idx) >= max_knots:
            return idx, float(err[worst])
        idx = sorted(idx + [worst])


def pwl_expression(x, y, top, release="dev", tol=1e-3):
    """OSIRIS math function (a tree of ifs) for a curve.

    Returns (expression, error / top); for a vector component, top is the peak of the vector.
    """
    if np.ptp(y) <= 1e-6 * top or top == 0:
        return f"{y.mean():.7g}", 0.0

    def tree(i, j):                                  # pieces i..j-1, few nested levels
        if j - i == 1:
            return f"({v[i] - slope[i] * k[i]:.7g})+({slope[i]:.7g})*x1"
        m = (i + j) // 2
        return f"if(x1<{k[m]:.7g},{tree(i, m)},{tree(m, j)})"

    max_char, max_pieces = PARSER[release]
    for n in range(max_pieces + 1, 1, -1):
        idx, err = fit_knots(x, [(y, top)], n, tol)
        k, v = x[idx], y[idx]
        slope = np.diff(v) / np.diff(k)
        text = tree(0, len(slope))
        if len(text) < max_char:
            return text, err
    raise AssertionError("unreachable")


def vector_peak(arr, tag):
    return np.sqrt(sum(arr[f"{tag}{k}"].astype(float) ** 2 for k in (1, 2, 3))).max()


def wrap_line(text, width=96):
    """Break a deck line at commas: OSIRIS cuts lines off at 1024 characters.

    OSIRIS joins the pieces of a quoted string again, but keeps leading blanks, which would
    count towards the 2048 characters of a function: no indent inside quotes.
    """
    out, cur = [], "  "
    for part in text.split(","):
        part += ","
        if len(cur) + len(part) > width and cur.strip():
            out.append(cur)
            quoted = "".join(out).count('"') % 2
            cur = "" if quoted else "    "
            part = part if quoted else part.lstrip()
        cur += part
    out.append(cur[:-1])
    return out


def section(name, *lines):
    body = [w for s in lines if s is not None for w in wrap_line(s)]
    return "\n".join([name, "{"] + body + ["}", ""])


def values(v, fmt="{:.8g}"):
    return ", ".join(fmt.format(a) if not isinstance(a, str) else f'"{a}"' for a in v)


def tiles_for(nx, nodes, algorithm):
    """Power-of-two tile counts: about 8-16 cells per tile in 2D, 32-64 in 1D."""
    target = 64 if len(nx) == 1 else 16
    out = []
    for n, nn in zip(nx, nodes):
        t = 1
        while n / t > target or t < nn:
            t *= 2
        out.append(t)
    return out


def build_deck(data, species, o, rep):
    """Text of the OSIRIS input file. o: dict of the run options."""
    arr, info, x = data["arrays"], data["info"], data["x"]
    D = len(x)
    rng = f"1:{D}"
    names = ["e"] + [s.name for s in species]
    lo = [a[0] for a in x]
    nx = [max(8, int(round((a[-1] - a[0]) / o["dx"]))) for a in x]
    hi = [a[-1] for a in x]
    dx = [(b - a) / n for a, b, n in zip(lo, hi, nx)]
    dt = o["cfl"] / np.sqrt(sum(1 / h ** 2 for h in dx))
    steps = int(np.ceil(o["tmax"] / dt))
    ndump = max(1, int(round(steps / o["ndumps"])))
    periodic = o["periodic"]
    py = o["init"] == "python"
    cyl = o["coordinates"] == "cylindrical"
    emf_bc, part_bc = [], []
    for d in range(D):
        e, p = list(o["emf_bc"][d]), list(o["part_bc"][d])
        if cyl and d == 1:
            e[0] = p[0] = "axial"
        emf_bc.append(e)
        part_bc.append(p)
    tiled = o["algorithm"] in ("tiles", "cuda")
    tiles = o["tiles"] or tiles_for(nx, o["nodes"], o["algorithm"])
    ppc = o["ppc"]

    data["run"] = dict(nx=nx, dx=dx, dt=dt, steps=steps, ndump=ndump, lo=lo, hi=hi,
                       tiles=tiles if tiled else None)
    out = [section("simulation", f'algorithm = "{o["algorithm"]}",', 'parallel_io = "mpi",',
                   f"n0 = {info['n0']:.8g}, ! [cm^-3] reference density"),
           section("node_conf", f"node_number({rng}) = {values(o['nodes'])},",
                   f"n_threads = {o['threads']},",
                   f"if_periodic({rng}) = " + ", ".join(".true." if p else ".false."
                                                        for p in periodic) + ",",
                   f"tile_number({rng}) = {values(tiles)}," if tiled else None),
           section("grid", f"nx_p({rng}) = {values(nx)},", f'coordinates = "{o["coordinates"]}",'),
           section("time_step", f"dt = {dt:.8g},", f"ndump = {ndump},"),
           section("restart", "ndump_fac = -1,", "ndump_time = 3500, ! seconds",
                   "if_restart = .false.,", "if_remold = .true.,"),
           section("space", f"xmin({rng}) = {values(lo)},", f"xmax({rng}) = {values(hi)},"),
           section("time", "tmin = 0.0,", f"tmax = {o['tmax']:.8g},")]

    # ---- fields
    errs = {}

    def function(name, y, top):
        text, errs[name] = pwl_expression(x[0], y, top, o["release"])
        return text

    if py:
        lines = ['type_init_b(1:3) = "python", "python", "python",',
                 'type_init_e(1:3) = "python", "python", "python",',
                 'init_py_mod = "flash_init",', 'init_py_func = "set_fields",']
    else:
        lines = ['type_init_b(1:3) = "math func", "math func", "math func",']
        for k in (1, 2, 3):
            text = function(f"b{k}", arr[f"b{k}"], vector_peak(arr, "b"))
            lines.append(f'init_b_mfunc({k}) = "{text}",')
        lines.append('type_init_e(1:3) = "math func", "math func", "math func",')
        for k in (1, 2, 3):
            text = function(f"e{k}", arr[f"e{k}"], vector_peak(arr, "e"))
            lines.append(f'init_e_mfunc({k}) = "{text}",')
    out.append(section("el_mag_fld", *lines))
    lines = [f'type(1:2,{d + 1}) = {values(emf_bc[d])},' for d in range(D) if not periodic[d]]
    out.append(section("emf_bound", *lines))
    out.append(section("diag_emf", "ndump_fac = 1,", "ndump_fac_ene_int = 10,",
                       'reports = "e1", "e2", "e3", "b1", "b2", "b3",'))
    out.append(section("particles", f'interpolation = "{o["interpolation"]}",',
                       f"num_species = {len(names)},"))

    # ---- species
    if not py:
        tot = arr["n_e"]
        idx, errs["density"] = fit_knots(
            x[0], [(arr[f"n_{s.name}"], tot + 1e-3 * tot.max()) for s in species],
            MAX_KNOTS, 2e-3)
        knots = x[0][idx]
        rounded = {s.name: np.array([float(f"{v:.6g}") for v in arr[f"n_{s.name}"][idx]])
                   for s in species}
        rounded["e"] = sum(rounded.values())
    ps = {}
    for s in names:
        flow = "ue" if s == "e" else "ui"
        uth = arr[f"uth_{s}"]
        rqm = -1.0 if s == "e" else next(AMU * t.A / t.Z for t in species
                                         if t.name == s) / info["rqm_factor"]
        out.append(section("species", f'name = "{s}",', f"rqm = {rqm:.8g},",
                           f"num_par_x({rng}) = {values(ppc)},",
                           'init_type = "python",' if py else None))
        if py:
            lines = ["use_spatial_uth = .true.,", 'uth_py_mod = "flash_init",',
                     f'uth_py_func = "uth_{s}",', 'ufl_py_mod = "flash_init",',
                     f'ufl_py_func = "ufl_{s}",']
        else:
            lines = ["use_spatial_uth = .true.,"]
            text = function(f"uth_{s}", uth, uth.max())
            lines += [f'spatial_uth({k}) = "{text}",' for k in (1, 2, 3)]
            lines.append("use_spatial_ufl = .true.,")
            for k in (1, 2, 3):
                text = function(f"{flow}{k}", arr[f"{flow}{k}"], vector_peak(arr, flow))
                lines.append(f'spatial_ufl({k}) = "{text}",')
        out.append(section("udist", *lines))
        if py:
            lines = ['py_mod = "flash_init",', f'py_func = "density_{s}",']
        else:
            lines = [f"num_x = {len(idx)},",
                     f"x(1:{len(idx)},1) = {values(knots)},",
                     f"fx(1:{len(idx)},1) = {values(rounded[s], '{:.10g}')},"]
        out.append(section("profile", *lines))
        lines = []
        for d in range(D):
            if periodic[d]:
                continue
            lines.append(f"type(1:2,{d + 1}) = {values(part_bc[d])},")
            for m, end in enumerate((0, -1)):
                if part_bc[d][m] == "thermal":
                    edge = float(np.mean(np.take(uth, end, axis=d)))
                    lines.append(f"uth_bnd(1:3,{m + 1},{d + 1}) = {values([edge] * 3, '{:.5g}')},")
        out.append(section("spe_bound", *lines))
        pmax = [1.2 * (np.abs(arr[f"{flow}{k}"]).max() + 5 * uth.max()) for k in (1, 2, 3)]
        ps[s] = pmax
        spaces = ('"p1x1", "p2x1", "p3x1"' if D == 1 else '"p1x1", "p2x2"')
        nps = [min(1024, n) for n in nx]
        out.append(section(
            "diag_species", "ndump_fac = 1,", "ndump_fac_ene = 10,", "ndump_fac_pha = 1,",
            'reports = "charge",', 'rep_udist = "ufl1", "ufl2", "ufl3", "uth1", "uth2", "uth3",',
            f"ps_xmin({rng}) = {values(lo)},", f"ps_xmax({rng}) = {values(hi)},",
            f"ps_nx({rng}) = {values(nps)},",
            f"ps_pmin(1:3) = {values([-p for p in pmax], '{:.4g}')},",
            f"ps_pmax(1:3) = {values(pmax, '{:.4g}')},", "ps_np(1:3) = 512, 512, 512,",
            "if_ps_p_auto(1:3) = .true., .true., .true.,", f"phasespaces = {spaces},"))
    if o["smooth"]:
        out.append(section("smooth", f'type({rng}) = ' + ", ".join(['"binomial"'] * D) + ",",
                           f"order({rng}) = {values([o['smooth']] * D)},"))
    if errs:
        worst = max(errs, key=errs.get)
        rep.add(f"  Piecewise-linear fits: density uses {len(idx)} points, local error "
                f"{100 * errs['density']:.2g}%; worst other fit is {worst} with "
                f"{100 * errs[worst]:.2g}% of its peak")
        if max(errs.values()) > 0.03:
            rep.warn(f"the fit of {worst} is off by {100 * errs[worst]:.1f}%: the profile has "
                     f"more structure than a deck can hold ({PARSER[o['release']][0]} characters "
                     "per function, 100 density points). Use --init python or a shorter line.")
    return "\n".join(out)


# =========================================================================================
# Checks of the plasma and the run
# =========================================================================================
def plasma_table(data, species, o, rep):
    """Dimensionless numbers along the box, and warnings about the run parameters."""
    arr, info, run, x = data["arrays"], data["info"], data["run"], data["x"]
    f = info["rqm_factor"]
    n, b2 = arr["n_e"], sum(arr[f"b{k}"] ** 2 for k in (1, 2, 3))
    u = np.sqrt(sum(arr[f"ui{k}"] ** 2 for k in (1, 2, 3)))
    rho = sum(arr[f"n_{s.name}"] * AMU * s.A / s.Z for s in species) / f     # m_e n0
    ni = sum(arr[f"n_{s.name}"] / s.Z for s in species)
    pe, pi = n * info["te"] / MEC2, ni * info["ti"] / MEC2                   # n0 m_e c^2
    with np.errstate(divide="ignore", invalid="ignore"):
        rows = [
            ("electron density [n0]", n), ("electron temperature [eV]", info["te"]),
            ("ion temperature [eV]", info["ti"]),
            ("|B| [T]", np.sqrt(b2) * info["B0"] * 1e-4),
            ("flow speed [c] (scaled)", u),
            ("sonic Mach number", u / np.sqrt((pe + 5 / 3 * pi) / rho)),
            ("Alfven Mach number", u / np.sqrt(b2 / rho)),
            ("plasma beta", (pe + pi) / (b2 / 2)),
            ("ion inertial length [c/wp]", np.sqrt(rho) / n),
            ("Debye length / dx", arr["uth_e"] / np.sqrt(n) / max(run["dx"])),
            ("skin depth / dx", 1 / np.sqrt(n) / max(run["dx"]))]
    rep.add("")
    rep.add("PLASMA IN THE BOX            " + "".join(f"{h:>12s}" for h in
                                                       ("min", "median", "max")))
    table = {}
    for name, a in rows:
        if not np.isfinite(a).all():
            continue                                   # no magnetic field
        table[name] = [float(q) for q in (a.min(), np.median(a), a.max())]
        rep.add(f"  {name:27s}" + "".join(f"{q:12.4g}" for q in table[name]))
    debye, skin = table["Debye length / dx"], table["skin depth / dx"]
    wdt = run["dt"] * np.sqrt(n.max())
    if wdt > 1.9:
        raise ValueError(f"the densest plasma in the box ({n.max():.3g} n0) has w_p dt = "
                         f"{wdt:.2f}; the particle push needs less than 2. Move the box away "
                         "from the dense target, or use a larger --n0 (which shortens the units)")
    if skin[0] < 2:
        rep.warn(f"the collisionless skin depth is only {skin[0]:.2g} cells in the densest "
                 f"plasma ({n.max():.3g} n0): reduce --dx or start the box further out")
    if debye[1] < 0.1:
        rep.warn(f"the Debye length is {debye[1]:.2g} cells (median; {debye[0]:.2g} at worst): "
                 "check numerical heating of the electrons, and reduce --dx if it matters")
    if not any(o["periodic"]) and "flow speed [c] (scaled)" in table:
        for end, name in ((0, "lower"), (-1, "upper")):
            v1 = float(np.mean(np.take(arr["ui1"], end, axis=0)))
            frac = abs(v1) * o["tmax"] / (x[0][-1] - x[0][0])
            if frac > 0.1:
                way = "into" if (v1 > 0) == (end == 0) else "out of"
                rep.warn(f"plasma moves {way} the box at the {name} x1 edge at {abs(v1):.3g} c, "
                         f"which is {100 * frac:.0f}% of the box during the run. OSIRIS has no "
                         "FLASH-fed boundary, so keep the region of interest away from that "
                         "edge, or shorten the run.")


def cyclotron_time(data, species):
    """1/w_ci [1/w_p] of the species with the largest m/q, with the median field."""
    arr = data["arrays"]
    b = float(np.median(np.sqrt(sum(arr[f"b{k}"] ** 2 for k in (1, 2, 3)))))
    s = max(species, key=lambda t: t.A / t.Z)
    return (AMU * s.A / s.Z / data["info"]["rqm_factor"] / b if b > 0 else None), s.name


def plot_profiles(data, species, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arr, x = data["arrays"], data["x"]
    names = ["e"] + [s.name for s in species]
    if len(x) == 1:
        groups = [("density [n0]", [f"n_{s}" for s in names], True),
                  ("thermal momentum [mc]", [f"uth_{s}" for s in names], True),
                  ("ion flow [c]", ["ui1", "ui2", "ui3"], False),
                  ("electron flow [c]", ["ue1", "ue2", "ue3"], False),
                  ("B [m c wp/e]", ["b1", "b2", "b3"], False),
                  ("E [m c wp/e]", ["e1", "e2", "e3"], False)]
        fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True, constrained_layout=True)
        for a, (label, keys, log) in zip(axes.flat, groups):
            for k in keys:
                a.plot(x[0], np.where(arr[k] > 0, arr[k], np.nan) if log else arr[k],
                       label=k, lw=1.2)
            a.set(ylabel=label, yscale="log" if log else "linear")
            a.legend(fontsize=8)
            a.grid(alpha=0.3)
        for a in axes[-1]:
            a.set_xlabel("x1 [c/wp]")
    else:
        keys = [f"n_{s}" for s in names] + ["uth_e", "ui1", "ui2", "b1", "b2", "b3", "e1", "e2",
                                            "e3"]
        cols = 4
        rows = -(-len(keys) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows), sharex=True,
                                 sharey=True, constrained_layout=True)
        for a, k in zip(axes.flat, keys):
            z = arr[k]
            if k[0] in "nu" and k[:2] in ("n_", "ut"):
                im = a.pcolormesh(x[0], x[1], np.where(z > 0, z, np.nan).T, norm="log",
                                  cmap="viridis", shading="nearest", rasterized=True)
            else:
                m = np.abs(z).max() or 1
                im = a.pcolormesh(x[0], x[1], z.T, vmin=-m, vmax=m, cmap="RdBu_r",
                                  shading="nearest", rasterized=True)
            a.set_title(k)
            fig.colorbar(im, ax=a)
        for a in axes.flat[len(keys):]:
            a.axis("off")
        fig.supxlabel("x1 [c/wp]")
        fig.supylabel("x2 [c/wp]")
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =========================================================================================
# Driver
# =========================================================================================
def convert(flash_file, outdir, line=None, plane=None, at=0.0, x1=None, x2=None, slab=False,
            species=None, n0=None, rqm_factor=1.0, init="python", dx=0.2, ppc=None,
            interpolation="cubic", smooth=2, cfl=0.95, tmax=None, tmax_gyro=None, tmax_ps=None,
            ndumps=100, algorithm="standard", nodes=None, threads=1, tiles=None,
            periodic=None, emf_bc=None, part_bc=None, b1="mean", efield="ideal", drift=True,
            spacing=None, trace=1e-3, osiris="dev", plot=False, quiet=False):
    """Write an OSIRIS run directory from a FLASH file. Returns the data that went into it.

    The options are those of the command line (python flash2osiris.py --help).
    """
    rep = Report()
    f = FlashFile(flash_file)
    frame = Frame(f, line, plane, at, x1, x2, slab)
    D = frame.ndim
    if init not in ("python", "deck"):
        raise ValueError("init must be python or deck")
    if init == "deck" and D != 1:
        raise ValueError("a 2D FLASH slice cannot be written as deck expressions: use "
                         "init python (it needs OSIRIS built with PY_FCOMPILEFLAGS)")
    if osiris not in PARSER:
        raise ValueError("osiris must be dev or open")
    if osiris == "open" and init == "python":
        raise ValueError("the open-source OSIRIS has no Python interface: use --init deck (1D)")
    if algorithm not in ("standard", "tiles", "cuda"):
        raise ValueError("algorithm must be standard, tiles or cuda")
    species = [Species.parse(s) if isinstance(s, str) else Species(**vars(s))
               for s in (species or ["ion"])]
    names = [s.name for s in species]
    if len(set(names + ["e"])) != len(names) + 1 or not all(n.isidentifier() for n in names):
        raise ValueError("species names must be different, plain words, and not 'e'")

    rep.add(f"FLASH -> OSIRIS: {os.path.basename(str(flash_file))}, t = {f.time:.6g} s")
    rep.add(f"  {frame.what}")
    rep.add(f"  OSIRIS axes: {frame.axis_text()}")
    rep.add("")
    data = extract(frame, species, n0, rqm_factor, b1, efield, drift, spacing, trace, rep)
    info = data["info"]

    def per_dim(v, default, cast=int):
        v = default if v is None else v
        v = [v] if np.isscalar(v) else list(v)
        v = v * D if len(v) == 1 else v
        if len(v) != D:
            raise ValueError(f"expected 1 or {D} values, got {v}")
        return [cast(a) for a in v]

    def bounds(v, default):
        v = [default] * 2 if v is None else list(v)
        v = v * D if len(v) == 2 else v
        if len(v) != 2 * D:
            raise ValueError(f"give 2 or {2 * D} boundary types (lower, upper of each axis)")
        return [v[2 * d:2 * d + 2] for d in range(D)]

    gyro, gyro_name = cyclotron_time(data, species)
    if sum(t is not None for t in (tmax, tmax_gyro, tmax_ps)) > 1:
        raise ValueError("give only one of tmax, tmax_gyro, tmax_ps")
    if tmax_gyro is not None:
        if gyro is None:
            raise ValueError("tmax_gyro needs a magnetic field")
        tmax = tmax_gyro * gyro
    elif tmax_ps is not None:
        tmax = tmax_ps * 1e-12 * info["wp"] / np.sqrt(rqm_factor)
    elif tmax is None:
        tmax = 10 * gyro if gyro else (data["x"][0][-1] - data["x"][0][0]) / max(
            info["vmax"], float(data["arrays"][f"uth_{names[0]}"].max()))
    o = dict(init=init, release=osiris, dx=dx, ppc=per_dim(ppc, 100 if D == 1 else 8),
             interpolation=interpolation, smooth=smooth, cfl=cfl, tmax=float(tmax),
             ndumps=ndumps, algorithm=algorithm, nodes=per_dim(nodes, 1), threads=threads,
             tiles=per_dim(tiles, None) if tiles is not None else None,
             periodic=per_dim(periodic, False, bool), emf_bc=bounds(emf_bc, "open"),
             part_bc=bounds(part_bc, "thermal"), coordinates=frame.coordinates)

    sf = np.sqrt(rqm_factor)
    rep.add("")
    rep.add("UNITS")
    rep.add(f"  n0 = {info['n0']:.6g} cm^-3, w_p = {info['wp']:.6g} rad/s, "
            f"c/w_p = {info['skin'] * 1e4:.6g} um, B0 = {info['B0'] * 1e-4:.6g} T")
    rep.add(f"  Ion masses are divided by {rqm_factor:g}; flows, ion thermal speeds and E are "
            f"multiplied by {sf:.4g}")
    rep.add(f"  1000/w_p of the run = {1e15 / info['wp'] * sf:.5g} ps of hydrodynamic time"
            + (f" ({1e15 / info['wp']:.5g} ps of plasma time)" if rqm_factor != 1 else ""))
    if gyro:
        rep.add(f"  1/w_ci of {gyro_name} = {gyro:.5g} /w_p (scaled mass, median |B|)")
    deck = build_deck(data, species, o, rep)
    run = data["run"]
    plasma_table(data, species, o, rep)
    npart = np.prod([float(v) for v in run["nx"]]) * np.prod(o["ppc"]) * (len(species) + 1)
    rep.add("")
    rep.add("RUN")
    rep.add(f"  {' x '.join(map(str, run['nx']))} cells of "
            f"{' x '.join(f'{h:.4g}' for h in run['dx'])} c/w_p, dt = {run['dt']:.5g}, "
            f"{run['steps']} steps to t = {o['tmax']:.6g}, a dump every {run['ndump']} steps")
    rep.add(f"  {npart:.3g} particles at t = 0, {npart * run['steps']:.3g} particle pushes")
    rep.add(f"  FLASH sampled every {info['spacing_cm'] * 1e4:.4g} um = "
            f"{info['spacing_cm'] / info['skin']:.3g} c/w_p, linear interpolation in between")
    if info["bmax"] > 0 and D == 2:
        L = min(a[-1] - a[0] for a in data["x"])
        rep.add(f"  max |div B| x box / max|B| = {info['divB'] * L / info['bmax']:.2g} "
                "(in-plane part; 0 for a field that the 2D geometry can hold)")
    rep.add(f"  max |div E| / n_e = {info['divE']:.2g} (charge that the initial E implies; "
            "the plasma starts neutral)")

    # ---- write
    outdir = str(outdir)
    dat = os.path.join(outdir, "flash_init_data")
    os.makedirs(dat, exist_ok=True)
    x = data["x"]
    meta = dict(species=["e"] + names, lo=[float(a[0]) for a in x], n=[len(a) for a in x],
                spacing=[float(a[1] - a[0]) for a in x], periodic=o["periodic"],
                coordinates=frame.coordinates, n0_cm3=info["n0"], wp=info["wp"],
                B0_gauss=info["B0"], rqm_factor=rqm_factor, flash_file=str(flash_file),
                flash_time=f.time, start_cm=[float(v) for v in frame.start],
                origin_cm=[float(v) for v in frame.origin_cm],
                rqm={s.name: AMU * s.A / s.Z / rqm_factor for s in species},
                A={s.name: s.A for s in species}, Z={s.name: s.Z for s in species})
    with open(os.path.join(dat, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    for k, a in data["arrays"].items():
        np.save(os.path.join(dat, k + ".npy"), a.astype("f8" if k.startswith("n_") else "f4"))
    if init == "python":
        here = os.path.dirname(os.path.abspath(__file__))
        shutil.copy(os.path.join(here, "flash_init.py"), outdir)
    text = rep.text()
    header = "\n".join("! " + s if s else "!" for s in text.splitlines())
    how = ("! Run from this directory with PYTHONPATH=. (OSIRIS built with Python support):"
           if init == "python" else "! Run from this directory:")
    ranks = int(np.prod(o["nodes"]))
    with open(os.path.join(outdir, "os-stdin"), "w") as fh:
        fh.write(f"{header}\n!\n{how}\n!   mpirun -n {ranks} osiris-{D}D.e os-stdin\n\n{deck}")
    with open(os.path.join(outdir, "conversion_report.txt"), "w") as fh:
        fh.write(text + "\n")
    if plot:
        plot_profiles(data, species, os.path.join(outdir, "profiles.png"))
    if not quiet:
        print(text)
        print(f"\nWrote {outdir}/os-stdin")
    f.close()
    data["report"], data["meta"] = text, meta
    return data


def main(argv=None):
    def csv(cast):
        return lambda text: [cast(v) for v in text.split(",")]
    ap = allow_negative_values(argparse.ArgumentParser(
        description="Turn a FLASH file into an OSIRIS run directory.",
        epilog="Lengths are in cm (FLASH units) unless noted; w_p is the plasma frequency at n0."))
    ap.add_argument("flash_file")
    ap.add_argument("-o", "--outdir", required=True, help="run directory to create")
    g = ap.add_argument_group("region: --line for a 1D run, --plane for a 2D run")
    g.add_argument("--line", nargs=2, type=point, metavar=("START", "END"),
                   help="two points, e.g. 0,0.1,0 0,0.7,0; x1 runs from START to END")
    g.add_argument("--plane", help="FLASH axes that become x1 and x2: xy, yx, yz, ... or zr")
    g.add_argument("--at", type=float, default=0.0, help="position along the third axis")
    g.add_argument("--x1", nargs=2, type=float, metavar=("LO", "HI"), help="range along x1")
    g.add_argument("--x2", nargs=2, type=float, metavar=("LO", "HI"), help="range along x2")
    g.add_argument("--slab", action="store_true",
                   help="treat a cylindrical (r,z) file as a Cartesian slab")
    g = ap.add_argument_group("physics")
    g.add_argument("--n0", type=float, help="reference density [cm^-3] (default: peak n_e)")
    g.add_argument("--species", action="append", metavar="SPEC",
                   help="ion species, repeatable: name[,field=VAR][,A=..][,Z=..][,abar=lo:hi]"
                        "[,zbar=lo:hi] (default: one species with the mean A and Z)")
    g.add_argument("--rqm-factor", type=float, default=1.0,
                   help="divide the ion masses by this number")
    g.add_argument("--trace", type=float, default=1e-3,
                   help="drop a species where it holds less than this fraction of the charge")
    g.add_argument("--b1", default="mean", choices=["mean", "flash", "zero"],
                   help="B along the line in 1D, where it must be constant")
    g.add_argument("--efield", default="ideal", choices=["ideal", "none"],
                   help="ideal: E = -v x B")
    g.add_argument("--no-drift", dest="drift", action="store_false",
                   help="do not let the electrons carry curl B")
    g = ap.add_argument_group("run")
    g.add_argument("--init", default="python", choices=["python", "deck"],
                   help="python: OSIRIS reads the profiles through flash_init.py; "
                        "deck: 1D only, everything is inside the deck")
    g.add_argument("--osiris", default="dev", choices=["dev", "open"],
                   help="which parser limits --init deck has to respect: development branch "
                        "or open-source release")
    g.add_argument("--dx", type=float, default=0.2, help="cell size [c/w_p]")
    g.add_argument("--ppc", type=csv(int), help="particles per cell and axis, e.g. 100 or 8,8")
    g.add_argument("--interpolation", default="cubic",
                   choices=["linear", "quadratic", "cubic", "quartic"])
    g.add_argument("--smooth", type=int, default=2, help="binomial current smoothing passes")
    g.add_argument("--cfl", type=float, default=0.95, help="dt / Courant limit")
    g.add_argument("--tmax", type=float, help="run length [1/w_p]")
    g.add_argument("--tmax-gyro", type=float, help="run length in 1/w_ci (default: 10)")
    g.add_argument("--tmax-ps", type=float, help="run length in ps of hydrodynamic time")
    g.add_argument("--ndumps", type=int, default=100, help="number of data dumps")
    g.add_argument("--algorithm", default="standard", choices=["standard", "tiles", "cuda"])
    g.add_argument("--nodes", type=csv(int), help="MPI ranks per axis, e.g. 4,2")
    g.add_argument("--threads", type=int, default=1)
    g.add_argument("--tiles", type=csv(int), help="tiles per axis (tiles and cuda)")
    g.add_argument("--periodic", type=csv(lambda v: bool(int(v))), help="e.g. 0,1")
    g.add_argument("--emf-bc", type=csv(str), metavar="LO,HI[,LO,HI]",
                   help="field boundaries (default open)")
    g.add_argument("--part-bc", type=csv(str), metavar="LO,HI[,LO,HI]",
                   help="particle boundaries (default thermal)")
    g.add_argument("--spacing", type=float, help="FLASH sampling distance [cm]")
    g.add_argument("--plot", action="store_true", help="also write profiles.png")
    a = vars(ap.parse_args(argv))
    if a["line"] is not None and (a["plane"] or a["x1"] or a["x2"]):
        ap.error("--line is for 1D runs, --plane/--x1/--x2 for 2D runs")
    try:
        convert(**a)
    except (ValueError, KeyError) as err:
        raise SystemExit(f"error: {err.args[0]}")


if __name__ == "__main__":
    main()
