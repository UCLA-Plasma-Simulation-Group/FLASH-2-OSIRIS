"""Tests of the FLASH reader and the OSIRIS converter.

    pytest tests                                   reader, normalisation, deck text
    OSIRIS_BIN=/path/to/bin pytest tests           also runs the decks and compares t = 0
The OSIRIS tests need osiris-1D.e and osiris-2D.e built with Python support; set
OSIRIS_PYTHONPATH if their Python finds numpy and cffi somewhere else.
"""
import glob
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from compare_init import compare, osiris_grid                              # noqa: E402
from flash2osiris import AMU, PARSER, convert, curl_b, pwl_expression       # noqa: E402
from flash_reader import N_A, FlashFile                                     # noqa: E402
from make_flash_file import write_flash                                     # noqa: E402

N0 = 5e18
WP = 5.64146e4 * np.sqrt(N0)                     # NRL formulary
SKIN = 2.99792458e10 / WP
SPECIES = ["al,field=cham,A=26.98", "si,field=targ,A=28.085"]


def const(v):
    return lambda x, y, z: v + 0.0 * (x + y + z)


def piston(x, y, z):
    return 0.5 * (1 - np.tanh((y - 0.30 + 0.4 * (x * x + z * z)) / 0.02))


def _ne(x, y, z):
    return N0 * (0.6 + 6 * np.exp(-(y - 0.05) / 0.08) * piston(x, y, z))


def _z(x, y, z):
    return 13.2 * piston(x, y, z) + 6.83 * (1 - piston(x, y, z))


def _a(x, y, z):
    return 1 / (piston(x, y, z) / 28.085 + (1 - piston(x, y, z)) / 26.98)


SHOCK = dict(
    dens=lambda *p: _ne(*p) / N_A * _a(*p) / _z(*p), ye=lambda *p: _z(*p) / _a(*p),
    sumy=lambda *p: 1 / _a(*p), targ=piston, cham=lambda *p: 1 - piston(*p),
    tele=lambda *p: (60 + 400 * piston(*p)) / 8.617333e-5,
    tion=lambda *p: (40 + 150 * piston(*p)) / 8.617333e-5,
    velx=lambda x, y, z: 2e7 * x + 0 * (y + z), vely=lambda *p: 6e7 * piston(*p), velz=const(1e6),
    magx=lambda *p: 1e5 * (0.2 + 0.8 * (1 - piston(*p))), magy=const(2e4),
    magz=lambda x, y, z: 3e4 * np.sin(6 * y) + 0 * (x + z))


@pytest.fixture(scope="session")
def shock(tmp_path_factory):
    path = tmp_path_factory.mktemp("flash") / "shock_hdf5_chk_0005"

    def near_axis(lo, hi, lev):
        return np.all(lo < [.1, .6, .1]) and np.all(hi > [-.1, .1, -.1])
    return write_flash(path, SHOCK, (-.6, -.1, -.6), (.6, 1.1, .6), (2, 2, 2), (8, 8, 8),
                       near_axis, 4)


@pytest.fixture(scope="session")
def rz(tmp_path_factory):
    path = tmp_path_factory.mktemp("flash") / "rz_hdf5_plt_cnt_0003"

    def g(r, z, p):
        return np.exp(-(r / .02) ** 2 - ((z - .03) / .015) ** 2) + 0 * p
    f = dict(dens=lambda *q: 1e18 * (.2 + g(*q)) / N_A * 2, ye=const(.5), sumy=const(1 / 12),
             tele=const(5e6), tion=const(2e6),
             velx=lambda r, z, p: 3e7 * (r / .02) * g(r, z, p), vely=lambda *q: 5e7 * g(*q),
             velz=lambda r, z, p: 1e7 * (r / .02) * g(r, z, p),
             magx=lambda r, z, p: 2e4 * (r / .02) * g(r, z, p), magy=const(5e4),
             magz=lambda r, z, p: 1e5 * (r / .02) * g(r, z, p))
    return write_flash(path, f, (0, 0), (.05, .08), (5, 8), (8, 8),
                       lambda lo, hi, lev: hi[0] < .035, 2, geometry="cylindrical", dtype="f4")


# ------------------------------------------------------------------------------- reader
def test_reader_matches_yt(shock):
    yt = pytest.importorskip("yt")
    yt.set_log_level(50)
    ds, f = yt.load(str(shock)), FlashFile(shock)
    pts = np.random.default_rng(1).uniform(f.lo, f.hi, (150, 3))
    mine = f.sample(["dens", "vely", "magx"], pts, "cell")
    for k, v in mine.items():
        assert np.array_equal(v, [float(ds.point(p)["flash", k][0]) for p in pts])
    lev = ds.index.max_level
    grid = ds.covering_grid(lev, ds.domain_left_edge, ds.domain_dimensions * 2 ** lev)
    assert np.array_equal(f.volume("tele")["tele"], np.array(grid["flash", "tele"]))


def test_linear_interpolation_is_exact_for_linear_fields(tmp_path):
    def lin(x, y, z):
        return 3 + 2 * x - 5 * y + z
    p = write_flash(tmp_path / "a", dict(dens=lin), (0, 0, 0), (1, 1, 1), (2, 2, 2), (4, 4, 4),
                    lambda lo, hi, lev: lo[0] == 0, 3)
    f = FlashFile(p)
    pts = np.random.default_rng(2).uniform(.15, .85, (2000, 3))
    _, lev = f._locate(pts)
    same = np.array([len(set(f._locate(np.clip(q + d, 0, .999))[1])) == 1 for q, d in
                     ((q, .13 * np.array(list(np.ndindex(3, 3, 3))) - .13) for q in pts)])
    err = np.abs(f.sample("dens", pts) - lin(*pts.T))
    assert same.sum() > 100 and err[same].max() < 1e-12      # away from refinement jumps
    assert err.max() < 0.35                                  # at jumps: a fraction of a cell


def test_units_of_b_and_derived_fields(tmp_path):
    f = dict(dens=const(1e-5), ye=const(.25), sumy=const(.04), tele=const(1.160451812e7),
             magz=const(1.0))
    for us, factor in (("cgs", 1), ("none", 3.5449077), ("si", 3.5449077e-3 / 3.16227766e0)):
        d = FlashFile(write_flash(tmp_path / us, f, (0,), (1,), (2,), (8,), unitsystem=us))
        v = d.sample(["b3", "ne", "zbar", "abar", "te"], [[.5]])
        assert v["b3"][0] == pytest.approx(factor, rel=1e-6)
        assert v["ne"][0] == pytest.approx(N_A * 1e-5 * .25)
        assert (v["zbar"][0], v["abar"][0]) == (pytest.approx(6.25), pytest.approx(25))
        assert v["te"][0] == pytest.approx(1000, rel=1e-6)


def test_reader_errors(shock, tmp_path):
    f = FlashFile(shock)
    with pytest.raises(ValueError, match="outside the FLASH domain"):
        f.lineout("dens", (0, 0, 0), (0, 5, 0))
    with pytest.raises(KeyError, match="no field"):
        f.sample("nope", [[0, 0, 0]])
    (tmp_path / "text").write_text("hello")
    for name, text in (("text", "not an HDF5"), ("missing", "no such file")):
        with pytest.raises(ValueError, match=text):
            FlashFile(tmp_path / name)


# ------------------------------------------------------------------------------- conversion
def run_args(**kw):
    return dict(n0=N0, rqm_factor=100, species=SPECIES, quiet=True, ppc=16, dx=0.5, tmax=2.0,
                ndumps=1) | kw


def test_normalisation(tmp_path):
    """Uniform plasma with numbers checked against the NRL formulary."""
    f = dict(dens=const(N0 / N_A * 27 / 13), ye=const(13 / 27), sumy=const(1 / 27),
             tele=const(1.160451812e6), tion=const(5.80225906e5), velx=const(1e7),
             vely=const(2e7), velz=const(0.), magx=const(0.), magy=const(0.), magz=const(1e5))
    p = write_flash(tmp_path / "u", f, (0,), (.1,), (4,), (8,))
    d = convert(p, tmp_path / "r", line=((0,), (.1,)), **run_args(species=["al"]))
    a, n = d["arrays"], d["meta"]
    mid = {k: v[len(v) // 2] for k, v in a.items()}
    assert n["wp"] == pytest.approx(WP, rel=1e-4)
    assert mid["n_e"] == pytest.approx(1) and mid["n_al"] == pytest.approx(1)
    assert n["rqm"]["al"] == pytest.approx(1822.89 * 27 / 13 / 100, rel=1e-5)
    assert mid["uth_e"] == pytest.approx(4.19e7 * 10 / 2.998e10, rel=2e-3)         # 100 eV
    vti = 9.79e5 * np.sqrt(50 / 27 * 1.00728)                                      # 50 eV Al
    assert mid["uth_al"] == pytest.approx(vti * 10 / 2.998e10, rel=2e-3)
    assert mid["ui1"] == pytest.approx(1e8 / 2.998e10, rel=1e-3)
    assert mid["b3"] == pytest.approx(1.7588e7 * 1e5 / WP, rel=1e-4)               # w_ce / w_p
    assert mid["e1"] == pytest.approx(-mid["ui2"] * mid["b3"], rel=1e-4)
    assert mid["e2"] == pytest.approx(mid["ui1"] * mid["b3"], rel=1e-4)


def test_mach_numbers_do_not_depend_on_rqm_factor(shock, tmp_path):
    rep = [convert(shock, tmp_path / str(f), line=((0, .1, 0), (0, .6, 0)),
                   **run_args(rqm_factor=f))["report"] for f in (1, 100)]
    for name in ("sonic Mach", "Alfven Mach", "plasma beta"):
        rows = [next(s for s in r.splitlines() if name in s).split()[-3:] for r in rep]
        assert np.allclose(*[np.array(r, float) for r in rows], rtol=2e-3)


@pytest.mark.parametrize("end", [(0, .6, 0), (.3, .5, 0), (0, .1, .4), (.2, .4, -.3)])
def test_rotation_keeps_vectors(shock, tmp_path, end):
    """Any line direction: lengths, v.B, and E + v x B = 0 survive the rotation."""
    start = np.array([0, .1, 0.])
    d = convert(shock, tmp_path / "r", line=(start, end), b1="flash", **run_args())
    a, x = d["arrays"], d["x"][0]
    e1 = (np.array(end) - start) / np.linalg.norm(np.array(end) - start)
    pts = start + np.outer(x * d["info"]["skin"], e1)
    raw = FlashFile(shock).sample(["vx", "vy", "vz", "bx", "by", "bz"], pts)
    vec = {t: np.array([a[f"{t}{k}"] for k in (1, 2, 3)]) for t in ("ui", "b", "e")}
    b = np.array([raw["bx"], raw["by"], raw["bz"]]) / d["info"]["B0"]
    v = np.array([raw["vx"], raw["vy"], raw["vz"]]) * 10 / 2.99792458e10
    gam = 1 / np.sqrt(1 - (v ** 2).sum(0))
    assert np.allclose(vec["b"][0], e1 @ b) and np.allclose(vec["ui"][0], gam * (e1 @ v))
    assert np.allclose((vec["b"] ** 2).sum(0), (b ** 2).sum(0))
    assert np.allclose((vec["ui"] * vec["b"]).sum(0), gam * (v * b).sum(0), atol=1e-9)
    cross = np.cross(vec["ui"] / gam, vec["b"], axis=0)
    assert np.abs(vec["e"] + cross).max() < 1e-9


def test_species_split(shock, tmp_path):
    d = convert(shock, tmp_path / "r", line=((0, .1, 0), (0, .6, 0)), **run_args())
    a = d["arrays"]
    assert np.allclose(a["n_al"] + a["n_si"], a["n_e"], rtol=1e-12)
    assert d["meta"]["Z"]["si"] == pytest.approx(13.2, rel=.01)
    assert d["meta"]["Z"]["al"] == pytest.approx(6.83, rel=.01)
    assert (a["n_si"] == 0).any() and (a["n_al"] == 0).any()       # no trace particles
    w = convert(shock, tmp_path / "w", line=((0, .1, 0), (0, .6, 0)),
                **run_args(species=["al,abar=:27.5", "si,abar=27.5:"]))["arrays"]
    assert np.allclose(w["n_al"] + w["n_si"], w["n_e"], rtol=1e-12)


def test_file_without_ye(tmp_path):
    """Ideal-gas FLASH runs store no ye/sumy: the charge states come from the user."""
    f = dict(dens=const(1e-5), c=const(.75), h=const(.25), temp=const(1e6), velx=const(1e6))
    p = write_flash(tmp_path / "g", f, (0, 0), (.1, .1), (2, 2), (8, 8))
    kw = run_args(n0=None, dx=2.0, ppc=2)
    d = convert(p, tmp_path / "r", plane="xy",
                **kw | dict(species=["c,field=c,A=12,Z=6", "h,field=h,A=1,Z=1"]))
    nc, nh = N_A * 1e-5 * .75 / 12 * 6, N_A * 1e-5 * .25
    assert d["info"]["n0"] == pytest.approx(nc + nh)
    assert d["arrays"]["n_c"][3, 3] == pytest.approx(nc / (nc + nh))
    with pytest.raises(ValueError, match="no 'ye'"):
        convert(p, tmp_path / "r", plane="xy", **kw | dict(species=None))


def test_curl():
    x = np.linspace(0, 10, 401)
    X, Y = np.meshgrid(x, x, indexing="ij")
    b = [Y ** 2, X * Y, np.sin(X) * Y]
    j = curl_b(b, [x, x], "cartesian")
    s = (slice(2, -2),) * 2
    assert np.allclose(j[0][s], np.sin(X)[s]) and np.allclose(j[2][s], -Y[s])
    assert np.allclose(j[1][s], -(np.cos(X) * Y)[s], atol=2e-3)
    jc = curl_b([0 * X, 0 * X, Y], [x, x], "cylindrical")           # B_phi = r -> J_z = 2
    assert np.allclose(jc[0][:, :-1], 2)


def test_errors(shock, rz, tmp_path):
    line = ((0, .1, 0), (0, .6, 0))
    for kw, text in ((dict(rqm_factor=1e6), "scales the flow"),
                     (dict(species=["al,abar=:27.0"]), "belong to no species"),
                     (dict(species=["x,abar=50:"]), "not present"),
                     (dict(dx=8.0), "particle push")):
        with pytest.raises(ValueError, match=text):
            convert(shock, tmp_path / "x", line=line, **run_args(**kw))
    with pytest.raises(ValueError, match="cannot be written as deck"):
        convert(shock, tmp_path / "x", plane="xy", init="deck", **run_args())
    with pytest.raises(ValueError, match="start at r = 0"):
        convert(rz, tmp_path / "x", plane="zr", x2=(.01, .04), **run_args(species=["c"]))


# ------------------------------------------------------------------------------- deck text
def evaluate(text, x1):
    """The OSIRIS function parser's subset that pwl_expression uses."""
    return eval(text.replace("if(", "IF("), {"IF": lambda c, a, b: np.where(c, a, b), "x1": x1})


def test_expression_fit():
    x = np.linspace(0, 3000, 400)
    for y in (np.tanh((x - 900) / 60), np.full_like(x, .3), np.exp(-x / 300) * np.sin(x / 90)):
        for release, (chars, pieces) in PARSER.items():
            text, err = pwl_expression(x, y, np.abs(y).max(), release)
            assert len(text) < chars and text.count("if(") < pieces
            assert np.abs(evaluate(text, x) - y).max() <= (err + 2e-4) * np.abs(y).max()


def test_deck_limits(shock, tmp_path):
    convert(shock, tmp_path / "r", line=((0, .1, 0), (0, .6, 0)), init="deck", **run_args())
    deck = (tmp_path / "r" / "os-stdin").read_text()
    assert max(len(s) for s in deck.splitlines() if not s.startswith("!")) < 200
    assert deck.count("{") == deck.count("}") and len(deck) < 262144
    assert not (tmp_path / "r" / "flash_init.py").exists()


# ------------------------------------------------------------------------------- OSIRIS runs
BIN = os.environ.get("OSIRIS_BIN")
needs_osiris = pytest.mark.skipif(not BIN, reason="set OSIRIS_BIN to run the decks")


def osiris(run, dim, ranks=1):
    env = dict(os.environ, OMP_NUM_THREADS="1", OMPI_ALLOW_RUN_AS_ROOT="1",
               OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
               PYTHONPATH=os.pathsep.join([".", os.environ.get("OSIRIS_PYTHONPATH", "")]))
    p = subprocess.run(["mpirun", "--oversubscribe", "-n", str(ranks),
                        os.path.join(BIN, f"osiris-{dim}D.e"), "os-stdin"], cwd=run, env=env,
                       capture_output=True, text=True, timeout=900)
    assert "completed normally" in p.stdout, (p.stdout + p.stderr)[-2000:]


def check_t0(run, field_tol, charge_tol, ppc=16):
    """Fields and charge within tolerance; flow and temperature unbiased within the noise."""
    rows, data = compare(str(run))
    err = {r[0]: r[4] for r in rows}
    assert len(rows) >= 6 + 2 * 7
    for k, e in err.items():
        if k.startswith("FLD"):
            assert e < field_tol, k
        if k.endswith("charge"):
            assert e < charge_tol, k
    # The flow dump carries particle noise (below uth / sqrt(ppc); the spline deposit averages
    # it further), so test the mean over ten sections along x1, where bias would show.
    checked = 0
    for k, (ax, got, want) in data.items():
        s = k.split("/")[0]
        if "/u" not in k:
            continue
        n, uth = data[f"{s}/charge"][2], data[f"{s}/uth1"][2]
        for part in np.array_split(np.arange(3, got.shape[0] - 3), 10):
            use = n[part] > 1e-2 * n.max()
            if use.sum() < 50:
                continue
            g, w, t = got[part][use], want[part][use], uth[part][use]
            if "ufl" in k:
                assert abs(np.mean((g - w) / t)) < 5 / np.sqrt(ppc * use.sum()), k
            else:                                  # sample variance is (1 - 1/N) of the true one
                assert np.sqrt(np.mean(g ** 2) / np.mean(w ** 2)) == pytest.approx(1, abs=.06), k
            checked += 1
    assert checked >= 60


@needs_osiris
@pytest.mark.parametrize("init,ftol,ctol", [("python", 2e-7, 2e-4), ("deck", 3e-3, 4e-3)])
def test_osiris_1d(shock, tmp_path, init, ftol, ctol):
    convert(shock, tmp_path, line=((0, .1, 0), (0, .6, 0)), init=init, nodes=2, **run_args())
    osiris(tmp_path, 1, 2)
    check_t0(tmp_path, ftol, ctol)


@needs_osiris
def test_osiris_2d(shock, tmp_path):
    convert(shock, tmp_path, plane="yx", at=.02, x1=(.24, .32), x2=(-.03, .03), nodes=(2, 1),
            **run_args(dx=1.0, ppc=4))
    osiris(tmp_path, 2, 2)
    check_t0(tmp_path, 2e-7, 2e-3)


@needs_osiris
def test_osiris_rz(rz, tmp_path):
    convert(rz, tmp_path, plane="zr", x1=(.01, .05), x2=(0, .03),
            **run_args(species=["c"], n0=1e18, ppc=4))
    osiris(tmp_path, 2)
    check_t0(tmp_path, 2e-7, 3e-3)


@needs_osiris
def test_curl_b_is_carried_by_the_electrons(tmp_path):
    """Cold plasma with a bump in B3: without the drift, E2 grows from curl B."""
    f = dict(dens=const(1e18 / N_A * 2.7), ye=const(10 / 27), sumy=const(1 / 27),
             tele=const(1e-3), tion=const(1e-3), magx=const(0.), magy=const(1e4),
             magz=lambda x, y, z: 2e5 * np.exp(-((x - .05) / .01) ** 2) + 0 * (y + z))
    p = write_flash(tmp_path / "cold", f, (0,), (.1,), (4,), (16,), lambda *a: True, 3)
    peak = {}
    for drift in (True, False):
        run = tmp_path / str(drift)
        convert(p, run, line=((0,), (.1,)), n0=1e18, drift=drift, ppc=4, tmax=20, ndumps=20,
                smooth=0, quiet=True)
        osiris(run, 1)
        peak[drift] = max(np.abs(osiris_grid(g)[0][100:-100]).max()
                          for g in glob.glob(str(run / "MS/FLD/e2/*.h5")))
    assert peak[True] < 0.1 * peak[False]


def test_amu():
    assert AMU == pytest.approx(1.66053907e-24 / 9.1093837e-28, rel=1e-8)
