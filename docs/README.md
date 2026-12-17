# FLASH-2-OSIRIS

Read FLASH output in Python, and start OSIRIS particle-in-cell runs from it.

- `flash_reader.py` reads FLASH HDF5 plot files and checkpoints, including adaptive meshes, and
  returns density, temperature, velocity and magnetic field in physical units. It does not need yt.
- `flash2osiris.py` uses the reader to write a complete OSIRIS run directory: 1D from a line through
  the FLASH data, or 2D from a plane.

## Contents

| Path | What it is |
|---|---|
| `python/flash_reader.py` | FLASH reader: summary, lineouts, slices, volumes, plots |
| `python/flash2osiris.py` | Converter from a FLASH file to an OSIRIS run directory |
| `python/flash_init.py` | Called by OSIRIS at start-up. The converter copies it into each run |
| `python/compare_init.py` | Compares the first OSIRIS dump with the FLASH data |
| `python/tests/` | Test suite, with a writer for small FLASH-format files |
| [`docs/user_guide.md`](user_guide.md) | All options, the normalisation, limits, and what was tested |

## Quick start

Requires Python 3.9 or later with `numpy` and `h5py`, and `matplotlib` for plots.

```bash
cd python
python flash_reader.py FLASH_FILE                 # what the file contains
python flash2osiris.py FLASH_FILE -o run1d \
    --line 0,0.1,0 0,0.55,0 --n0 5e18 --rqm-factor 100
```

The converter prints a report with Mach numbers, beta, resolution and warnings. Read it before
running the deck. Then, with OSIRIS built with Python support:

```bash
cd run1d
PYTHONPATH=. mpirun -n 1 /path/to/osiris-1D.e os-stdin
```

With Python 3.12 or later, OSIRIS hangs at start-up until one of its files is regenerated. The
[user guide](user_guide.md#requirements) explains how.

## Status

The decks were checked against a CPU build of the OSIRIS development branch in 1D, 2D and (r, z). The
reader and converter have not yet been used on an original FLASH output file, only on files written
in the FLASH format, and no GPU run has been made.

This work started from the MagShockZ workflow in
[OSIRIS-FLASH-Interface](https://github.com/tsung1029/OSIRIS-FLASH-Interface) by David Schneidinger.

All questions and requests should go to Frank Tsung at tsung@physics.ucla.edu.
