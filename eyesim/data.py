"""Loaders for the tables in data/ (CSV, first column wavelength in nm). Each returns values resampled onto the grid asked."""
import os

import numpy as np

from eyesim import spectra

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def load_csv(name, wl):
    """(values on wl, column names). The file's first column is wavelength (nm)."""
    path = os.path.join(DATA, name)
    with open(path, encoding="utf-8") as f:
        head = f.readline().strip().split(",")
    arr = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    vals = spectra.resample(arr[:, 0], arr[:, 1:].T, wl).T
    return vals, head[1:]


def cmf_xyz(wl):
    """CIE 1931 2 degree colour matching functions, shape (n, 3)."""
    return load_csv("cie1931_2deg_xyz.csv", wl)[0]


CIE_LMS_2DEG = os.path.join("cie", "CIE_lms_cf_2deg.csv")


def cone_fundamentals(wl):
    """The 2 degree L, M, S cone fundamentals (energy units, peak 1), shape (n, 3): the CIE 2006 dataset
    (data/cie/CIE_lms_cf_2deg.csv, CC BY-SA 4.0, fetched by tools/build_data.py --fetch-cie) when present; otherwise a
    local copy built by tools/build_data.py (data/cone_fundamentals_2deg.csv, not for redistribution, git-ignored)."""
    cie = os.path.join(DATA, CIE_LMS_2DEG)
    if os.path.exists(cie):
        arr = np.genfromtxt(cie, delimiter=",")
        arr = np.nan_to_num(arr[~np.isnan(arr[:, 0])])
        return spectra.resample(arr[:, 0], arr[:, 1:4].T, wl).T
    if os.path.exists(os.path.join(DATA, "cone_fundamentals_2deg.csv")):
        return load_csv("cone_fundamentals_2deg.csv", wl)[0]
    raise FileNotFoundError("no cone fundamentals: run python tools/build_data.py --fetch-cie")


def illuminant(name, wl):
    """A CIE illuminant's relative spectral power ('D65' or 'A'), shape (n,)."""
    vals, names = load_csv("illuminants.csv", wl)
    return vals[:, names.index(name)]


def display_primaries(name, wl):
    """Measured primaries of a display, from data/displays/<name>.csv (columns r, g, b[, w]); spectral radiance of each
    primary at full drive, W sr^-1 m^-2 nm^-1. Returns (values (n, k), column names)."""
    return load_csv(os.path.join("displays", name + ".csv"), wl)
