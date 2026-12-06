"""Wavelength grids and spectral helpers.

Every spectral array in eyesim has the wavelength axis LAST, sampled on one grid (nm). Radiance is in W sr^-1 m^-2 nm^-1
unless a function says otherwise.
"""
import numpy as np

H_PLANCK = 6.62607015e-34   # J s (SI, exact)
C_LIGHT = 2.99792458e8      # m / s (SI, exact)
KM = 683.002                # lm / W, the luminous efficacy constant used with CIE 1931 y-bar


def grid(start=380.0, stop=780.0, step=5.0):
    """The wavelength grid in nm, inclusive of both ends."""
    n = int(round((stop - start) / step)) + 1
    return start + step * np.arange(n)


def resample(wl_from, values, wl_to, fill=0.0):
    """Linear interpolation of values (wavelength on the last axis) from one grid to another; outside -> fill."""
    v = np.asarray(values, dtype=float)
    flat = v.reshape(-1, v.shape[-1])
    out = np.stack([np.interp(wl_to, wl_from, row, left=fill, right=fill) for row in flat])
    return out.reshape(v.shape[:-1] + (len(wl_to),))


def integrate(wl, values, weights):
    """Sum over wavelength of values * weights * d(lambda) (trapezoid). values (..., n); weights (n,) or (n, k)."""
    wl = np.asarray(wl, dtype=float)
    dw = np.gradient(wl)
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        return np.tensordot(np.asarray(values) * dw, w, axes=([-1], [0]))
    return np.tensordot(np.asarray(values) * dw, w, axes=([-1], [0]))


def radiance_to_photons(wl, radiance):
    """Spectral radiance in W ... nm^-1 to photon radiance in photons s^-1 ... nm^-1."""
    return np.asarray(radiance) * (np.asarray(wl) * 1e-9) / (H_PLANCK * C_LIGHT)


def gaussian_band(wl, peak, fwhm):
    """A Gaussian spectrum of unit peak (a synthetic primary or test band)."""
    s = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * ((np.asarray(wl) - peak) / s) ** 2)
