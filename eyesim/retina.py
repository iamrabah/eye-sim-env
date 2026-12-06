"""Stage 3c, from the retinal image to cone catches.

The retinal image (H, W, n) is the radiance seen through the eye's optics (optics.retinal_image). Each cone class's
excitation image is the integral over wavelength of that radiance times the class's cone fundamental (corneal, energy
units, peak 1; the fundamentals already hold the lens, the macular pigment and the pigment's own density), times the
luminous-efficacy constant so that the units read like cd/m^2 for a class whose curve were V(lambda). A cone samples its
class's image through its aperture (a Gaussian of the given width) at its own position.

Absolute catches (isomerisations a second) need the eye's numbers: pupil area, the distance from the pupil to the
retina, the cone's collecting area and the peak probability that a photon at the cornea isomerises a pigment molecule.
They are parameters (EyeConstants), not defaults hidden in the code; with them the catches can carry photon noise.
"""
import numpy as np

from eyesim import spectra


class EyeConstants:
    """The eye's numbers for absolute catches. Every field must be set by the caller from a source."""

    def __init__(self, posterior_nodal_mm, cone_aperture_um, peak_isomerisation_probability):
        self.posterior_nodal_mm = posterior_nodal_mm
        self.cone_aperture_um = cone_aperture_um
        self.peak_isomerisation_probability = peak_isomerisation_probability


def class_images(retinal, wl, fundamentals):
    """(H, W, 3): each class's excitation, KM x integral of radiance x fundamental (relative units, like cd/m^2)."""
    return spectra.KM * spectra.integrate(wl, retinal, fundamentals)


def _bilinear(img, xy_px):
    H, W = img.shape
    x = np.clip(xy_px[:, 0], 0, W - 1.000001)
    y = np.clip(xy_px[:, 1], 0, H - 1.000001)
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - i, x - j
    return (img[i, j] * (1 - fx) * (1 - fy) + img[i, j + 1] * fx * (1 - fy) + img[i + 1, j] * (1 - fx) * fy
            + img[i + 1, j + 1] * fx * fy)


def _gauss_blur(img, sigma_px):
    if sigma_px <= 0:
        return img
    H, W = img.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    G = np.exp(-2 * (np.pi ** 2) * sigma_px ** 2 * (fx ** 2 + fy ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * G))


def cone_catches(cls_img, pixel_deg, cone_xy_deg, cone_type, aperture_deg, origin_deg=(0.0, 0.0), cache=None):
    """Each cone's excitation (N,): its class's image, blurred by a Gaussian aperture of FWHM aperture_deg, read at the
    cone's position. Image pixel (row 0, col 0) sits at origin_deg (x, y) - pixel centres; y grows upward in degrees and
    downward in rows. Cones outside the image read the nearest edge.

    aperture_deg is one width for all cones or one per cone (N,). Per-cone widths are grouped in levels an eighth of an
    octave apart, each level blurred at its members' mean width (within 4.4 percent of each member's own). cache (a dict)
    keeps the blurred images between calls on the same image, as when the eye moves over it frame by frame."""
    H, W, _ = cls_img.shape
    xy = np.asarray(cone_xy_deg, dtype=float)
    typ = np.asarray(cone_type)
    px = np.column_stack([(xy[:, 0] - origin_deg[0]) / pixel_deg, (origin_deg[1] - xy[:, 1]) / pixel_deg])
    ap = np.asarray(aperture_deg, dtype=float)
    per_cone = ap.ndim > 0
    if per_cone:
        level = np.round(np.log2(np.maximum(ap, 1e-12)) * 8.0).astype(int)
    else:
        level = np.zeros(len(xy), int)
    cache = {} if cache is None else cache
    k_fwhm = pixel_deg * 2 * np.sqrt(2 * np.log(2))
    out = np.zeros(len(xy))
    for k in range(3):
        mk = typ == k
        for lev in np.unique(level[mk]):
            m = mk & (level == lev)
            width = float(ap[m].mean()) if per_cone else float(ap)
            key = (k, int(lev), width)
            if key not in cache:
                cache[key] = _gauss_blur(cls_img[..., k], width / k_fwhm)
            out[m] = _bilinear(cache[key], px[m])
    return out


def local_spacing_deg(cone_xy_deg, k=6):
    """Each cone's local spacing: the mean nearest-neighbour distance over the cone and its k nearest neighbours (for a
    triangular lattice, the lattice spacing)."""
    from scipy.spatial import cKDTree
    xy = np.asarray(cone_xy_deg, dtype=float)
    if len(xy) < 2:
        return np.zeros(len(xy))
    t = cKDTree(xy)
    nn = t.query(xy, k=2)[0][:, 1]
    idx = t.query(xy, k=min(k + 1, len(xy)))[1]
    return nn[idx].mean(axis=1)


def absolute_rate(rel_catch, pupil_mm, eye, wl, fundamentals):
    """Relative catches (KM x integral of radiance x fundamental) to isomerisations a second, from the eye's constants:
    retinal irradiance = radiance x pupil area / f^2; photons = energy x lambda / (h c); a cone collects over its aperture
    area with the peak probability eye.peak_isomerisation_probability. The conversion uses the fundamentals' quantal form
    at their peak; it is exact for narrowband light at the peak and an approximation elsewhere (said here)."""
    area_pupil = np.pi * (pupil_mm * 1e-3 / 2) ** 2
    f = eye.posterior_nodal_mm * 1e-3
    a_cone = np.pi * (eye.cone_aperture_um * 1e-6 / 2) ** 2
    lam_peak = wl[int(np.argmax(fundamentals[:, 0]))] * 1e-9
    energy_to_photons = lam_peak / (spectra.H_PLANCK * spectra.C_LIGHT)
    return np.asarray(rel_catch) / spectra.KM * area_pupil / f ** 2 * a_cone * energy_to_photons * eye.peak_isomerisation_probability


def photon_noise(rate, duration_s, rng):
    """Poisson isomerisations in a window of duration_s, returned as a rate (a second)."""
    return rng.poisson(np.maximum(np.asarray(rate) * duration_s, 0.0)) / duration_s


def drift_path(n_steps, dt_s, diffusion_arcmin2_per_s, rng):
    """A fixational drift as a 2-D random walk: (n_steps, 2) offsets of the eye in degrees (the caller's diffusion
    constant, arcmin^2 / s)."""
    sd = np.sqrt(2 * diffusion_arcmin2_per_s * dt_s) / 60.0
    return np.cumsum(rng.normal(0.0, sd, size=(n_steps, 2)), axis=0)


def sweep_path(n_frames, dt_s, speed_deg_s, direction_deg, rhythm_hz, duty):
    """Eye sweeps at a rhythm: each cycle (1 / rhythm_hz seconds) the eye moves at speed_deg_s along direction_deg for the
    first duty fraction of the cycle and holds still for the rest; successive sweeps go back and forth, so the eye stays
    near where it began. Returns (n_frames, 2) offsets in degrees (x right, y up)."""
    t = np.arange(n_frames) * dt_s
    period = 1.0 / rhythm_hz
    move = duty * period
    cycle = np.floor(t / period).astype(int)
    # phase from the same rounding as cycle, never negative: at a cycle's first frame the eye is exactly where the last
    # cycle left it (separate np.mod and floor could disagree by one rounding and leave steps of about 1e-17 deg)
    phase = np.clip(t - cycle * period, 0.0, period)
    step = np.minimum(phase, move) * speed_deg_s                    # distance covered within this cycle
    sign = np.where(cycle % 2 == 0, 1.0, -1.0)
    base = np.where(cycle % 2 == 0, 0.0, move * speed_deg_s)        # odd cycles start at the far end and come back
    pos = base + sign * step
    a = np.radians(direction_deg)
    return np.column_stack([pos * np.cos(a), pos * np.sin(a)])
