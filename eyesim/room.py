"""Stage 1, the room: what is in front of the viewer, as spectral radiance (H, W, n) on a wavelength grid, a pixel size in
degrees, and the viewer. Test scenes built here are synthetic; measured spectral images load through load_npz.
"""
import numpy as np

from eyesim import data, spectra


# The population's typical eye: over a 6 mm pupil, spherical aberration c(4,0) = +0.15 um in the OSA sign, every other
# higher-order mode's population mean near zero (Thibos, Hong, Bradley and Cheng 2002, J Opt Soc Am A 19:2329: "c4,0 = 0.15
# um (a typical amount of spherical aberration)"; "the population averages of Zernike coefficients were nearly zero for all
# of the higher-order modes except spherical aberration"). A mean eye, not any one observer's; the spread across eyes is in
# that paper's Fig. 6 and is not carried here. Over a pupil smaller than 6 mm the coefficient is read on the smaller disc,
# where part of it is a defocus: the eye's best focus then moves (set extra_defocus_D to refocus).
TYPICAL_EYE = {"zernike_um": {(4, 0): 0.15}, "zernike_pupil_mm": 6.0}


class Viewer:
    """The viewer: pupil diameter (mm), the wavelength the eye focuses (nm), an extra defocus (dioptres), the pupil's
    offset from the achromatic axis (mm, for the transverse colour error), age (years; carried to models), viewing
    distance (m), gaze (deg), and the eye's wave aberrations as OSA Zernike coefficients {(n, m): micrometres} over
    zernike_pupil_mm."""

    def __init__(self, pupil_mm=3.0, focus_nm=570.0, extra_defocus_D=0.0, pupil_offset_mm=0.0, age_years=32,
                 distance_m=0.6, gaze_deg=(0.0, 0.0), zernike_um=None, zernike_pupil_mm=None):
        self.pupil_mm, self.focus_nm, self.extra_defocus_D = pupil_mm, focus_nm, extra_defocus_D
        self.zernike_um, self.zernike_pupil_mm = zernike_um, zernike_pupil_mm
        self.pupil_offset_mm, self.age_years, self.distance_m, self.gaze_deg = pupil_offset_mm, age_years, distance_m, gaze_deg

    @classmethod
    def typical(cls, **kw):
        """A viewer with the population's typical spherical aberration (TYPICAL_EYE) and any other settings given; the
        pupil may be at most the 6 mm the coefficients are defined over."""
        return cls(zernike_um=dict(TYPICAL_EYE["zernike_um"]), zernike_pupil_mm=TYPICAL_EYE["zernike_pupil_mm"], **kw)

    def as_dict(self):
        return dict(pupil_mm=self.pupil_mm, focus_nm=self.focus_nm, extra_defocus_D=self.extra_defocus_D,
                    zernike_pupil_mm=self.zernike_pupil_mm or 0.0,
                    pupil_offset_mm=self.pupil_offset_mm, age_years=self.age_years, distance_m=self.distance_m,
                    gaze_deg=tuple(self.gaze_deg))


def smooth_reflectance(wl, centre_nm, width_nm, low, high):
    """A smooth synthetic reflectance: a raised band between low and high (for test charts; not a measured surface)."""
    return low + (high - low) * spectra.gaussian_band(wl, centre_nm, width_nm)


def _truths(reflectance, irradiance, surface):
    """The scene's separate truths, for a scorer only (never part of a model's inputs): reflectance (H, W, n), spectral
    irradiance (H, W, n) in W m^-2 nm^-1 and a surface mask (H, W); where surface is True, radiance = reflectance x
    irradiance / pi; elsewhere (an emitter such as the sky) both are NaN."""
    return {"reflectance": np.asarray(reflectance, dtype=np.float32), "irradiance": np.asarray(irradiance, dtype=np.float32),
            "surface": np.asarray(surface, dtype=bool)}


def test_chart(wl, illuminant="D65", lux=250.0, rows=4, cols=6, patch_px=8, border_px=2, truths=False):
    """A synthetic chart of rows x cols patches under an illuminant: the top row a grey ramp, the others smooth coloured
    reflectances (SYNTHETIC). Returns radiance (H, W, n), W sr^-1 m^-2 nm^-1, a matte surface: L = rho E / pi; with
    truths=True, (radiance, truths) as _truths gives them."""
    wl = np.asarray(wl, dtype=float)
    e_rel = data.illuminant(illuminant, wl)
    cmf = data.cmf_xyz(wl)
    e = e_rel * lux / (spectra.KM * spectra.integrate(wl, e_rel, cmf[:, 1]))
    H = rows * (patch_px + border_px) + border_px
    W = cols * (patch_px + border_px) + border_px
    rho = np.full((H, W, len(wl)), 0.05)
    centres = np.linspace(430, 650, cols * (rows - 1))
    k = 0
    for r in range(rows):
        for c in range(cols):
            y0 = border_px + r * (patch_px + border_px)
            x0 = border_px + c * (patch_px + border_px)
            if r == 0:
                refl = np.full(len(wl), 0.03 + (0.90 - 0.03) * c / (cols - 1))
            else:
                refl = smooth_reflectance(wl, centres[k], 60.0, 0.05, 0.85)
                k += 1
            rho[y0:y0 + patch_px, x0:x0 + patch_px] = refl
    rad = rho * e / np.pi
    if truths:
        return rad, _truths(rho, np.broadcast_to(e, rho.shape), np.ones((H, W), bool))
    return rad


def spectral_sweep(wl, height=24, width=96, nits=100.0, fwhm_nm=10.0):
    """Narrow bands from the grid's short end to its long end across the image, each of equal luminance (SYNTHETIC)."""
    wl = np.asarray(wl, dtype=float)
    cmf = data.cmf_xyz(wl)
    peaks = np.linspace(wl[0] + 20, wl[-1] - 20, width)
    out = np.zeros((height, width, len(wl)))
    for j, p in enumerate(peaks):
        s = spectra.gaussian_band(wl, p, fwhm_nm)
        y = spectra.KM * spectra.integrate(wl, s, cmf[:, 1])
        out[:, j] = s * nits / max(y, 1e-12)
    return out


def _lit(wl, illuminant, lux):
    """Spectral irradiance (W m^-2 nm^-1) of an illuminant scaled to the given illuminance."""
    e_rel = data.illuminant(illuminant, wl)
    cmf = data.cmf_xyz(wl)
    return e_rel * lux / (spectra.KM * spectra.integrate(wl, e_rel, cmf[:, 1]))


def gradients(wl, width=256, band_px=18, lux=250.0, truths=False):
    """A SYNTHETIC gradient chart under D65, five bands top to bottom: a grey ramp (reflectance 0.02 to 0.95 across);
    a hue sweep (a smooth reflectance band whose centre moves from 420 to 680 nm); a saturation ramp toward a long-
    wavelength band (grey 0.4 to the band); the same toward a short-wavelength band; a grey of 0.5 under light falling
    from full to 5 percent across. Returns radiance (H, W, n); with truths=True, (radiance, truths), where the last band
    is reflectance 0.5 and the light falls (the split a model's surface and lighting fields are scored against)."""
    wl = np.asarray(wl, dtype=float)
    e = _lit(wl, "D65", lux)
    u = np.linspace(0.0, 1.0, width)[:, None]
    rows = [
        0.02 + 0.93 * u * np.ones((1, len(wl))),
        np.stack([smooth_reflectance(wl, c, 60.0, 0.05, 0.85) for c in np.linspace(420, 680, width)]),
        (1 - u) * 0.4 + u * smooth_reflectance(wl, 620.0, 60.0, 0.05, 0.85)[None, :],
        (1 - u) * 0.4 + u * smooth_reflectance(wl, 460.0, 60.0, 0.05, 0.85)[None, :],
        0.5 * np.ones((width, len(wl))),
    ]
    lights = [np.ones((width, 1))] * 4 + [(1.0 - 0.95 * u)]
    rho = np.concatenate([np.repeat(r[None, :, :], band_px, axis=0) for r in rows], axis=0)
    light = np.concatenate([np.repeat((f * e[None, :])[None, :, :], band_px, axis=0) for f in lights], axis=0)
    rad = rho * light / np.pi
    if truths:
        return rad, _truths(rho, light, np.ones(rho.shape[:2], bool))
    return rad


def _noise(shape, slope, rng):
    """1 / f^slope noise, zero mean, unit sd."""
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    z = np.fft.ifft2(np.exp(2j * np.pi * rng.uniform(size=shape)) / f ** slope).real
    return (z - z.mean()) / z.std()


def natural(wl, height=144, width=256, lux=10000.0, seed=1, truths=False):
    """A SYNTHETIC outdoor scene (procedural, not a photograph): a daylight sky graded toward the horizon, and a ground of
    four smooth materials (a vegetation-like reflectance with a rise past 700 nm, a soil-like rising one, a grey rock and
    a dark water) laid out by 1/f noise, shaded by 1/f noise, with a cast shadow lit by the sky's light alone (taken as
    D65 at a fifth) while the sunlit ground has the sun (taken as A's shape mixed half with D65). Every spectrum here is
    made up for testing and says so; radiance (H, W, n). With truths=True, (radiance, truths): the ground's reflectance
    (material times its fine texture) and its light (sun times shading, or the shadow's skylight); the sky is an
    emitter, NaN in both."""
    wl = np.asarray(wl, dtype=float)
    rng = np.random.default_rng(seed)
    sky_rows = int(height * 0.35)
    out = np.zeros((height, width, len(wl)))
    d65, a = _lit(wl, "D65", lux), _lit(wl, "A", lux)
    sky_tex = 1.0 + 0.04 * _noise((sky_rows, width), 1.4, rng)        # a sky varies a little across, as clouds do
    for r in range(sky_rows):
        t = r / max(sky_rows - 1, 1)
        out[r] = ((1 - 0.4 * t) * d65 + 0.4 * t * a)[None, :] * (0.35 + 0.25 * t) * sky_tex[r][:, None] / np.pi
    gh = height - sky_rows
    veg = 0.04 + 0.08 * spectra.gaussian_band(wl, 550.0, 70.0) + 0.40 / (1 + np.exp(-(wl - 715.0) / 12.0))
    soil = 0.08 + 0.27 * (wl - wl[0]) / (wl[-1] - wl[0])
    rock = np.full(len(wl), 0.30)
    water = 0.03 + 0.05 * spectra.gaussian_band(wl, 470.0, 80.0)
    mats = np.stack([veg, soil, rock, water])
    field = _noise((gh, width), 1.6, rng)
    q = np.quantile(field, [0.15, 0.55, 0.8])
    idx = np.digitize(field, q)
    rho = mats[[1, 0, 2, 3]][idx]
    tex = 1.0 + 0.25 * _noise((gh, width), 1.0, rng)
    shade = 0.55 + 0.45 * (_noise((gh, width), 2.2, rng) > -0.3)
    sun = 0.5 * a + 0.5 * d65
    yy, xx = np.mgrid[0:gh, 0:width]
    shadow = (xx - 0.55 * width) ** 2 / (0.22 * width) ** 2 + (yy - 0.6 * gh) ** 2 / (0.25 * gh) ** 2 < 1.0
    light = np.where(shadow[..., None], 0.2 * d65, sun * shade[..., None])
    paint = np.clip(rho * tex[..., None], 0.0, 1.0)
    out[sky_rows:] = paint * light / np.pi
    if truths:
        R = np.full(out.shape, np.nan)
        E = np.full(out.shape, np.nan)
        R[sky_rows:] = paint
        E[sky_rows:] = light
        surf = np.zeros((height, width), bool)
        surf[sky_rows:] = True
        return out, _truths(R, E, surf)
    return out


def load_npz(path):
    """A measured or prepared scene: an .npz with 'radiance' (H, W, n) and 'wavelengths_nm' (n,)."""
    z = np.load(path)
    return z["radiance"], z["wavelengths_nm"]


def gap_ring(wl, gap_arcmin=12.0, pixel_arcmin=1.5, radius_deg=2.0, inducer_arcmin=0.0, lux=250.0,
             surround_centre_nm=600.0, truths=False):
    """A SYNTHETIC test of how a colour reaches into a closed region: a grey disc of radius_deg, a dark ring just outside it
    (width a tenth of the radius, reflectance e^-3 of the disc's, natural log 3 below) with ONE gap at the top of width
    gap_arcmin (0 for none), and a surround of the disc's luminance carrying a desaturated orange (a smooth reflectance
    band centred at surround_centre_nm, scaled to the disc's luminance). With inducer_arcmin > 0, an orange line of that
    width runs just inside the dark ring (a coloured inner border). Under D65 at lux. Returns radiance (H, W, n); with
    truths=True also the scene's truths plus 'disc' and 'gap' masks, so a model's fill can be scored inside the disc by
    distance from the gap. The widths of the ring and the gaps follow a gap-test design of ratios 1:2:4:8 (gaps of 6, 12,
    24, 48 arcmin at a 2 deg radius); the ring's darkness, the hue and the inducer width are choices, stated here."""
    wl = np.asarray(wl, dtype=float)
    e = _lit(wl, "D65", lux)
    cmf = data.cmf_xyz(wl)
    r_px = radius_deg * 60.0 / pixel_arcmin
    ring_px = 0.1 * r_px
    half = int(np.ceil(r_px * 1.35))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    rad = np.hypot(xx, yy)
    disc = rad <= r_px
    ring = (rad > r_px) & (rad <= r_px + ring_px)
    # the gap: an arc of the ring at the top (y up = negative row) whose chord is gap_arcmin wide
    # (a half-pixel shift so an even number of pixels makes the width exact)
    in_gap_cols = np.abs(xx + 0.5) * pixel_arcmin < gap_arcmin / 2.0
    gap = ring & (yy < 0) & in_gap_cols if gap_arcmin > 0 else np.zeros_like(ring)
    grey = np.full(len(wl), 0.5)
    band = smooth_reflectance(wl, surround_centre_nm, 80.0, 0.0, 1.0)
    y_grey = float(spectra.integrate(wl, grey * e, cmf[:, 1]))
    # desaturated: half grey, half band, scaled to the disc's luminance
    orange = 0.5 * grey + 0.5 * band
    orange = orange * y_grey / float(spectra.integrate(wl, orange * e, cmf[:, 1]))
    rho = np.empty(rad.shape + (len(wl),))
    rho[...] = orange
    rho[disc] = grey
    rho[ring & ~gap] = grey * np.exp(-3.0)
    if inducer_arcmin > 0:
        ind = (rad > r_px - inducer_arcmin / pixel_arcmin) & (rad <= r_px) & ~(
            (yy < 0) & in_gap_cols if gap_arcmin > 0 else np.zeros_like(rad, bool))
        rho[ind] = orange
    rad_out = rho * e / np.pi
    if truths:
        t = _truths(rho, np.broadcast_to(e, rho.shape), np.ones(rad.shape, bool))
        t["disc"] = disc
        t["gap"] = gap
        return rad_out, t
    return rad_out
