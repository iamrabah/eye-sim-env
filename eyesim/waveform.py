"""Stage 5, the output panel: a waveform scope in the manner of a colour grader's waveform (the image's columns across,
the value up, traces as glowing density on black, a graticule), where the value is the perceived lightness a model
returns and the traces are drawn in spectral colours: each sample's weight is split over spectral bands by its own
spectrum, and each band is drawn in the colour of that band of the spectrum. A white-looking trace has light from the
whole spectrum; a red trace's lightness comes from the long wavelengths. The band colours are balanced so that an even
spectrum draws white.
"""
import numpy as np

from eyesim import data, png, spectra


def band_colours(wl, edges_nm):
    """The display colour (sRGB, 0..1) of each band of the spectrum: the band's own light rendered in sRGB, its negative
    (out-of-gamut) parts clipped, then brightened to full scale."""
    from eyesim.screen import linear_to_srgb, rgb_to_xyz_matrix, SPACES
    cmf = data.cmf_xyz(wl)
    m = np.linalg.inv(rgb_to_xyz_matrix(SPACES["bt709"]))
    cols = []
    for a, b in zip(edges_nm[:-1], edges_nm[1:]):
        s = ((wl >= a) & (wl < b)).astype(float)
        xyz = spectra.integrate(wl, s, cmf)
        rgb = np.maximum(m @ (xyz / max(xyz[1], 1e-12)), 0.0)    # out-of-gamut parts clipped: the band keeps its hue
        rgb = rgb / max(rgb.max(), 1e-12)
        cols.append(linear_to_srgb(rgb))
    return np.array(cols)


def band_weights(radiance, wl, edges_nm, by="energy"):
    """Each pixel's share of its light in each band (..., K), from its spectrum: by 'energy' (the radiance in the band,
    the default: the trace shows the spectral content) or by 'luminance' (the band's share of the luminance)."""
    cmf = data.cmf_xyz(wl)
    w = []
    for a, b in zip(edges_nm[:-1], edges_nm[1:]):
        m = ((wl >= a) & (wl < b)).astype(float)
        w.append(spectra.integrate(wl, radiance, (cmf[:, 1] if by == "luminance" else 1.0) * m))
    w = np.stack(w, axis=-1)
    return w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-30)


def balanced_colours(colours):
    """Band colours scaled per channel so that an even spread over all bands draws white (1, 1, 1): a flat spectrum's
    trace is white, as a luma trace is, and a narrow band's trace keeps its own hue."""
    c = np.asarray(colours, dtype=float)
    return c / np.maximum(c.sum(axis=0, keepdims=True), 1e-12) * len(c)


def _blur(img, sigma):
    h, w = img.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    G = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., k]) * G)) for k in range(img.shape[2])], axis=-1)


def render(columns01, values, weights, colours, value_range=(0.0, 100.0), size=(512, 1024), brightness=1.0,
           graticule=(0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100), mode="overlay", col_span01=None):
    """The panel image (H, W, 3) in [0, 1], drawn like a colour grader's waveform scope: a black scope in a dark window,
    dim graticule lines with grey labels at the left, and traces as phosphor: every sample adds light where it lands
    (split between the two nearest rows), the sum is mapped so that sparse traces stay visible and dense ones saturate,
    and a two-scale glow is added.
    columns01 (N,): each sample's horizontal place in [0, 1) (its image column, or its cone's x);
    values (N,): the perceived lightness; weights (N, K): its share in each spectral band; colours (K, 3).
    mode 'overlay' draws all bands on one scope; 'parade' gives each band its own lane, side by side.
    col_span01: the width of one sample's column in [0, 1] (1 / image width), so narrow images draw continuous traces.
    brightness: the scope's intensity control (1 = default)."""
    Hp, Wp = size
    left, top, bottom, right = 40, 12, 12, 12
    h, w = Hp - top - bottom, Wp - left - right
    lo, hi = value_range
    v = (np.asarray(values, dtype=float) - lo) / (hi - lo)
    ok = np.isfinite(v) & (v >= 0) & (v <= 1)
    c01 = np.asarray(columns01, dtype=float)[ok]
    v = v[ok]
    W8 = np.asarray(weights, dtype=float)[ok]
    K = W8.shape[1]
    canvas = np.zeros((h, w, 3))
    y = (1.0 - v) * (h - 1)
    r0 = np.clip(np.floor(y).astype(int), 0, h - 1)
    r1 = np.clip(r0 + 1, 0, h - 1)
    fr = y - np.floor(y)
    span = 0.0 if col_span01 is None else float(col_span01)

    def deposit(col0, sp, wk):
        hist = np.zeros((h, w))
        for o in range(sp):
            cc = np.clip(col0 + o, 0, w - 1)
            np.add.at(hist, (r0, cc), wk * (1.0 - fr) / sp)
            np.add.at(hist, (r1, cc), wk * fr / sp)
        return hist

    if mode == "parade":
        lane = w // K
        for k in range(K):
            sp = max(1, int(round(span * (lane - 2))))
            col0 = (k * lane + 1 + c01 * (lane - 2)).astype(int)
            canvas += deposit(col0, sp, W8[:, k])[..., None] * colours[k]
    else:
        sp = max(1, int(round(span * w)))
        col0 = (c01 * w).astype(int)
        for k in range(K):
            canvas += deposit(col0, sp, W8[:, k])[..., None] * colours[k]
    lum = canvas.max(axis=2)
    ref = float(np.quantile(lum[lum > 0], 0.99)) if np.any(lum > 0) else 1.0
    t = canvas / max(ref, 1e-12) * brightness
    trace = 1.0 - np.exp(-2.5 * np.power(np.maximum(t, 0.0), 0.6))
    scope = np.clip(trace + 0.45 * _blur(trace, 1.2) + 0.15 * _blur(trace, 4.0), 0.0, 1.0)
    img = np.full((Hp, Wp, 3), 0.10)
    img[top:top + h, left:left + w] = 0.0
    line, text = np.array([0.20, 0.20, 0.20]), np.array([0.62, 0.62, 0.62])
    for g in graticule:
        yy = top + int(round((1.0 - (g - lo) / (hi - lo)) * (h - 1)))
        img[yy, left:left + w] = line
        png.draw_text(img, "%d" % g, left - 6 - 6 * len("%d" % g), max(0, min(Hp - 7, yy - 3)), text)
    if mode == "parade":
        for k in range(1, K):
            img[top:top + h, left + k * (w // K)] = line
    region = img[top:top + h, left:left + w]
    img[top:top + h, left:left + w] = np.clip(region + scope, 0.0, 1.0)
    return img


def from_image(lightness, radiance, wl, edges_nm=None, **kw):
    """A panel for a model that returns lightness on the image grid (H, W), coloured by the radiance (H, W, n)."""
    if edges_nm is None:
        edges_nm = np.arange(380.0, 781.0, 25.0)
    L = np.asarray(lightness, dtype=float)
    H, W = L.shape
    cols = np.tile((np.arange(W) + 0.5) / W, H)
    wts = band_weights(radiance, wl, edges_nm).reshape(H * W, -1)
    kw.setdefault("col_span01", 1.0 / W)
    return render(cols, L.ravel(), wts, balanced_colours(band_colours(wl, edges_nm)), **kw)


def from_cones(lightness, cone_x_deg, cone_radiance, wl, x_range_deg, edges_nm=None, **kw):
    """A panel for a model that returns one lightness per cone (N,), placed by each cone's x and coloured by the radiance
    at the cone (N, n)."""
    if edges_nm is None:
        edges_nm = np.arange(380.0, 781.0, 25.0)
    x0, x1 = x_range_deg
    cols = (np.asarray(cone_x_deg, dtype=float) - x0) / (x1 - x0)
    wts = band_weights(cone_radiance, wl, edges_nm)
    return render(cols, lightness, wts, balanced_colours(band_colours(wl, edges_nm)), **kw)
