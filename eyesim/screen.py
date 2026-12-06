"""Stage 2, the screen simulator: any input collapsed onto a chosen screen, out as the spectral radiance reaching the eye.

A Screen is its primaries' spectra at full drive (absolute radiance), its black (the light at zero drive), its transfer
function and bit depth, its subpixel layout, and its reflection of the room's light. Inputs it takes:
- encoded content (H, W, 3) in [0, 1] in a named colour space (bt709/srgb, p3d65, bt2020) and transfer function;
- a spectral scene (H, W, n) in W sr^-1 m^-2 nm^-1, matched colorimetrically (CIE 1931 2 degree) onto the screen.
"""
import numpy as np

from eyesim import data, spectra

# Chromaticities of the standard content colour spaces (ITU-R BT.709, SMPTE EG 432-1 P3-D65, ITU-R BT.2020); white D65.
SPACES = {
    "bt709": ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060), (0.3127, 0.3290)),
    "p3d65": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060), (0.3127, 0.3290)),
    "bt2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046), (0.3127, 0.3290)),
}
SPACES["srgb"] = SPACES["bt709"]


# ---------------------------------------------------------------- transfer functions (signal V in [0, 1])

def srgb_to_linear(v):
    """IEC 61966-2-1 decoding, relative linear light in [0, 1]."""
    v = np.asarray(v, dtype=float)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1.0 / 2.4) - 0.055)


def bt1886_to_luminance(v, lw, lb):
    """ITU-R BT.1886 EOTF: L = a max(V + b, 0)^2.4 in cd/m^2, from the screen's white lw and black lb."""
    g = 2.4
    a = (lw ** (1 / g) - lb ** (1 / g)) ** g
    b = lb ** (1 / g) / (lw ** (1 / g) - lb ** (1 / g))
    return a * np.maximum(np.asarray(v, dtype=float) + b, 0.0) ** g


def luminance_to_bt1886(l, lw, lb):
    g = 2.4
    a = (lw ** (1 / g) - lb ** (1 / g)) ** g
    b = lb ** (1 / g) / (lw ** (1 / g) - lb ** (1 / g))
    return np.clip((np.maximum(np.asarray(l, dtype=float), 0.0) / a) ** (1 / g) - b, 0.0, 1.0)


_PQ = dict(m1=2610 / 16384, m2=2523 / 4096 * 128, c1=3424 / 4096, c2=2413 / 4096 * 32, c3=2392 / 4096 * 32)


def pq_to_luminance(v):
    """SMPTE ST 2084 EOTF: absolute luminance in cd/m^2 (0 to 10000)."""
    p = np.clip(np.asarray(v, dtype=float), 0.0, 1.0) ** (1 / _PQ["m2"])
    return 10000.0 * (np.maximum(p - _PQ["c1"], 0.0) / (_PQ["c2"] - _PQ["c3"] * p)) ** (1 / _PQ["m1"])


def luminance_to_pq(l):
    y = np.clip(np.asarray(l, dtype=float) / 10000.0, 0.0, 1.0) ** _PQ["m1"]
    return ((_PQ["c1"] + _PQ["c2"] * y) / (1 + _PQ["c3"] * y)) ** _PQ["m2"]


_HLG = dict(a=0.17883277, b=0.28466892, c=0.55991073)


def hlg_to_scene_linear(v):
    """ITU-R BT.2100 HLG inverse OETF: scene linear light in [0, 1]."""
    v = np.asarray(v, dtype=float)
    return np.where(v <= 0.5, v * v / 3.0, (np.exp((v - _HLG["c"]) / _HLG["a"]) + _HLG["b"]) / 12.0)


def scene_linear_to_hlg(e):
    e = np.clip(np.asarray(e, dtype=float), 0.0, 1.0)
    return np.where(e <= 1 / 12, np.sqrt(3 * e), _HLG["a"] * np.log(np.maximum(12 * e - _HLG["b"], 1e-12)) + _HLG["c"])


def hlg_system_gamma(lw):
    """BT.2100's nominal system gamma for a display of peak lw (1.2 at 1000 cd/m^2)."""
    return 1.2 + 0.42 * np.log10(lw / 1000.0)


# ---------------------------------------------------------------- colorimetry helpers

def rgb_to_xyz_matrix(prim):
    """3x3 matrix from linear RGB (white = 1, 1, 1 -> Y = 1) to XYZ for chromaticities ((xr,yr),(xg,yg),(xb,yb),(xw,yw))."""
    (xr, yr), (xg, yg), (xb, yb), (xw, yw) = prim
    P = np.array([[xr / yr, xg / yg, xb / yb], [1, 1, 1], [(1 - xr - yr) / yr, (1 - xg - yg) / yg, (1 - xb - yb) / yb]])
    W = np.array([xw / yw, 1.0, (1 - xw - yw) / yw])
    return P * np.linalg.solve(P, W)


class Screen:
    """A display. primaries (n, k): spectral radiance of each channel at full drive (absolute, W sr^-1 m^-2 nm^-1);
    black (n,): radiance at zero drive; eotf: 'srgb', 'bt1886', 'pq', 'hlg' or 'linear'; bits: signal quantisation;
    layout: subpixel layout ('none', 'rgb_stripe', 'bgr_stripe', 'pentile_rgbg', 'delta'); reflectance: fraction of the
    room's light the faceplate sends back diffusely (scalar or (n,)); name: a label."""

    def __init__(self, wl, primaries, black=None, eotf="srgb", bits=8, layout="none", reflectance=0.0, name="screen",
                 channel_names=("r", "g", "b")):
        self.wl = np.asarray(wl, dtype=float)
        self.primaries = np.asarray(primaries, dtype=float)
        self.black = np.zeros_like(self.wl) if black is None else np.asarray(black, dtype=float)
        self.eotf, self.bits, self.layout, self.name = eotf, bits, layout, name
        self.reflectance = reflectance
        self.channel_names = tuple(channel_names)
        cmf = data.cmf_xyz(self.wl)
        self.xyz_of_primaries = spectra.KM * spectra.integrate(self.wl, self.primaries.T, cmf)   # (k, 3), cd/m^2 units
        self.xyz_black = spectra.KM * spectra.integrate(self.wl, self.black, cmf)
        self.peak = float(self.xyz_of_primaries[:3, 1].sum() + self.xyz_black[1])

    # -- drive

    def quantise(self, v):
        if not self.bits:
            return np.clip(v, 0.0, 1.0)
        q = 2 ** self.bits - 1
        return np.round(np.clip(v, 0.0, 1.0) * q) / q

    def signal_to_linear(self, v):
        """Signal (..., 3) to each channel's linear drive in [0, 1] (fraction of the channel's full radiance)."""
        v = self.quantise(np.asarray(v, dtype=float))
        if self.eotf == "srgb":
            return srgb_to_linear(v)
        if self.eotf == "linear":
            return v
        lb = float(self.xyz_black[1])
        if self.eotf == "bt1886":
            return np.clip((bt1886_to_luminance(v, self.peak, lb) - lb) / (self.peak - lb), 0.0, 1.0)
        if self.eotf == "pq":
            return np.clip(pq_to_luminance(v) / self.peak, 0.0, 1.0)
        if self.eotf == "hlg":
            e = hlg_to_scene_linear(v)
            ys = e @ np.array([0.2627, 0.6780, 0.0593])          # BT.2100 luminance weights of the scene light
            g = hlg_system_gamma(self.peak)
            return np.clip(e * (np.maximum(ys, 1e-12) ** (g - 1.0))[..., None], 0.0, 1.0)
        raise ValueError("unknown eotf " + self.eotf)

    def linear_to_signal(self, lin):
        lin = np.clip(np.asarray(lin, dtype=float), 0.0, 1.0)
        if self.eotf == "srgb":
            return linear_to_srgb(lin)
        if self.eotf == "linear":
            return lin
        lb = float(self.xyz_black[1])
        if self.eotf == "bt1886":
            return luminance_to_bt1886(lb + lin * (self.peak - lb), self.peak, lb)
        if self.eotf == "pq":
            return luminance_to_pq(lin * self.peak)
        if self.eotf == "hlg":
            # invert the OOTF approximately by its luminance, then the OETF
            g = hlg_system_gamma(self.peak)
            yd = lin @ np.array([0.2627, 0.6780, 0.0593])
            ys = np.maximum(yd, 1e-12) ** (1.0 / g)
            e = lin * (ys / np.maximum(yd, 1e-12))[..., None]
            return scene_linear_to_hlg(e)
        raise ValueError("unknown eotf " + self.eotf)

    # -- inputs

    def drive_for_xyz(self, xyz, clip="clip"):
        """Linear drive (..., 3) that reproduces absolute XYZ (cd/m^2) on this screen; out-of-gamut drive is clipped."""
        M = self.xyz_of_primaries[:3].T                       # XYZ = M @ drive
        d = np.linalg.solve(M, (np.asarray(xyz, dtype=float) - self.xyz_black).reshape(-1, 3).T).T.reshape(np.shape(xyz))
        return np.clip(d, 0.0, 1.0) if clip == "clip" else d

    def show_content(self, rgb_signal, space="srgb", content_eotf="srgb", content_white_nits=None, ambient=None):
        """Encoded content (H, W, 3) in [0, 1] -> radiance reaching the eye (H', W', n). The content is decoded in its own
        space, matched in XYZ onto this screen (its white placed at content_white_nits, default this screen's peak), then
        re-encoded with this screen's transfer function and bit depth, as a player would."""
        dec = {"srgb": srgb_to_linear, "linear": lambda v: np.asarray(v, dtype=float)}[content_eotf]
        lin = dec(np.asarray(rgb_signal, dtype=float))
        white = self.peak if content_white_nits is None else content_white_nits
        xyz = lin @ (rgb_to_xyz_matrix(SPACES[space]).T * white)
        return self.show_xyz(xyz, ambient)

    def show_scene(self, radiance, exposure="white", ambient=None):
        """A spectral scene (H, W, n) on this screen's grid, matched colorimetrically. exposure 'absolute' keeps cd/m^2;
        'white' scales the scene's highest luminance to the screen's peak."""
        cmf = data.cmf_xyz(self.wl)
        xyz = spectra.KM * spectra.integrate(self.wl, radiance, cmf)
        if exposure == "white":
            xyz = xyz * (self.peak / max(float(xyz[..., 1].max()), 1e-12))
        return self.show_xyz(xyz, ambient)

    def show_xyz(self, xyz, ambient=None):
        drive = self.drive_for_xyz(xyz)
        sig = self.linear_to_signal(drive)
        lin = self.signal_to_linear(sig)
        return self.emit(lin, ambient)

    # -- emission

    def emit(self, lin, ambient=None):
        """Linear drive (H, W, 3) -> spectral radiance at the eye (H', W', n), with the subpixel layout (H' = u H) and the
        faceplate's reflection of the room. ambient: None or (illuminance_lux, relative spectrum (n,))."""
        lin = np.asarray(lin, dtype=float)
        if self.layout == "none":
            out = lin @ self.primaries[:, :3].T + self.black
        else:
            out = self._subpixels(lin)
        if ambient is not None and np.any(np.asarray(self.reflectance) > 0):
            lux, rel = ambient
            cmf = data.cmf_xyz(self.wl)
            rel = np.asarray(rel, dtype=float)
            e = rel * lux / (spectra.KM * spectra.integrate(self.wl, rel, cmf[:, 1]))   # spectral irradiance W m^-2 nm^-1
            out = out + np.asarray(self.reflectance) * e / np.pi
        return out

    def _subpixels(self, lin):
        """Each pixel drawn as its subpixels on a u x u grid; a subpixel emits only its channel, scaled so the pixel's mean
        radiance is unchanged. Layouts: rgb_stripe / bgr_stripe (three columns), pentile_rgbg (R G / B G on a 2 x 2,
        pixels pairing alternately), delta (triads offset row by row)."""
        H, W, _ = lin.shape
        P = self.primaries[:, :3]
        if self.layout in ("rgb_stripe", "bgr_stripe"):
            u = 3
            order = (0, 1, 2) if self.layout == "rgb_stripe" else (2, 1, 0)
            out = np.zeros((H * u, W * u, len(self.wl)))
            for j, ch in enumerate(order):
                out[:, j::u, :] = np.repeat(np.repeat(lin[..., ch:ch + 1], u, 0), 1, 1).repeat(1, 1) * P[:, ch] * u
            return out + self.black
        if self.layout == "pentile_rgbg":
            u = 2
            out = np.zeros((H * u, W * u, len(self.wl)))
            g = np.repeat(np.repeat(lin[..., 1:2], u, 0), u, 1)
            out[0::2, 1::2] = g[0::2, 1::2] * P[:, 1] * 2
            out[1::2, 0::2] = g[1::2, 0::2] * P[:, 1] * 2
            r = np.repeat(np.repeat(lin[..., 0:1], u, 0), u, 1)
            b = np.repeat(np.repeat(lin[..., 2:3], u, 0), u, 1)
            out[0::2, 0::2] = r[0::2, 0::2] * P[:, 0] * 4
            out[1::2, 1::2] = b[1::2, 1::2] * P[:, 2] * 4
            return out + self.black
        if self.layout == "delta":
            u = 3
            out = np.zeros((H * u, W * u, len(self.wl)))
            big = np.repeat(np.repeat(lin, u, 0), u, 1)
            cols = np.arange(W * u)
            for r in range(H * u):
                shift = (r // u) % 2
                ch = (cols + shift) % 3
                for c in range(3):
                    m = ch == c
                    out[r, m] = big[r, m, c:c + 1] * P[:, c] * 3
            return out + self.black
        raise ValueError("unknown layout " + self.layout)


def synthetic_screen(wl, peaks=(615.0, 535.0, 455.0), fwhms=(30.0, 35.0, 25.0), white="D65", peak_nits=100.0,
                     black_nits=0.0, eotf="srgb", bits=8, layout="none", reflectance=0.0, name="synthetic"):
    """A screen with Gaussian primaries (SYNTHETIC: for tests and examples, not a measured display), scaled so full drive
    gives the white's chromaticity at peak_nits; black is the white's spectrum at black_nits."""
    wl = np.asarray(wl, dtype=float)
    shapes = np.stack([spectra.gaussian_band(wl, p, f) for p, f in zip(peaks, fwhms)], axis=1)
    cmf = data.cmf_xyz(wl)
    xyz_each = spectra.KM * spectra.integrate(wl, shapes.T, cmf)            # (3, 3)
    w = data.illuminant(white, wl)
    xyz_w = spectra.integrate(wl, w, cmf)
    xyz_w = xyz_w / xyz_w[1] * peak_nits
    scale = np.linalg.solve(xyz_each.T, xyz_w)
    prim = shapes * scale
    white_spec = prim.sum(axis=1)
    black = white_spec * (black_nits / peak_nits)
    return Screen(wl, prim, black, eotf, bits, layout, reflectance, name)


def measured_screen(name, wl, peak_nits, black_nits=0.0, eotf="srgb", bits=8, layout="none", reflectance=0.0):
    """A screen from data/displays/<name>.csv (each channel's measured spectrum; any scale): the channels are scaled
    together so that full drive of the first three gives peak_nits."""
    prim, names = data.display_primaries(name, wl)
    cmf = data.cmf_xyz(wl)
    y = spectra.KM * spectra.integrate(wl, prim[:, :3].sum(axis=1), cmf[:, 1])
    prim = prim * (peak_nits / y)
    black = prim[:, :3].sum(axis=1) * (black_nits / peak_nits)
    return Screen(wl, prim, black, eotf, bits, layout, reflectance, name, tuple(names))
