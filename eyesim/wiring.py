"""Optional route: the retina's wiring from cone catches to ganglion cells (a first version: static, one frame).

Stages, with the published numbers each uses (macaque values marked so; human otherwise):
1. Adapted cone signal, per cone class: u = (E - Ebar) / (Ebar + I0), I0 = 4500 isomerisations/s, the background at
   which cone gain halves (Angueyra and Rieke 2013, macaque), when catches are absolute; with relative catches, plain
   cone contrast (E - Ebar) / Ebar. Ebar is the class's mean over the mosaic (a first-version choice: adaptation is
   cone-type specific, Lee and others 1999, macaque).
2. Cell lattices (Watson 2014, J Vis 14(7):15, human): total ganglion-cell receptive-field density
   d_gf(r) = d_gf(0) [a (1 + r / r2)^-2 + (1 - a) exp(-r / re)], d_gf(0) = 2 x 14804.6 / f0 cells/deg^2 with f0 = 1/1.12,
   temporal meridian a 0.9851, r2 1.058, re 22.14 (r in deg); midget fraction f(r) = f0 / (1 + r / 41.03); ON and OFF
   midgets each half of f d_gf. Parasol ON and OFF each half of 8 percent of d_gf (Silveira and Perry 1991, macaque);
   small bistratified 1 percent of d_gf (Dacey 1993, macaque). Each lattice is a relaxed lattice at its density.
3. Centres: a midget's centre is its nearest single cone where Wool and others 2018's dendritic radius
   D(x) = 0.002738 x^1.327 mm (x in mm, macaque) is below the cone radius 3.995 exp(0.0163 x) - 3.149 exp(-1.288 x) um
   (Packer and others 1989, macaque), else a Gaussian of 1/e radius D over L and M (ON) or L, M and S (OFF). Parasol
   centres: a Gaussian of twice the midget radius (Croner and Kaplan 1995, macaque), L and M only. Small bistratified:
   S-ON over S cones within 1.1 times the parasol radius (Dacey 1993), at least the local S spacing [a first-version
   choice, so a cell always reaches an S cone], against LM-OFF over L and M with radius r_S / 0.92 (Crook and others
   2009, macaque), weights S:LM 1.09.
4. Surrounds (horizontal cells, mixed L and M): Gaussians of 6.0 (midget) and 7.2 (parasol) times the centre radius,
   integrated surround over centre 0.45 and 0.39 (Croner and Kaplan 1995 Table 1 as Casile and others 2019 reproduce it,
   macaque). Small bistratified cells have no extra surround (Crook and others 2009).
5. Generator g = centre - surround; parasol gain 4.7 times midget (the same table).
6. Output: Naka-Rushton r = b + R_max [s g]_+ / ([s g]_+ + C50), s +1 for ON and -1 for OFF; chromatic midget R_max 86.6,
   C50 0.327, b 0.83; parasol 144, 0.313, 2.3 (Wool and others 2018, macaque, in vitro); small bistratified with the
   midget values and b 22 (Crook and others 2009). Additive Gaussian noise of sigma_r (free; 0 by default).
"""
import numpy as np

from eyesim import mosaic, retina_mosaic as RM

try:
    from scipy.spatial import cKDTree as _Tree
except Exception:  # pragma: no cover
    _Tree = None

I0 = 4500.0
NR = {"midget": (86.6, 0.327, 0.83), "parasol": (144.0, 0.313, 2.3), "sbc": (86.6, 0.327, 22.0)}


def watson_dgf(r_deg):
    """Total ganglion-cell receptive-field density (cells/deg^2), temporal meridian (Watson 2014, eq. 4)."""
    f0 = 1.0 / 1.12
    d0 = 2.0 * 14804.6 / f0
    a, r2, re = 0.9851, 1.058, 22.14
    r = np.asarray(r_deg, dtype=float)
    return d0 * (a * (1 + r / r2) ** -2 + (1 - a) * np.exp(-r / re))


def midget_density(r_deg):
    """ON (or OFF) midget density: half of f(r) d_gf (Watson 2014 eqs. 7 and 8)."""
    f0 = 1.0 / 1.12
    return 0.5 * f0 / (1 + np.asarray(r_deg, dtype=float) / 41.03) * watson_dgf(r_deg)


def dendritic_radius_mm(x_mm):
    return 0.002738 * np.maximum(np.asarray(x_mm, dtype=float), 1e-6) ** 1.327


def cone_radius_mm(x_mm):
    x = np.asarray(x_mm, dtype=float)
    return 1e-3 * (3.995 * np.exp(0.0163 * x) - 3.149 * np.exp(-1.288 * x))


def adapted(catch, typ, absolute, background=None):
    """Adapted cone signals; background (3,) gives each class's adapting catch (else the class's mean over the mosaic)."""
    u = np.zeros(len(catch))
    for k in (0, 1, 2):
        m = typ == k
        if np.any(m):
            eb = float(np.mean(catch[m])) if background is None else float(background[k])
            u[m] = (catch[m] - eb) / ((eb + I0) if absolute else max(eb, 1e-30))
    return u


def _pool(tree, xy_mm, u, typ, centre_mm, radius_mm, allowed, weight_sum):
    """Gaussian pool (1/e radius) of u over cones of the allowed types around centre, weights summing to weight_sum."""
    idx = tree.query_ball_point(centre_mm, 3.0 * radius_mm)
    idx = [i for i in idx if typ[i] in allowed]
    if not idx:
        d, i = tree.query(centre_mm, k=min(8, len(typ)))
        idx = [j for j in np.atleast_1d(i) if typ[j] in allowed][:1]
        if not idx:
            return 0.0
    idx = np.asarray(idx)
    d2 = np.sum((xy_mm[idx] - centre_mm) ** 2, axis=1)
    w = np.exp(-d2 / radius_mm ** 2)
    return weight_sum * float(np.sum(w * u[idx]) / max(np.sum(w), 1e-30))


HUMAN_FOVEA_FRACTIONS = {"parasol_fraction": 26 / 599, "sbc_fraction": 12 / 599}   # Kim et al. 2026, a human foveal volume


def run(cone_xy_deg, cone_type, cone_catch, absolute=False, rho_midget=0.45, rho_parasol=0.39, sbc_lm_scale=1 / 0.92,
        sigma_r=0.0, seed=0, background=None, parasol_fraction=0.08, sbc_fraction=0.01):
    """The circuits on one frame. Returns {class: dict(xy_deg, g, r)} for 'midget_on', 'midget_off', 'parasol_on',
    'parasol_off', 'sbc', plus 'u' (the adapted cone signals). rho_* = 0 removes the surrounds (the pH-buffer test).
    parasol_fraction and sbc_fraction are shares of the total ganglion cell density (Watson 2014, eq. 4); the defaults
    are single numbers for the central retina from macaque (parasol about 8 percent, Silveira and Perry 1991; small
    bistratified about 1 percent, Dacey 1993). The human fovea's counts (Kim et al. 2026: 26 parasol and 12 small
    bistratified of 599 ganglion cells) are HUMAN_FOVEA_FRACTIONS."""
    rng = np.random.default_rng(seed)
    xy_deg = np.asarray(cone_xy_deg, dtype=float)
    typ = np.asarray(cone_type)
    sgn = lambda v: np.sign(v) * RM.deg_to_mm(np.abs(v))
    xy_mm = np.column_stack([sgn(xy_deg[:, 0]), sgn(xy_deg[:, 1])])
    tree = _Tree(xy_mm)
    u = adapted(np.asarray(cone_catch, dtype=float), typ, absolute, background)
    region = (xy_deg[:, 0].min(), xy_deg[:, 0].max(), xy_deg[:, 1].min(), xy_deg[:, 1].max())
    out = {"u": u}
    s_xy = xy_mm[typ == 2]
    s_tree = _Tree(s_xy) if len(s_xy) > 1 else None

    def cells(density):
        return mosaic.relaxed_lattice(density, region, seed=int(rng.integers(1 << 30)))

    def place(cxy_deg):
        return np.column_stack([sgn(cxy_deg[:, 0]), sgn(cxy_deg[:, 1])])

    for name, dens, sign in (("midget_on", midget_density, +1), ("midget_off", midget_density, -1)):
        cxy = cells(dens)
        cmm = place(cxy)
        g = np.zeros(len(cxy))
        allowed_c = (0, 1) if sign > 0 else (0, 1, 2)
        for k, c in enumerate(cmm):
            x = float(np.hypot(*c))
            D, rc = float(dendritic_radius_mm(x)), float(cone_radius_mm(x))
            if D < rc:
                d, i = tree.query(c, k=4)
                i = [j for j in np.atleast_1d(i) if typ[j] in allowed_c][:1]
                centre = float(u[i[0]]) if i else 0.0
                r_c = rc
            else:
                centre = _pool(tree, xy_mm, u, typ, c, D, allowed_c, 1.0)
                r_c = D
            surround = _pool(tree, xy_mm, u, typ, c, 6.0 * r_c, (0, 1), rho_midget) if rho_midget > 0 else 0.0
            g[k] = centre - surround
        R, C50, b = NR["midget"]
        r = b + R * np.maximum(sign * g, 0) / (np.maximum(sign * g, 0) + C50) + sigma_r * rng.normal(size=len(g))
        out[name] = {"xy_deg": cxy, "g": g, "r": r}
    for name, sign in (("parasol_on", +1), ("parasol_off", -1)):
        cxy = cells(lambda r: 0.5 * parasol_fraction * watson_dgf(r))
        cmm = place(cxy)
        g = np.zeros(len(cxy))
        for k, c in enumerate(cmm):
            x = float(np.hypot(*c))
            r_c = 2.0 * max(float(dendritic_radius_mm(x)), float(cone_radius_mm(x)))
            centre = _pool(tree, xy_mm, u, typ, c, r_c, (0, 1), 1.0)
            surround = _pool(tree, xy_mm, u, typ, c, 7.2 * r_c, (0, 1), rho_parasol) if rho_parasol > 0 else 0.0
            g[k] = 4.7 * (centre - surround)
        R, C50, b = NR["parasol"]
        r = b + R * np.maximum(sign * g, 0) / (np.maximum(sign * g, 0) + C50) + sigma_r * rng.normal(size=len(g))
        out[name] = {"xy_deg": cxy, "g": g, "r": r}
    cxy = cells(lambda r: sbc_fraction * watson_dgf(r))
    cmm = place(cxy)
    g = np.zeros(len(cxy))
    for k, c in enumerate(cmm):
        x = float(np.hypot(*c))
        r_p = 2.0 * max(float(dendritic_radius_mm(x)), float(cone_radius_mm(x)))
        r_s = 1.1 * r_p
        if s_tree is not None:
            r_s = max(r_s, float(s_tree.query(c, k=2)[0][-1]))
        s_on = _pool(tree, xy_mm, u, typ, c, r_s, (2,), 1.0)
        lm_off = _pool(tree, xy_mm, u, typ, c, r_s * sbc_lm_scale, (0, 1), 1.0)
        g[k] = 1.09 * s_on - lm_off
    R, C50, b = NR["sbc"]
    r = b + R * np.maximum(g, 0) / (np.maximum(g, 0) + C50) + sigma_r * rng.normal(size=len(g))
    out["sbc"] = {"xy_deg": cxy, "g": g, "r": r}
    return out
