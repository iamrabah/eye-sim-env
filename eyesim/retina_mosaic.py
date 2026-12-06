"""A human cone mosaic from measured numbers: partial density-weighted Voronoi relaxation (Lloyd's method with a density
function, as in weighted Voronoi stippling) from a start drawn at the measured density, stopped early at the measured
regularity; S cones by a minimum-distance rule outside a central S-free disc; L and M by independent draws (clumping
optional).

Coordinates are millimetres on the retina from the point of peak cone density (x along the horizontal meridian, y
vertical), converted to degrees by theta = atan(R sin(s / R) / (R cos(s / R) + 5.095)), R = 11.06 mm (a schematic-eye
reconstruction fitted to printed millimetre and degree pairs; about 0.282 mm a degree near the fovea).

Measured numbers used (the table in data/ and the defaults below; sources in DATA-LICENCES.md):
- cone density against eccentricity: Curcio, Sloan, Kalina and Hendrickson 1990 (J Comp Neurol 292), the mean of four
  meridians read from its figure; a subject's own peak (98,200 to 324,100 cones/mm^2 across that paper's eyes) is set by
  a reshape that keeps the foveal count;
- S cones: none in a central disc about 100 um across; a ring above 2,000 S/mm^2 at 0.1 to 0.3 mm; 1,200 at 1 mm, 670 at
  3 mm, 500 at 4 mm; about 7 percent of cones beyond (Curcio, Allen, Sloan and others 1991, J Comp Neurol 312);
- L fraction 0.71 (an L:M of about 2.5:1, Hofer, Carroll, Neitz, Neitz and Williams 2005, J Neurosci 25).
The iteration count (12, with 60 raster samples a cone) meets the measured Voronoi sides and regularity in the foveal
gradient (sides 0.5/22.3/55.3/20.5/1.4 percent against 2/23/55/19/1; cone NNRI 8.24 near 0.35 mm against 7.9 to 11.5).
The S rule's d_min factor 0.35 is calibrated on one check (the S nearest-neighbour distance and NNRI near 0.35 mm: 13.6 to
15.4 um and 3.3 to 3.9 in Curcio 1991's Table 2); the other checks are not fitted.
"""
import os

import numpy as np

from eyesim import data, mosaic

R_EYE_MM, D_EYE_MM = 11.06, 5.095


def mm_to_deg(s_mm):
    s = np.asarray(s_mm, dtype=float)
    return np.degrees(np.arctan(R_EYE_MM * np.sin(s / R_EYE_MM) / (R_EYE_MM * np.cos(s / R_EYE_MM) + D_EYE_MM)))


def deg_to_mm(theta_deg):
    t = np.asarray(theta_deg, dtype=float)
    s = t * 0.282
    for _ in range(30):                      # Newton on mm_to_deg
        h = 1e-6
        f = mm_to_deg(s) - t
        d = (mm_to_deg(s + h) - mm_to_deg(s - h)) / (2 * h)
        s = s - f / d
    return s


def _table():
    path = os.path.join(data.DATA, "cone_density_mean4_mm.csv")
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    return arr[:, 0], arr[:, 1]


def rod_density_mm2(r_mm):
    """Rods per mm^2 at eccentricity r (mm): the table interpolated linearly (data/rod_density_mean4_mm.csv, Curcio,
    Sloan, Kalina and Hendrickson 1990, Fig. 9A, mean of four meridians; zero in the rod-free centre, where the text puts
    the first rods 100 to 200 um out)."""
    arr = np.loadtxt(os.path.join(data.DATA, "rod_density_mean4_mm.csv"), delimiter=",", skiprows=1)
    return np.interp(np.asarray(r_mm, dtype=float), arr[:, 0], arr[:, 1])


def cone_inner_diameter_um(r_mm):
    """A cone's inner-segment diameter (um) by eccentricity: 3.3 um where rods first intrude (100 to 200 um, taken at
    0.15 mm) and 4.5 um at 400 to 500 um (taken at 0.45 mm), linear between and constant outside (Curcio, Sloan, Kalina
    and Hendrickson 1990, as read in the mosaic survey). Used only to keep rods out of the cones' places."""
    return np.interp(np.asarray(r_mm, dtype=float), [0.15, 0.45], [3.3, 4.5])


def place_rods(m, rod_diameter_um=1.5, seed=0, ring_mm=0.02, candidates_per_rod=4, clear_rod_radius=False):
    """Rods in the gaps of a cone mosaic m (from generate): in each ring of ring_mm, as many rods as the table's density
    over the ring's area within the region, placed in random order where a rod overlaps neither a cone's inner segment
    nor another rod (a rod's centre outside every cone's inner segment; with clear_rod_radius the whole rod outside it,
    which the cone mosaic's rigid places leave almost no room for near the rod-free edge, where real cones deform). The
    cone's inner segment is cone_inner_diameter_um. rod_diameter_um is a choice: 1.5 um follows the one point on the page (at 400 to 500 um the cones are
    4.5 um, "three times larger than the rods"), held constant outward. Returns a dict with x_mm, y_mm, x_deg, y_deg and
    the inputs used."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = m["inputs"]["region_mm"]
    # the target count per ring: the density integrated over the ring's part of the region (a fine raster)
    step = 0.002
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    gr = np.hypot(gx, gy).ravel()
    ring = np.floor(gr / ring_mm).astype(int)
    want = np.bincount(ring, weights=rod_density_mm2(gr) * step * step)
    total = int(round(float(want.sum())))
    if total == 0:
        return {"x_mm": np.zeros(0), "y_mm": np.zeros(0), "x_deg": np.zeros(0), "y_deg": np.zeros(0),
                "inputs": dict(rod_diameter_um=rod_diameter_um, seed=seed)}
    # candidates with density proportional to the table's (a thinned uniform draw)
    dmax = float(rod_density_mm2(gr).max())
    n_c = max(candidates_per_rod * total, 1000)
    cx = rng.uniform(x0, x1, 4 * n_c)
    cy = rng.uniform(y0, y1, 4 * n_c)
    cr = np.hypot(cx, cy)
    keep = rng.uniform(size=cx.size) < rod_density_mm2(cr) / dmax
    cx, cy, cr = cx[keep][:n_c], cy[keep][:n_c], cr[keep][:n_c]
    # not inside a cone: farther from every cone centre than the two radii together
    cones = cKDTree(np.column_stack([m["x_mm"], m["y_mm"]]))
    dc, _ = cones.query(np.column_stack([cx, cy]))
    clear = dc * 1000.0 > 0.5 * (cone_inner_diameter_um(cr) + (rod_diameter_um if clear_rod_radius else 0.0))
    cx, cy, cr = cx[clear], cy[clear], cr[clear]
    # greedy in random order: a ring takes rods up to its count; rods do not overlap
    have = np.zeros_like(want)
    cell = rod_diameter_um / 1000.0
    grid = {}
    out = []
    for i in rng.permutation(cx.size):
        k = int(cr[i] // ring_mm)
        if k >= want.size or have[k] + 1 > want[k] + 0.5:
            continue
        gi, gj = int(cx[i] // cell), int(cy[i] // cell)
        near = False
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for (px, py) in grid.get((gi + di, gj + dj), ()):
                    if (px - cx[i]) ** 2 + (py - cy[i]) ** 2 < cell * cell:
                        near = True
                        break
                if near:
                    break
            if near:
                break
        if near:
            continue
        grid.setdefault((gi, gj), []).append((cx[i], cy[i]))
        out.append(i)
        have[k] += 1
    rx, ry = cx[out], cy[out]
    return {"x_mm": rx, "y_mm": ry,
            "x_deg": np.sign(rx) * mm_to_deg(np.abs(rx)), "y_deg": np.sign(ry) * mm_to_deg(np.abs(ry)),
            "inputs": dict(rod_diameter_um=rod_diameter_um, seed=seed, ring_mm=ring_mm, clear_rod_radius=clear_rod_radius)}


def cone_density_mm2(r_mm, peak=None, reshape_mm=0.1):
    """Cones per mm^2 at eccentricity r (mm): the table interpolated in log density; with a subject's peak, the table
    plus (peak - table peak) g(r), g(r) = exp(-(r / a)^2)(1 - (r / a)^2), which integrates to zero over the plane, so the
    foveal count is kept (a = reshape_mm, a choice)."""
    e, d = _table()
    r = np.asarray(r_mm, dtype=float)
    out = np.exp(np.interp(r, e, np.log(d)))
    if peak is not None:
        u = (r / reshape_mm) ** 2
        out = out + (peak - d[0]) * np.exp(-u) * (1 - u)
    return np.maximum(out, 1.0)


def s_density_mm2(r_mm, s_free_diameter_mm=0.1):
    """S cones per mm^2: 0 inside the S-free disc, rising to the ring (2,200 at 0.145 mm), 1,950 at 0.35 mm (the mean
    of 1,700 and 2,200 printed at 0.35 and 0.36 mm), 1,200 at 1 mm, 670 at 3 mm, 500 at 4 mm, linear between these
    points; beyond 4 mm 7 percent of the cone density. The ring's 2,200 is a value inside the printed bar (above 2,000)."""
    r = np.asarray(r_mm, dtype=float)
    pts = np.array([s_free_diameter_mm / 2, 0.145, 0.35, 1.0, 3.0, 4.0])
    val = np.array([0.0, 2200.0, 1950.0, 1200.0, 670.0, 500.0])
    out = np.interp(r, pts, val)
    out = np.where(r < s_free_diameter_mm / 2, 0.0, out)
    return np.where(r > 4.0, 0.07 * cone_density_mm2(r), out)


def generate(region_mm=(-0.3, 0.3, -0.3, 0.3), peak=None, iterations=12, l_fraction=0.71, clump_mm=0.0,
             s_free_diameter_mm=0.075, s_dmin_factor=0.35, raster_per_cone=60, seed=0):
    """A mosaic: dict with x_mm, y_mm, x_deg, y_deg, type (0 L, 1 M, 2 S) and the inputs used.

    s_free_diameter_mm is the input disc where the S density is zero; the nearest S cones then sit inside the density's
    rise, so the measured S-free zone (twice the distance to the nearest S cone) is wider than the input. Calibrated: an
    input of 0.075 mm gives a measured zone of 94.9 um on average over seeds 0 to 4 (83 to 115), against about 100 um in
    histology; an input of 0.1 mm gives 126.9 um."""
    rng = np.random.default_rng(seed)
    dens = lambda r: cone_density_mm2(r, peak)
    pts = mosaic.weighted_voronoi(dens, region_mm, iterations=iterations, raster_per_cone=raster_per_cone, seed=seed)
    r = np.hypot(pts[:, 0], pts[:, 1])
    typ = np.full(len(pts), -1)
    # S cones: in random order, a site becomes S if no S lies within d_min and its annulus has not reached its target
    ds = s_density_mm2(r, s_free_diameter_mm)
    target_share = ds / dens(r)
    ann = np.floor(r / 0.02).astype(int)
    want = np.bincount(ann, weights=target_share)
    have = np.zeros_like(want)
    s_sp = np.where(ds > 0, np.sqrt(2.0 / (np.sqrt(3.0) * np.maximum(ds, 1e-9))), np.inf)
    chosen = []
    tree_pts = []
    for i in rng.permutation(len(pts)):
        if ds[i] <= 0 or have[ann[i]] + 1 > want[ann[i]] + 0.5:
            continue
        if tree_pts:
            dd = np.hypot(*(np.asarray(tree_pts) - pts[i]).T)
            if np.any(dd < s_dmin_factor * s_sp[i]):
                continue
        chosen.append(i)
        tree_pts.append(pts[i])
        have[ann[i]] += 1
    typ[chosen] = 2
    rest = np.nonzero(typ < 0)[0]
    if clump_mm > 0:
        k = 200
        g = rng.normal(size=(k, 2)) / clump_mm / (2 * np.pi)
        field = np.cos(pts[rest] @ (2 * np.pi * g).T + rng.uniform(0, 2 * np.pi, k)).sum(axis=1)
        typ[rest] = np.where(field > np.quantile(field, 1.0 - l_fraction), 0, 1)
    else:
        typ[rest] = np.where(rng.uniform(size=len(rest)) < l_fraction, 0, 1)
    return {"x_mm": pts[:, 0], "y_mm": pts[:, 1],
            "x_deg": np.sign(pts[:, 0]) * mm_to_deg(np.abs(pts[:, 0])), "y_deg": np.sign(pts[:, 1]) * mm_to_deg(np.abs(pts[:, 1])),
            "type": typ, "inputs": dict(region_mm=region_mm, peak=peak, iterations=iterations, l_fraction=l_fraction,
                                        clump_mm=clump_mm, s_free_diameter_mm=s_free_diameter_mm,
                                        s_dmin_factor=s_dmin_factor, seed=seed)}


def voronoi_sides(pts, interior):
    """Shares of interior Voronoi cells with 4, 5, 6, 7 and more than 7 sides."""
    from scipy.spatial import Voronoi
    vor = Voronoi(pts)
    counts = []
    for i in np.nonzero(interior)[0]:
        reg = vor.regions[vor.point_region[i]]
        if reg and -1 not in reg:
            counts.append(len(reg))
    c = np.asarray(counts)
    return {k: float(np.mean(c == k)) for k in (4, 5, 6, 7)} | {">7": float(np.mean(c > 7)), "n": int(len(c))}


def check(m, windows_mm=(0.0, 0.1, 0.2, 0.3), window_cones=200):
    """The numbers the measured bars are set against: density in windows of about window_cones cones; Voronoi sides and
    the nearest-neighbour regularity index of interior cones; the cone Nyquist at the centre; the S-free radius; the S
    fraction and S nearest-neighbour distance (um) and regularity near 0.35 mm; the realised L fraction."""
    pts = np.column_stack([m["x_mm"], m["y_mm"]])
    typ = m["type"]
    r = np.hypot(pts[:, 0], pts[:, 1])
    tree = mosaic._tree(pts)
    out = {}
    dens = {}
    expect = {}
    peak = m["inputs"].get("peak")
    for w in windows_mm:
        # windows of window_cones cones at eight places round the ring of radius w (one at the centre), averaged: one
        # window of 200 cones alone carries about 7 percent counting noise
        angs = [0.0] if w == 0 else np.linspace(0, 2 * np.pi, 8, endpoint=False)
        got, exp_ = [], []
        for a in angs:
            c = np.array([w * np.cos(a), w * np.sin(a)])
            d, _ = tree.query(c, k=window_cones)
            rad = d[-1]
            got.append(window_cones / (np.pi * rad ** 2))
            g = np.linspace(-rad, rad, 81)
            X, Y = np.meshgrid(g + c[0], g + c[1])
            inside = (X - c[0]) ** 2 + (Y - c[1]) ** 2 <= rad ** 2
            exp_.append(float(cone_density_mm2(np.hypot(X, Y)[inside], peak).mean()))
        dens[w] = float(np.mean(got))
        expect[w] = float(np.mean(exp_))
    out["density_mm2"] = dens
    out["density_expected_mm2"] = expect
    x0, x1, y0, y1 = m["inputs"]["region_mm"]
    margin = 0.03
    interior = (pts[:, 0] > x0 + margin) & (pts[:, 0] < x1 - margin) & (pts[:, 1] > y0 + margin) & (pts[:, 1] < y1 - margin)
    out["voronoi_sides"] = voronoi_sides(pts, interior)
    nn = tree.query(pts, k=2)[0][:, 1]
    band = interior & (r > 0.25) & (r < 0.45)
    out["nnri_0.25_to_0.45mm"] = float(nn[band].mean() / nn[band].std()) if np.any(band) else float("nan")
    centre_deg2 = dens[windows_mm[0]] * 0.0795                    # cones per square degree at the fovea (0.0795 mm^2/deg^2)
    sp = mosaic.hex_spacing_deg(centre_deg2)
    out["cone_nyquist_cpd"] = float(1.0 / (np.sqrt(3.0) * sp))
    s = typ == 2
    out["s_free_radius_mm"] = float(r[s].min()) if np.any(s) else float("nan")
    out["s_fraction_all"] = float(np.mean(s))
    ring = (r > 0.1) & (r < 0.5)
    out["s_fraction_0.1_to_0.5mm"] = float(np.mean(s[ring])) if np.any(ring) else float("nan")
    if np.sum(s) > 3:
        sp_s = pts[s]
        nns = mosaic._tree(sp_s).query(sp_s, k=2)[0][:, 1]
        rs = r[s]
        near = (rs > 0.25) & (rs < 0.45) & interior[s]
        if np.any(near):
            out["s_nn_um_near_0.35mm"] = float(nns[near].mean() * 1000.0)
            out["s_nnri_near_0.35mm"] = float(nns[near].mean() / nns[near].std())
    lm = typ < 2
    out["l_fraction"] = float(np.mean(typ[lm] == 0))
    return out
