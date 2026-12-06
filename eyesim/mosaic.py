"""Stage 3b, generative cone mosaics.

A mosaic is cone positions (N, 2) in degrees of visual angle (x right, y up, the fovea's centre at 0, 0) and a type per
cone (0 = L, 1 = M, 2 = S). The cone density is the caller's: a function density(eccentricity_deg) in cones per square
degree (see density_from_table for measured tables). Three generators:

- weighted_voronoi: weighted Voronoi relaxation (density-weighted Lloyd iterations toward a centroidal Voronoi
  tessellation, as in weighted Voronoi stippling): points start at random with the density and each moves to the
  density-weighted centroid of its own Voronoi cell. Gives near-hexagonal local packing that follows the density.
- poisson_disc: dart throwing with a variable exclusion radius set by the local density.
- relaxed_lattice: points pushed apart by short-range repulsion toward the local spacing the density sets (the kind of
  iterative relaxation used by some retina simulators).

Then assign_types places S cones (none inside a central S-free zone, kept apart from each other) and splits the rest into
L and M at a chosen ratio, independently or in clumps. measure() returns the numbers a mosaic is judged by.
"""
import numpy as np

try:
    from scipy.spatial import cKDTree as _Tree
except Exception:  # pragma: no cover
    _Tree = None


def _tree(points):
    if _Tree is None:
        raise ImportError("mosaic generation needs scipy (scipy.spatial.cKDTree)")
    return _Tree(points)


def hex_spacing_deg(density):
    """Centre-to-centre spacing (deg) of a triangular lattice of the given density (per square degree)."""
    return np.sqrt(2.0 / (np.sqrt(3.0) * np.asarray(density, dtype=float)))


def density_from_table(ecc_deg, density_per_deg2):
    """A density function interpolating a measured table in log density (flat beyond its ends)."""
    e = np.asarray(ecc_deg, dtype=float)
    d = np.log(np.asarray(density_per_deg2, dtype=float))
    return lambda x: np.exp(np.interp(np.asarray(x, dtype=float), e, d))


def _region_mask(region):
    """region: (x0, x1, y0, y1) in degrees."""
    x0, x1, y0, y1 = region
    return lambda p: (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)


def _padded(density, region, pad_spacings=4.0):
    """The region grown by a few local spacings on each side, so relaxation has no edge inside the region asked."""
    x0, x1, y0, y1 = region
    ex = 0.0 if x0 <= 0 <= x1 else min(abs(x0), abs(x1))
    ey = 0.0 if y0 <= 0 <= y1 else min(abs(y0), abs(y1))
    far = np.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))
    d = float(hex_spacing_deg(density(np.array([far + 0.0]))[0]))
    pad = pad_spacings * d
    return (x0 - pad, x1 + pad, y0 - pad, y1 + pad)


def _crop(pts, region):
    x0, x1, y0, y1 = region
    keep = (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)
    return pts[keep]


def expected_count(density, region, n_grid=200):
    x0, x1, y0, y1 = region
    xs = np.linspace(x0, x1, n_grid)
    ys = np.linspace(y0, y1, n_grid)
    X, Y = np.meshgrid(xs, ys)
    d = density(np.hypot(X, Y))
    return float(np.trapezoid(np.trapezoid(d, xs, axis=1), ys))


def _sample(density, region, n, rng):
    """n points drawn with probability proportional to the density, by rejection."""
    x0, x1, y0, y1 = region
    ex = 0.0 if x0 <= 0 <= x1 else min(abs(x0), abs(x1))
    ey = 0.0 if y0 <= 0 <= y1 else min(abs(y0), abs(y1))
    dmax = float(density(np.array([np.hypot(ex, ey)]))[0]) * 1.05     # the density falls with eccentricity
    out = []
    while sum(len(o) for o in out) < n:
        m = max(1000, 2 * n)
        p = np.column_stack([rng.uniform(x0, x1, m), rng.uniform(y0, y1, m)])
        keep = rng.uniform(0, dmax, m) < density(np.hypot(p[:, 0], p[:, 1]))
        out.append(p[keep])
    return np.concatenate(out)[:n]


def weighted_voronoi(density, region, iterations=30, raster_per_cone=40, seed=0, pad=True):
    """Weighted Voronoi relaxation (density-weighted Lloyd). Returns positions (N, 2) inside region. With pad, the
    relaxation runs on a region grown by four local spacings and is cropped, so the region's own edge is not thinned."""
    if pad:
        return _crop(weighted_voronoi(density, _padded(density, region), iterations, raster_per_cone, seed, False), region)
    rng = np.random.default_rng(seed)
    n = int(round(expected_count(density, region)))
    pts = _sample(density, region, n, rng)
    x0, x1, y0, y1 = region
    m = int(np.sqrt(n * raster_per_cone * (x1 - x0) / (y1 - y0)))
    k = int(n * raster_per_cone / max(m, 1))
    X, Y = np.meshgrid(np.linspace(x0, x1, m), np.linspace(y0, y1, k))
    R = np.column_stack([X.ravel(), Y.ravel()])
    w = density(np.hypot(R[:, 0], R[:, 1]))
    for _ in range(iterations):
        _, owner = _tree(pts).query(R)
        sw = np.bincount(owner, weights=w, minlength=n)
        cx = np.bincount(owner, weights=w * R[:, 0], minlength=n)
        cy = np.bincount(owner, weights=w * R[:, 1], minlength=n)
        ok = sw > 0
        pts[ok, 0] = cx[ok] / sw[ok]
        pts[ok, 1] = cy[ok] / sw[ok]
    return pts


def poisson_disc(density, region, packing=None, tries=30, seed=0, rounds=4):
    """Variable-radius dart throwing: a candidate is kept if no kept point lies within packing x the local lattice
    spacing. With packing None, the packing is adjusted (a few rounds) until the count meets the density's expected
    count within about 1 percent. Returns positions (N, 2)."""
    if packing is None:
        n = expected_count(density, region)
        p = 0.7
        pts = None
        for _ in range(rounds):
            pts = poisson_disc(density, region, p, tries, seed)
            if abs(len(pts) / n - 1.0) < 0.01:
                break
            p *= (len(pts) / n) ** 0.5
        return pts
    rng = np.random.default_rng(seed)
    n = int(round(expected_count(density, region)))
    cand = _sample(density, region, n * tries // 3 + 1000, rng)
    rad = packing * hex_spacing_deg(density(np.hypot(cand[:, 0], cand[:, 1])))
    cell = float(rad.min())
    grid = {}
    kept = []
    rmax = float(rad.max())
    reach = int(np.ceil(rmax / cell))
    for p, r in zip(cand, rad):
        gx, gy = int(p[0] // cell), int(p[1] // cell)
        ok = True
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                for q in grid.get((gx + dx, gy + dy), ()):
                    if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < r * r:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            kept.append(p)
            grid.setdefault((gx, gy), []).append(p)
    return np.array(kept)


def relaxed_lattice(density, region, iterations=40, step=0.25, seed=0, pad=True):
    """Random start with the density, then each point is pushed away from neighbours closer than the local lattice
    spacing (a linear spring), for a number of iterations. Returns positions (N, 2), relaxed on a padded region and
    cropped (as weighted_voronoi)."""
    if pad:
        return _crop(relaxed_lattice(density, _padded(density, region), iterations, step, seed, False), region)
    rng = np.random.default_rng(seed)
    n = int(round(expected_count(density, region)))
    pts = _sample(density, region, n, rng)
    x0, x1, y0, y1 = region
    for _ in range(iterations):
        d0 = hex_spacing_deg(density(np.hypot(pts[:, 0], pts[:, 1])))
        t = _tree(pts)
        pairs = t.query_pairs(float(d0.max()), output_type="ndarray")
        if len(pairs) == 0:
            break
        i, j = pairs[:, 0], pairs[:, 1]
        v = pts[i] - pts[j]
        dist = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)
        target = 0.5 * (d0[i] + d0[j])
        push = np.where(dist < target, (target - dist) / dist, 0.0)[:, None] * v * 0.5 * step
        move = np.zeros_like(pts)
        np.add.at(move, i, push)
        np.add.at(move, j, -push)
        pts = pts + move
        pts[:, 0] = np.clip(pts[:, 0], x0, np.nextafter(x1, x0))
        pts[:, 1] = np.clip(pts[:, 1], y0, np.nextafter(y1, y0))
    return pts


def assign_types(pts, l_to_m=2.0, s_fraction=0.06, s_free_diameter_deg=0.35, s_packing=0.6, clump_sigma_deg=0.0,
                 seed=0):
    """Cone types (N,): 0 L, 1 M, 2 S. S cones: none inside the S-free zone; elsewhere a fraction s_fraction of the
    cones, chosen so that no two S cones are closer than s_packing x the S lattice spacing. L and M: the rest, L with
    probability l_to_m / (1 + l_to_m), independent (clump_sigma_deg 0) or in clumps (a smooth random field of that scale
    thresholded at the same proportion)."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    typ = np.full(n, -1)
    ecc = np.hypot(pts[:, 0], pts[:, 1])
    elig = np.nonzero(ecc > s_free_diameter_deg / 2.0)[0]
    if s_fraction > 0 and len(elig):
        t = _tree(pts)
        nn = t.query(pts, k=2)[0][:, 1]
        local_area = (np.sqrt(3.0) / 2.0) * nn ** 2           # area per cone on a triangular lattice
        s_spacing = hex_spacing_deg(s_fraction / local_area)
        order = rng.permutation(elig)
        target = int(round(s_fraction * len(elig)))
        chosen = []
        for idx in order:
            if len(chosen) >= target:
                break
            if chosen:
                d = np.hypot(*(pts[chosen] - pts[idx]).T)
                if np.any(d < s_packing * s_spacing[idx]):
                    continue
            chosen.append(idx)
        typ[chosen] = 2
    rest = np.nonzero(typ < 0)[0]
    p_l = l_to_m / (1.0 + l_to_m)
    if clump_sigma_deg > 0:
        k = 200
        g = rng.normal(size=(k, 2))
        ph = rng.uniform(0, 2 * np.pi, k)
        f = g / clump_sigma_deg / (2 * np.pi)
        field = np.cos(pts[rest] @ (2 * np.pi * f).T + ph).sum(axis=1)
        thr = np.quantile(field, 1.0 - p_l)
        typ[rest] = np.where(field > thr, 0, 1)
    else:
        typ[rest] = np.where(rng.uniform(size=len(rest)) < p_l, 0, 1)
    return typ


def measure(pts, typ=None, region=None, ring_deg=None, density=None):
    """The numbers a mosaic is judged by: count; nearest-neighbour distance (mean, sd) and the regularity index (mean /
    sd); density by eccentricity rings (cones per square degree; inner rings only where fully inside the region); and with
    types: the L to M ratio, the S fraction, the S spacing (mean nearest S neighbour), the S-free radius (smallest S
    eccentricity), and the clumping index (share of same-type L/M nearest neighbours over its chance value). With the
    density: the local regularity index (each nearest-neighbour distance over the lattice spacing the density sets there)
    and the mean of that ratio (1 for a perfect triangular lattice)."""
    pts = np.asarray(pts, dtype=float)
    t = _tree(pts)
    nn = t.query(pts, k=2)[0][:, 1]
    out = {"n": len(pts), "nn_mean_deg": float(nn.mean()), "nn_sd_deg": float(nn.std()),
           "regularity_index": float(nn.mean() / max(nn.std(), 1e-12))}
    if density is not None:
        rel = nn / hex_spacing_deg(density(np.hypot(pts[:, 0], pts[:, 1])))
        out["local_regularity_index"] = float(rel.mean() / max(rel.std(), 1e-12))
        out["nn_over_lattice_spacing"] = float(rel.mean())
    if ring_deg is not None and region is not None:
        x0, x1, y0, y1 = region
        rmax = min(abs(x0), abs(x1), abs(y0), abs(y1)) if (x0 < 0 < x1 and y0 < 0 < y1) else 0.0
        ecc = np.hypot(pts[:, 0], pts[:, 1])
        rings = []
        for a, b in zip(ring_deg[:-1], ring_deg[1:]):
            if b <= rmax:
                c = int(np.sum((ecc >= a) & (ecc < b)))
                rings.append((a, b, c / (np.pi * (b * b - a * a))))
        out["density_rings"] = rings
    if typ is not None:
        typ = np.asarray(typ)
        nl, nm, ns = (int(np.sum(typ == k)) for k in (0, 1, 2))
        out.update({"l_to_m": nl / max(nm, 1), "s_fraction": ns / len(typ)})
        if ns >= 2:
            sp = pts[typ == 2]
            out["s_nn_mean_deg"] = float(_tree(sp).query(sp, k=2)[0][:, 1].mean())
            out["s_free_radius_deg"] = float(np.hypot(sp[:, 0], sp[:, 1]).min())
        lm = np.nonzero(typ < 2)[0]
        if len(lm) > 2:
            tl = _tree(pts[lm])
            j = tl.query(pts[lm], k=2)[1][:, 1]
            same = float(np.mean(typ[lm] == typ[lm][j]))
            pl = nl / max(nl + nm, 1)
            out["clumping_index"] = same / (pl * pl + (1 - pl) * (1 - pl))
    return out
