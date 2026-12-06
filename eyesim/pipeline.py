"""The run: room -> screen -> eye (optics, mosaic, catches) -> the middle function's inputs -> model -> output panel.

simulate() builds the inputs dict described in INTERFACE.md. Everything a model may use arrives in it; nothing else.
"""
import numpy as np

from eyesim import data, mosaic, optics, retina, spectra


def simulate(scene_radiance, wl, scene_pixel_deg, screen, viewer, exposure="white", ambient=None, density=None,
             content=None,
             mosaic_method="weighted_voronoi", mosaic_region_deg=None, mosaic_kw=None, types_kw=None,
             cone_aperture_deg=None, psf_size_px=31, time_s=0.0, seed=0, drift=None, eye_constants=None, sweep=None):
    """Returns the inputs dict. scene_radiance (H0, W0, n) on wl; scene_pixel_deg the scene's pixel size in degrees;
    screen an eyesim.screen.Screen on the same wl; viewer an eyesim.room.Viewer. density: cones per square degree as a
    function of eccentricity (deg); with None no mosaic is made and the cone fields are empty, unless mosaic_method is
    'human' (retina_mosaic: measured density, S and L/M rules; no density needed).
    drift: None or dict(n_frames, dt_s, diffusion_arcmin2_per_s): fixational drift as a random walk of the eye; adds
    'cone_catch_frames' (T, N) and 'drift_deg' (T, 2), each frame read with the mosaic moved by the walk.
    eye_constants: None or retina.EyeConstants: catches become isomerisations a second ('cone_rate'), and with drift each
    frame carries Poisson photon noise over its dt_s ('cone_rate_frames').
    sweep: None or dict(n_frames, dt_s, speed_deg_s, direction_deg, rhythm_hz, duty): the eye sweeping across the scene
    at a set speed and rhythm (retina.sweep_path), giving 'eye_path_deg' (T, 2), 'cone_catch_frames' (T, N) and
    'frame_dt_s'; sweep and drift add when both are given."""
    wl = np.asarray(wl, dtype=float)
    if content is not None:
        # encoded content: dict(rgb=(H0, W0, 3) signal in [0, 1], space='srgb', eotf='srgb'). Content has no room
        # spectrum, so scene_radiance is returned as zeros of the content's size.
        shown = screen.show_content(content["rgb"], content.get("space", "srgb"), content.get("eotf", "srgb"),
                                    ambient=ambient)
        scene_radiance = np.zeros(content["rgb"].shape[:2] + (len(wl),))
    else:
        shown = screen.show_scene(scene_radiance, exposure=exposure, ambient=ambient)
    u = shown.shape[0] // scene_radiance.shape[0]
    pixel_deg = scene_pixel_deg / u
    H, W, _ = shown.shape
    ret = optics.retinal_image(shown, wl, pixel_deg, viewer.pupil_mm, viewer.focus_nm, viewer.extra_defocus_D, True,
                               viewer.pupil_offset_mm, psf_size_px, getattr(viewer, "zernike_um", None),
                               getattr(viewer, "zernike_pupil_mm", None))
    fund = data.cone_fundamentals(wl)
    cmf = data.cmf_xyz(wl)
    screen_lms = retina.class_images(shown, wl, fund)
    retinal_lms = retina.class_images(ret, wl, fund)
    xyz = spectra.KM * spectra.integrate(wl, shown, cmf)
    half_w, half_h = W * pixel_deg / 2.0, H * pixel_deg / 2.0
    origin = (-half_w + pixel_deg / 2.0, half_h - pixel_deg / 2.0)
    xy = np.zeros((0, 2))
    typ = np.zeros(0, dtype=int)
    catch = np.zeros(0)
    cone_rad = np.zeros((0, len(wl)))
    if density is not None or mosaic_method == "human":
        region = mosaic_region_deg or (-half_w, half_w, -half_h, half_h)
        if mosaic_method == "human":
            from eyesim import retina_mosaic
            sg = lambda v: float(np.sign(v) * retina_mosaic.deg_to_mm(abs(v)))
            hm = retina_mosaic.generate(tuple(sg(v) for v in region), seed=seed, **(mosaic_kw or {}))
            xy = np.column_stack([hm["x_deg"], hm["y_deg"]])
            typ = hm["type"]
        else:
            gen = {"weighted_voronoi": mosaic.weighted_voronoi, "poisson_disc": mosaic.poisson_disc,
                   "relaxed_lattice": mosaic.relaxed_lattice}[mosaic_method]
            xy = gen(density, region, seed=seed, **(mosaic_kw or {}))
            typ = mosaic.assign_types(xy, seed=seed, **(types_kw or {}))
        # each cone's aperture: a Gaussian of FWHM half its local spacing (one width for a uniform mosaic; on the human
        # mosaic the spacing grows with eccentricity, and so does the aperture)
        ap = cone_aperture_deg if cone_aperture_deg is not None else 0.5 * retina.local_spacing_deg(xy)
        blurred = {}
        catch = retina.cone_catches(retinal_lms, pixel_deg, xy, typ, ap, origin, cache=blurred)
        px = np.column_stack([(xy[:, 0] - origin[0]) / pixel_deg, (origin[1] - xy[:, 1]) / pixel_deg])
        ii = np.clip(np.round(px[:, 1]).astype(int), 0, H - 1)
        jj = np.clip(np.round(px[:, 0]).astype(int), 0, W - 1)
        cone_rad = ret[ii, jj]
    extra = {}
    made = len(xy) > 0
    if made and eye_constants is not None:
        extra["cone_rate"] = retina.absolute_rate(catch, viewer.pupil_mm, eye_constants, wl, fund)
    if made and (drift is not None or sweep is not None):
        rng = np.random.default_rng(seed + 1)
        if sweep is not None:
            path = retina.sweep_path(sweep["n_frames"], sweep["dt_s"], sweep["speed_deg_s"], sweep["direction_deg"],
                                     sweep["rhythm_hz"], sweep["duty"])
            dt = sweep["dt_s"]
            if drift is not None:
                path = path + retina.drift_path(sweep["n_frames"], dt, drift["diffusion_arcmin2_per_s"], rng)
        else:
            path = retina.drift_path(drift["n_frames"], drift["dt_s"], drift["diffusion_arcmin2_per_s"], rng)
            dt = drift["dt_s"]
        extra["eye_path_deg"] = path
        extra["frame_dt_s"] = float(dt)
        frames = np.stack([retina.cone_catches(retinal_lms, pixel_deg, xy + d, typ, ap, origin, cache=blurred) for d in path])
        extra["drift_deg"] = path
        extra["cone_catch_frames"] = frames
        if eye_constants is not None:
            rate = retina.absolute_rate(frames, viewer.pupil_mm, eye_constants, wl, fund)
            extra["cone_rate_frames"] = retina.photon_noise(rate, dt, rng)
    white = screen.xyz_of_primaries[:3].sum(axis=0) + screen.xyz_black
    H0, W0 = H // u, W // u
    disp = shown.reshape(H0, u, W0, u, len(wl)).mean(axis=(1, 3))     # what a colorimeter reads per content pixel
    return {
        "wavelengths_nm": wl,
        "pixel_deg": float(pixel_deg),
        "image_origin_deg": origin,
        "scene_radiance": np.asarray(scene_radiance, dtype=float),
        "scene_pixel_deg": float(scene_pixel_deg),
        "display_radiance": disp,
        "display_xyz": spectra.KM * spectra.integrate(wl, disp, cmf),
        "display_lms": retina.class_images(disp, wl, fund),
        "screen_radiance": shown,
        "screen_xyz": xyz,
        "screen_lms": screen_lms,
        "screen_white_xyz": white,
        "retinal_radiance": ret,
        "retinal_lms": retinal_lms,
        "cone_xy_deg": xy,
        "cone_type": typ,
        "cone_catch": catch,
        "cone_radiance": cone_rad,
        "cone_fundamentals": fund,
        "cmf_xyz": cmf,
        "viewer": viewer.as_dict(),
        "screen": {"name": screen.name, "eotf": screen.eotf, "bits": screen.bits, "layout": screen.layout,
                   "peak_nits": screen.peak},
        "time_s": float(time_s),
        **extra,
    }


def check_output(out, inputs):
    """The output contract: a dict with 'lightness', one of: (H0, W0) on the content's pixel grid (display_radiance),
    (H, W) on the image grid (screen_radiance, retinal_radiance), or (N,) one per cone; optional 'range' (lo, hi) for the
    panel (default 0, 100). Returns (lightness, grid) with grid 'pixels', 'image' or 'cones'."""
    if not isinstance(out, dict) or "lightness" not in out:
        raise ValueError("the model must return a dict with a 'lightness' array")
    L = np.asarray(out["lightness"], dtype=float)
    H0, W0 = inputs["display_radiance"].shape[:2]
    H, W = inputs["screen_radiance"].shape[:2]
    if L.shape == (H0, W0):
        return L, "pixels"
    if L.shape == (H, W):
        return L, "image"
    if L.shape == (len(inputs["cone_xy_deg"]),):
        return L, "cones"
    raise ValueError("'lightness' must be (%d, %d), (%d, %d) or (%d,), got %s" % (H0, W0, H, W, len(inputs["cone_xy_deg"]),
                                                                                L.shape))
