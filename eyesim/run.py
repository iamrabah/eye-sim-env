"""The runner: python -m eyesim --model path/to/model.py [--scene chart|sweep|file.npz] [--screen synthetic] [--out dir]

It builds a room, shows it on a screen, passes it through the eye, calls the model's model(inputs) and writes:
waveform.png (the output panel), screen.png (an sRGB preview of what the screen shows), inputs.npz (everything the model
received) and output.npz (what it returned).
"""
import argparse
import importlib.util
import os

import numpy as np

from eyesim import guard, mosaic, pipeline, png, room, screen as scr, spectra, waveform


def load_model(path):
    spec = importlib.util.spec_from_file_location("eyesim_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "model"):
        raise ValueError("%s has no function model(inputs)" % path)
    return mod.model


def preview_srgb(xyz, white_y):
    m = np.linalg.inv(scr.rgb_to_xyz_matrix(scr.SPACES["bt709"]))
    return scr.linear_to_srgb(np.clip((xyz / white_y) @ m.T, 0.0, 1.0))


def save_inputs(path, inputs):
    flat = {}
    for k, v in inputs.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat["%s.%s" % (k, kk)] = np.asarray(vv)
        else:
            flat[k] = np.asarray(v)
    np.savez_compressed(path, **flat)


def default_setup(scene="chart", screen_name="synthetic", step_nm=10.0, density_per_deg2=None, mode="overlay",
                  with_truths=False):
    """(wl, radiance, screen, density) for a named scene; with_truths=True adds the scene's separate truths (reflectance,
    irradiance, surface mask; None for the sweep and loaded files), which are for a scorer and never a model's input."""
    wl = spectra.grid(380.0, 780.0, step_nm)
    truths = None
    if scene == "chart":
        rad, truths = room.test_chart(wl, patch_px=20, border_px=4, truths=True)
    elif scene == "sweep":
        rad = room.spectral_sweep(wl)
    elif scene == "gradients":
        rad, truths = room.gradients(wl, truths=True)
    elif scene == "natural":
        rad, truths = room.natural(wl, height=216, width=384, truths=True)
    else:
        rad, wl0 = room.load_npz(scene)
        rad = spectra.resample(wl0, rad, wl)
    if screen_name == "synthetic":
        s = scr.synthetic_screen(wl, layout="rgb_stripe")
    else:
        s = scr.measured_screen(screen_name, wl, peak_nits=100.0, layout="rgb_stripe")
    dens = (lambda e: np.full(np.shape(e), float(density_per_deg2))) if density_per_deg2 else None
    if with_truths:
        return wl, rad, s, dens, truths
    return wl, rad, s, dens


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eyesim")
    ap.add_argument("--model", required=True)
    ap.add_argument("--scene", default="chart", help="chart, sweep, gradients, natural (both synthetic), a spectral .npz, or an 8-bit sRGB .png (shown as content)")
    ap.add_argument("--screen", default="synthetic")
    ap.add_argument("--pixel-arcmin", type=float, default=1.5)
    ap.add_argument("--pupil-mm", type=float, default=3.0)
    ap.add_argument("--eye", default="perfect", choices=("perfect", "typical"),
                    help="perfect: no higher-order aberrations; typical: the population's spherical aberration (Thibos 2002)")
    ap.add_argument("--cone-density", type=float, default=0.0,
                    help="cones per square degree, uniform (0: no mosaic). Use eyesim.mosaic.density_from_table for a measured profile.")
    ap.add_argument("--mosaic-deg", type=float, default=0.5, help="side of the central square the mosaic covers (deg)")
    ap.add_argument("--mosaic-method", default="weighted_voronoi", choices=("human", "weighted_voronoi", "poisson_disc", "relaxed_lattice"),
                    help="human: the measured human mosaic (no --cone-density needed); others need --cone-density")
    ap.add_argument("--mode", default="overlay", choices=("overlay", "parade"))
    ap.add_argument("--colour-by", default="screen", choices=("screen", "scene"),
                    help="colour the traces by the spectrum the screen sends (default) or the room's own spectrum")
    ap.add_argument("--out", default="out")
    ap.add_argument("--unguarded", action="store_true",
                    help="call the model in this process without the guard (for debugging; the run record says so)")
    ap.add_argument("--allow-import", action="append", default=[],
                    help="a package the model needs besides numpy, loaded before the guard goes on (repeatable; recorded)")
    a = ap.parse_args(argv)
    content = None
    truths = None
    if a.scene.lower().endswith(".png"):
        content = {"rgb": png.read_png(a.scene), "space": "srgb", "eotf": "srgb"}
        wl, rad, s, dens = default_setup("chart", a.screen, density_per_deg2=a.cone_density or None)
        rad = np.zeros(content["rgb"].shape[:2] + (len(wl),))
    else:
        wl, rad, s, dens, truths = default_setup(a.scene, a.screen, density_per_deg2=a.cone_density or None,
                                                 with_truths=True)
    viewer = room.Viewer.typical(pupil_mm=a.pupil_mm) if a.eye == "typical" else room.Viewer(pupil_mm=a.pupil_mm)
    h = a.mosaic_deg / 2.0
    mkw = {"iterations": 15, "raster_per_cone": 20} if a.mosaic_method == "weighted_voronoi" else {}
    if a.mosaic_method == "human":
        mkw = {}
    inputs = pipeline.simulate(rad, wl, a.pixel_arcmin / 60.0, s, viewer, density=dens, content=content,
                               mosaic_method=a.mosaic_method,
                               mosaic_region_deg=(-h, h, -h, h),
                               mosaic_kw=mkw if (dens or a.mosaic_method == "human") else None)
    os.makedirs(a.out, exist_ok=True)
    inputs_path = os.path.join(a.out, "inputs.npz")
    save_inputs(inputs_path, inputs)                       # saved and hashed before the model sees anything
    record_path = os.path.join(a.out, "run_record.json")
    if a.unguarded:
        out = load_model(a.model)(inputs)
        L, grid = pipeline.check_output(out, inputs)
        rng = out.get("range", (0.0, 100.0))
        res = {"inputs_sha256": "", "inputs_unchanged": None, "read": [], "tier": "unguarded", "error": ""}
    else:
        res = guard.run_model(a.model, inputs_path, a.out, allow_imports=a.allow_import)
        try:
            L, grid, rng = guard.check_answer(res, inputs, pipeline.check_output)
        except ValueError as e:
            guard.write_record(record_path, a.model, res, False, str(e))
            raise SystemExit("eyesim: %s (keys read: %s; record in %s)" % (e, ", ".join(res["read"]) or "none", record_path))
        out = res["out"]
    if grid in ("pixels", "image"):
        src = inputs["display_radiance"] if grid == "pixels" else inputs["screen_radiance"]
        if a.colour_by == "scene":
            sc = inputs["scene_radiance"]
            u = src.shape[0] // sc.shape[0]
            src = np.repeat(np.repeat(sc, u, 0), u, 1)
        panel = waveform.from_image(L, src, wl, value_range=rng, mode=a.mode)
    else:
        x0 = inputs["image_origin_deg"][0]
        x1 = x0 + inputs["screen_radiance"].shape[1] * inputs["pixel_deg"]
        panel = waveform.from_cones(L, inputs["cone_xy_deg"][:, 0], inputs["cone_radiance"], wl, (x0, x1), value_range=rng,
                                    mode=a.mode)
    png.write_png(os.path.join(a.out, "waveform.png"), panel)
    png.write_png(os.path.join(a.out, "screen.png"), preview_srgb(inputs["display_xyz"], float(inputs["screen_white_xyz"][1])))
    png.write_png(os.path.join(a.out, "screen_subpixels.png"),
                  preview_srgb(inputs["screen_xyz"], float(inputs["screen_white_xyz"][1])))
    np.savez_compressed(os.path.join(a.out, "output.npz"), **{k: np.asarray(v) for k, v in out.items()})
    guard.write_record(record_path, a.model, res, True)
    if truths is not None:
        # written only after the model has returned: the scene's own reflectance and light, for scoring a model's
        # surface and lighting fields one at a time (a score on the combined field cannot see a swapped split)
        np.savez_compressed(os.path.join(a.out, "truths.npz"), **truths)
    print("model ran on %s grid; lightness %.2f to %.2f; tier %s (keys read: %s); eye %s; wrote %s" % (
        grid, float(np.nanmin(L)), float(np.nanmax(L)), res["tier"], ", ".join(res["read"]) or "-", a.eye, a.out))
    return inputs, out


if __name__ == "__main__":
    main()
