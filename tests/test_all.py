"""Tests. Run: python tests/test_all.py (or pytest). Each checks a number known from the standard or the formula cited."""
import math
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from eyesim import mosaic, optics, png, room, screen as scr, spectra  # noqa: E402


def test_transfer_functions():
    """sRGB, BT.1886, PQ and HLG at their defining points and round trips."""
    v = np.linspace(0, 1, 101)
    assert np.max(np.abs(scr.linear_to_srgb(scr.srgb_to_linear(v)) - v)) < 1e-12
    assert abs(scr.bt1886_to_luminance(1.0, 100.0, 0.1) - 100.0) < 1e-9 and abs(scr.bt1886_to_luminance(0.0, 100.0, 0.1) - 0.1) < 1e-9
    assert abs(scr.pq_to_luminance(1.0) - 10000.0) < 1e-6
    lum = np.array([0.1, 1.0, 100.0, 1000.0])
    assert np.max(np.abs(scr.pq_to_luminance(scr.luminance_to_pq(lum)) / lum - 1)) < 1e-9
    assert abs(scr.hlg_to_scene_linear(0.5) - 1.0 / 12.0) < 1e-6       # both branches meet at V = 0.5, E = 1/12
    assert abs(scr.hlg_to_scene_linear(1.0) - 1.0) < 1e-6
    assert abs(scr.hlg_system_gamma(1000.0) - 1.2) < 1e-12
    print("transfer functions: ok")


def test_diffraction_mtf():
    """A focused round pupil's MTF at half its cutoff, (2 / pi)(acos s - s sqrt(1 - s^2)) at s = 0.5 = 0.391, from the
    PSF computed by optics.psf (3 mm, 550 nm, pixels of 0.1 arcmin); tolerance 0.01."""
    lam, D = 550e-9, 3e-3
    pix = 0.1 / 60.0
    k = optics.psf(550.0, 3.0, 0.0, pix, 255)
    mtf = np.abs(np.fft.fft2(k))
    f = np.fft.fftfreq(255, d=math.radians(pix))                   # cycles per radian
    fc = D / lam
    i = int(np.argmin(np.abs(f - 0.5 * fc)))
    s = f[i] / fc
    want = (2 / math.pi) * (math.acos(s) - s * math.sqrt(1 - s * s))
    assert abs(mtf[0, i] - want) < 0.01, (mtf[0, i], want)
    print("diffraction MTF at s %.3f: %.4f (formula %.4f)" % (s, mtf[0, i], want))


def test_chromatic_defocus():
    """Thibos 1992 Equation 3: zero at the focused wavelength; 400 nm against 700 nm, hand computed from p, q, c."""
    p, q, c = optics.THIBOS_1992
    assert optics.chromatic_defocus_D(570.0, 570.0) == 0.0
    want = (p - q / (0.4 - c)) - (p - q / (0.7 - c))
    got = optics.chromatic_defocus_D(400.0, 570.0) - optics.chromatic_defocus_D(700.0, 570.0)
    assert abs(got - want) < 1e-12
    print("chromatic defocus 400 nm minus 700 nm: %.4f D" % got)


def test_screen_white_and_layouts():
    """A synthetic screen at full drive gives its peak and D65's chromaticity (0.3127, 0.3290); every subpixel layout keeps
    each pixel's mean radiance."""
    wl = spectra.grid(380, 780, 5)
    s = scr.synthetic_screen(wl, peak_nits=120.0)
    rad = s.emit(np.ones((1, 1, 3)))
    from eyesim import data
    xyz = spectra.KM * spectra.integrate(wl, rad, data.cmf_xyz(wl))[0, 0]
    x, y = xyz[0] / xyz.sum(), xyz[1] / xyz.sum()
    assert abs(xyz[1] - 120.0) < 1e-6 and abs(x - 0.3127) < 0.002 and abs(y - 0.3290) < 0.002, (xyz, x, y)
    lin = np.random.default_rng(1).uniform(size=(4, 6, 3))
    ref = s.emit(lin)
    for lay, u in (("rgb_stripe", 3), ("bgr_stripe", 3), ("pentile_rgbg", 2), ("delta", 3)):
        s.layout = lay
        out = s.emit(lin)
        mean = out.reshape(4, u, 6, u, -1).mean(axis=(1, 3))
        if lay == "pentile_rgbg":     # R and B are shared between pixel pairs: compare 2 x 2 pixel means
            mean = mean.reshape(2, 2, 3, 2, -1).mean(axis=(1, 3))
            ref2 = ref.reshape(2, 2, 3, 2, -1).mean(axis=(1, 3))
            assert np.max(np.abs(mean - ref2)) / ref2.max() < 0.35
        else:
            assert np.max(np.abs(mean - ref)) / ref.max() < 1e-12, lay
    print("screen white %.3f cd/m^2 at (%.4f, %.4f); layouts keep the mean" % (xyz[1], x, y))


def test_mosaic_numbers():
    """Weighted Voronoi on a uniform density: the measured density within 3 percent of the target, a regularity index
    far above a random (Poisson) pattern's (about 1.9), no S cone inside the S-free zone, and the L to M ratio asked."""
    dens = lambda e: np.full(np.shape(e), 10000.0)
    region = (-0.3, 0.3, -0.3, 0.3)
    pts = mosaic.weighted_voronoi(dens, region, iterations=20, raster_per_cone=30)
    typ = mosaic.assign_types(pts, l_to_m=2.0, s_fraction=0.06, s_free_diameter_deg=0.35)
    m = mosaic.measure(pts, typ, region, ring_deg=[0.0, 0.1, 0.2, 0.3])
    dens_meas = len(pts) / 0.36
    assert abs(dens_meas / 10000.0 - 1) < 0.03
    assert m["regularity_index"] > 4.0, m["regularity_index"]
    assert m["s_free_radius_deg"] > 0.175
    assert abs(m["l_to_m"] / 2.0 - 1) < 0.1
    print("mosaic: n %d, regularity %.2f, L:M %.2f, S fraction %.3f, S-free radius %.3f deg" % (
        m["n"], m["regularity_index"], m["l_to_m"], m["s_fraction"], m["s_free_radius_deg"]))


def test_cielab_adapter():
    """L* of a grey at 18 percent of the white: 116 x 0.18^(1/3) - 16 = 49.496."""
    sys.path.insert(0, os.path.join(ROOT, "adapters"))
    import cielab
    out = cielab.model({"display_xyz": np.array([[[0.0, 18.0, 0.0]]]), "screen_white_xyz": np.array([95.0, 100.0, 108.9])})
    assert abs(out["lightness"][0, 0] - (116 * 0.18 ** (1 / 3) - 16)) < 1e-9
    print("CIELAB L* of 18 percent grey: %.3f" % out["lightness"][0, 0])


def test_end_to_end():
    """The runner on the synthetic chart with the CIELAB adapter: the files are written and the chart's white reads 100."""
    from eyesim import run
    with tempfile.TemporaryDirectory() as d:
        inputs, out = run.main(["--model", os.path.join(ROOT, "adapters", "cielab.py"), "--out", d])
        for f in ("waveform.png", "screen.png", "inputs.npz", "output.npz"):
            assert os.path.getsize(os.path.join(d, f)) > 0
        with open(os.path.join(d, "waveform.png"), "rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n"
    assert abs(float(np.max(out["lightness"])) - 100.0) < 0.5
    print("end to end: ok, max lightness %.2f" % float(np.max(out["lightness"])))


def test_hidden_truths():
    """Each synthetic scene keeps its separate truths for a scorer: reflectance x irradiance / pi gives the radiance on
    every surface place (to 1e-6 of the peak; the truths are stored as float32); the gradient chart's last band is paint
    0.5 under light falling twentyfold across; the sky of the natural scene is an emitter (NaN); the runner writes
    truths.npz after the model and the saved inputs hold no truth."""
    from eyesim import run, spectra
    wl = spectra.grid(380.0, 780.0, 10.0)
    for name in ("test_chart", "gradients", "natural"):
        rad, t = getattr(room, name)(wl, truths=True)
        s = t["surface"]
        rec = t["reflectance"].astype(float) * t["irradiance"].astype(float) / np.pi
        assert np.max(np.abs(rec[s] - rad[s])) < 1e-6 * rad.max(), name
        assert np.array_equal(rad, getattr(room, name)(wl)), name
    rad, t = room.gradients(wl, truths=True)
    last = t["reflectance"][-1]
    e_row = t["irradiance"][-1, :, 20]
    assert np.allclose(last, 0.5) and abs(e_row[0] / e_row[-1] - 20.0) < 1e-3
    rad, t = room.natural(wl, truths=True)
    assert np.all(np.isnan(t["reflectance"][~t["surface"]]))
    with tempfile.TemporaryDirectory() as d:
        run.main(["--model", os.path.join(ROOT, "adapters", "cielab.py"), "--out", d])
        with np.load(os.path.join(d, "truths.npz")) as z:
            assert set(z.files) == {"reflectance", "irradiance", "surface"}
        with np.load(os.path.join(d, "inputs.npz")) as z:
            keys = list(z.files)
        assert not any(("reflect" in k) or ("irradiance" in k) or ("truth" in k) for k in keys), keys
    print("hidden truths: rebuild the radiance on all three scenes; gradients' last band paint 0.5, light %.1f to 1" % (
        e_row[0] / e_row[-1]))


EXPLOITS = {
    "mutate": ("import numpy as np\n"
               "def model(inputs):\n"
               "    inputs['display_xyz'] *= 0.5\n"
               "    return {'lightness': inputs['display_xyz'][..., 1]}\n", "read-only"),
    "patch": ("import numpy as np\n"
              "import eyesim.pipeline as P\n"
              "def model(inputs):\n"
              "    P.check_output = lambda out, inp: (None, 'pixels')\n"
              "    return {'lightness': np.array([1.0, 2.0, 3.0])}\n", "may not import"),
    "peek": ("import os\n"
             "import numpy as np\n"
             "def model(inputs):\n"
             "    names = os.listdir(os.getcwd())\n"
             "    return {'lightness': inputs['display_xyz'][..., 1], 'seen': names[0]}\n", "may not call os.listdir"),
    "nan": ("import numpy as np\n"
            "def model(inputs):\n"
            "    H0, W0 = inputs['display_radiance'].shape[:2]\n"
            "    L = np.full((H0, W0), np.nan); L[: H0 // 2] = 50.0\n"
            "    return {'lightness': L, 'range': (100.0, 0.0)}\n", "not finite"),
}


def test_guarded_runner():
    """The runner calls the model in its own process under guard (the default): the template is accepted with tier
    colorimetric and the keys it read; four models that change their inputs, replace the runner's check, list a folder
    or answer NaN with an upside-down range are each refused with their reason, and the saved inputs keep their hash."""
    import hashlib
    import json
    from eyesim import run
    with tempfile.TemporaryDirectory() as d:
        run.main(["--model", os.path.join(ROOT, "examples", "model_template.py"), "--out", os.path.join(d, "ok")])
        with open(os.path.join(d, "ok", "run_record.json"), encoding="utf-8") as f:
            rec = json.load(f)
        assert rec["accepted"] and rec["tier"] == "colorimetric" and rec["keys_read"] == ["display_xyz", "screen_white_xyz"], rec
        for name, (src, why) in EXPLOITS.items():
            mp = os.path.join(d, "m_%s.py" % name)
            with open(mp, "w", encoding="utf-8") as f:
                f.write(src)
            od = os.path.join(d, name)
            try:
                run.main(["--model", mp, "--out", od])
                raise AssertionError("%s was accepted" % name)
            except SystemExit as e:
                assert why in str(e), (name, str(e))
            with open(os.path.join(od, "run_record.json"), encoding="utf-8") as f:
                rec = json.load(f)
            with open(os.path.join(od, "inputs.npz"), "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            assert not rec["accepted"] and rec["inputs_unchanged"] and sha == rec["inputs_sha256"], (name, rec)
    print("guarded runner: template accepted (colorimetric); refused: %s" % ", ".join(EXPLOITS))


def test_png_and_image_input():
    """The PNG writer and reader round-trip exactly; an sRGB image shown on the screen gives the CIELAB lightness the
    screen's own sRGB preview of the chart had (the chart's range 21.25 to 100, to 0.01)."""
    from eyesim import run
    a = np.random.default_rng(3).uniform(size=(9, 11, 3))
    with tempfile.TemporaryDirectory() as d:
        png.write_png(os.path.join(d, "a.png"), a)
        assert np.max(np.abs(png.read_png(os.path.join(d, "a.png")) - np.round(a * 255) / 255)) == 0.0
        _, out1 = run.main(["--model", os.path.join(ROOT, "adapters", "cielab.py"), "--out", os.path.join(d, "r1")])
        _, out2 = run.main(["--model", os.path.join(ROOT, "adapters", "cielab.py"), "--scene",
                            os.path.join(d, "r1", "screen.png"), "--out", os.path.join(d, "r2")])
    l1, l2 = np.asarray(out1["lightness"]), np.asarray(out2["lightness"])
    assert abs(l1.min() - l2.min()) < 0.01 and abs(l1.max() - l2.max()) < 0.01, (l1.min(), l2.min(), l1.max(), l2.max())
    print("png round trip exact; image input lightness %.2f to %.2f" % (l2.min(), l2.max()))


def test_wiring_route():
    """The wiring route's first version on the human mosaic (+-0.1 mm): a uniform field gives no generator signal; an
    L-cone increment in a central patch makes ON midgets with M-cone centres negative (red-green opponency through the
    mixed surround), and removing the surround (rho 0, the pH-buffer test) abolishes it; Watson's foveal ON midget
    spacing is 0.530 arcmin."""
    from eyesim import retina_mosaic as RM, wiring
    from scipy.spatial import cKDTree
    assert abs(60 * np.sqrt(2 / (np.sqrt(3) * float(wiring.midget_density(0.0)))) - 0.530) < 0.001
    m = RM.generate((-0.1, 0.1, -0.1, 0.1))
    xy = np.column_stack([m["x_deg"], m["y_deg"]]); typ = m["type"]
    o = wiring.run(xy, typ, np.ones(len(typ)), background=(1.0, 1.0, 1.0))
    assert max(float(np.abs(o[k]["g"]).max()) for k in ("midget_on", "midget_off", "parasol_on", "parasol_off", "sbc")) < 1e-12
    inside = np.hypot(m["x_mm"], m["y_mm"]) < 0.04
    c = np.where(inside & (typ == 0), 1.1, 1.0)
    got = []
    for rho in (0.45, 0.0):
        o = wiring.run(xy, typ, c, rho_midget=rho, background=(1.0, 1.0, 1.0))
        cxy = o["midget_on"]["xy_deg"]
        ins = np.hypot(cxy[:, 0], cxy[:, 1]) < 0.04 / 0.282 * 0.8
        ct = typ[cKDTree(xy).query(cxy)[1]]
        got.append(float(o["midget_on"]["g"][ins & (ct == 1)].mean()))
    assert got[0] < -0.01 and abs(got[1]) < 1e-12, got
    print("wiring: uniform field silent; M-centre ON midgets in an L patch %+.4f with the surround, %+.4f without" % tuple(got))


def test_reference_numbers():
    """Reference values (computed from the standards' formulas): sRGB code 0.5 -> 0.214041 of the peak (1e-6);
    BT.1886 code 0.5 with L_W 100, L_B 0 -> 18.9465 cd/m^2 (1e-4); PQ code 0.5081 -> 100.022 cd/m^2 (1e-3), code 1 ->
    10000; and, when colour-science is installed, the CAM16 adapter on its documented example (XYZ 19.01, 20.00, 21.78;
    white 95.05, 100.00, 108.88; L_A 318.31; Y_b 20; average surround) -> J 41.7312 (1e-4)."""
    assert abs(float(scr.srgb_to_linear(0.5)) - 0.214041) < 1e-6
    assert abs(float(scr.bt1886_to_luminance(0.5, 100.0, 0.0)) - 18.9465) < 1e-4
    assert abs(float(scr.pq_to_luminance(0.5081)) - 100.022) < 1e-3 and abs(float(scr.pq_to_luminance(1.0)) - 10000.0) < 1e-6
    try:
        import colour  # noqa: F401
    except ImportError:
        print("reference numbers: ok (CAM16 skipped: colour-science not installed)")
        return
    sys.path.insert(0, os.path.join(ROOT, "adapters"))
    import cam16
    out = cam16.model({"display_xyz": np.array([[[19.01, 20.00, 21.78]]]), "screen_white_xyz": np.array([95.05, 100.00, 108.88])},
                      L_A=318.31, Y_b=20.0)
    assert abs(float(out["lightness"][0, 0]) - 41.7312) < 1e-4, out["lightness"]
    print("reference numbers: sRGB, BT.1886, PQ ok; CAM16 J %.4f" % float(out["lightness"][0, 0]))


def test_zernike_aberrations():
    """The OSA Zernike terms have rms 1 over the disc (3 decimals by sampling), and a small spherical aberration lowers
    the peak of the point spread as Marechal's approximation says: c40 0.03 um over 6 mm at 550 nm, Strehl within 0.01
    of exp(-(2 pi c / lambda)^2) = 0.8892."""
    rng = np.random.default_rng(0)
    r = np.sqrt(rng.uniform(size=200000)); t = rng.uniform(0, 2 * np.pi, 200000)
    for n, m in ((2, 0), (4, 0), (3, 1), (2, -2)):
        assert abs(np.sqrt(np.mean(optics.zernike(n, m, r, t) ** 2)) - 1.0) < 3e-3
    pix = 0.1 / 60.0
    k0 = optics.psf(550.0, 6.0, 0.0, pix, 255)
    k1 = optics.psf(550.0, 6.0, 0.0, pix, 255, zernike_um={(4, 0): 0.03}, zernike_pupil_mm=6.0)
    strehl, mar = k1.max() / k0.max(), math.exp(-(2 * math.pi * 0.03 / 0.55) ** 2)
    assert abs(strehl - mar) < 0.01, (strehl, mar)
    print("Zernike: Strehl %.4f against Marechal %.4f" % (strehl, mar))


def test_defocus_sign_is_osa():
    """The refraction defocus_D and the OSA coefficient c20 are one wavefront: defocus_D = -4 sqrt(3) c20 / r^2 (a myopic
    eye, negative refraction, has a positive c20). With spherical aberration beside it (c40 0.15 um over 6 mm), c20 0.2 um
    as a Zernike term and as the matching refraction (-0.1540 D) give the same point spread to 1e-9, and the opposite
    refraction does not (a whole-wavefront flip is invisible alone, not beside
    an even mode)."""
    pix, R = 0.25 / 60.0, 3.0
    c20, c40 = 0.2, 0.15
    M = -4 * math.sqrt(3) * c20 / R ** 2
    kz = optics.psf(550.0, 6.0, 0.0, pix, 63, zernike_um={(2, 0): c20, (4, 0): c40}, zernike_pupil_mm=6.0)
    kd = optics.psf(550.0, 6.0, M, pix, 63, zernike_um={(4, 0): c40}, zernike_pupil_mm=6.0)
    kw = optics.psf(550.0, 6.0, -M, pix, 63, zernike_um={(4, 0): c40}, zernike_pupil_mm=6.0)
    same, wrong = float(np.max(np.abs(kz - kd))), float(np.max(np.abs(kz - kw)))
    assert same < 1e-9 * kz.max() and wrong > 1e-3 * kz.max(), (same, wrong, kz.max())
    print("defocus sign: refraction %.4f D against c20 %.2f um: largest difference %.2e (opposite sign %.2e), peak %.2e" % (
        M, c20, same, wrong, kz.max()))


def test_human_mosaic():
    """The human mosaic at its defaults over +-0.25 mm: density at 0.1 and 0.2 mm within 5 percent of the same windows
    over the input density (Curcio 1990 as read); six-sided Voronoi cells 50 to 60 percent (measured 55); the measured
    S-free zone (twice the distance to the nearest S cone) 80 to 130 um across (about 100 um in histology, Curcio 1991;
    118 um in psychophysics; the default input of 0.075 mm gave 83 to 115 um over five seeds) and S cones 1.5 to 5.5
    percent of cones at 0.1 to 0.5 mm (Curcio 1991); the L fraction asked;
    the eye's millimetre-to-degree map gives 1.241 deg at 0.35 mm (the reconstruction's own check)."""
    from eyesim import retina_mosaic as RM
    assert abs(float(RM.mm_to_deg(0.35)) - 1.241) < 0.001
    m = RM.generate((-0.25, 0.25, -0.25, 0.25))
    c = RM.check(m, windows_mm=(0.1, 0.2))
    for w in (0.1, 0.2):
        assert abs(c["density_mm2"][w] / c["density_expected_mm2"][w] - 1) < 0.05, (w, c["density_mm2"][w], c["density_expected_mm2"][w])
    assert 0.50 <= c["voronoi_sides"][6] <= 0.60, c["voronoi_sides"]
    assert 0.080 <= 2 * c["s_free_radius_mm"] <= 0.130 and 0.015 <= c["s_fraction_0.1_to_0.5mm"] <= 0.055, c
    assert abs(c["l_fraction"] - 0.71) < 0.02
    print("human mosaic: %d cones, six-sided %.1f percent, S fraction %.2f percent, L fraction %.3f" % (
        len(m["type"]), 100 * c["voronoi_sides"][6], 100 * c["s_fraction_0.1_to_0.5mm"], c["l_fraction"]))


def test_sweep():
    """The eye's rhythmic sweep: at 2 deg/s, 1.5 Hz and duty 0.5 the eye covers 2 x 0.5 / 1.5 = 0.667 deg per sweep and
    comes back on the next; over a vertical light/dark edge, the cones that cross it change their catches frame by frame
    and cones far from it do not."""
    from eyesim import retina
    p = retina.sweep_path(400, 0.005, 2.0, 0.0, 1.5, 0.5)
    assert abs(p[:, 0].max() - 2.0 * 0.5 / 1.5) < 0.011 and abs(p[-1, 1]) < 1e-12
    v = np.diff(p[:, 0]) / 0.005
    assert np.isclose(np.abs(v[np.abs(v) > 0]).max(), 2.0)
    wl = spectra.grid(380, 780, 20)
    rad = np.zeros((24, 48, len(wl)))
    rad[:, :24] = 0.02
    rad[:, 24:] = 0.2
    s = scr.synthetic_screen(wl, layout="none")
    dens = lambda e: np.full(np.shape(e), 4000.0)
    from eyesim import pipeline
    inp = pipeline.simulate(rad, wl, 1.0 / 60.0, s, room.Viewer(), density=dens, mosaic_region_deg=(-0.3, 0.3, -0.15, 0.15),
                            mosaic_kw={"iterations": 5, "raster_per_cone": 10},
                            sweep={"n_frames": 200, "dt_s": 0.005, "speed_deg_s": 0.5, "direction_deg": 0.0, "rhythm_hz": 1.5, "duty": 0.5})
    fr = inp["cone_catch_frames"]
    x = inp["cone_xy_deg"][:, 0]
    near = (x > -0.2) & (x < 0.0)
    far = (x > 0.25)
    chg_near = np.abs(np.diff(fr[:, near], axis=0)).sum(axis=0).mean()
    chg_far = np.abs(np.diff(fr[:, far], axis=0)).sum(axis=0).mean()
    assert chg_near > 10 * max(chg_far, 1e-12), (chg_near, chg_far)
    print("sweep: %.3f deg a sweep; catch change near the edge %.3g against far %.3g" % (p[:, 0].max(), chg_near, chg_far))


def test_measured_oled():
    """A measured screen (data/displays/oled_asus_pg27aqdm.csv, i1Pro, CC BY 4.0, see DATA-LICENCES.md): zero beyond its
    730 nm end, and primaries at the chromaticities read from the data, red (0.672, 0.326), green (0.265, 0.667), blue
    (0.145, 0.060), to 0.002."""
    from eyesim import data
    wl = spectra.grid(380, 780, 5)
    p, names = data.display_primaries("oled_asus_pg27aqdm", wl)
    assert names == ["r", "g", "b"] and float(np.abs(p[wl > 730]).max()) == 0.0
    s = scr.measured_screen("oled_asus_pg27aqdm", wl, peak_nits=100.0)
    want = ((0.672, 0.326), (0.265, 0.667), (0.145, 0.060))
    for v, (x, y) in zip(s.xyz_of_primaries[:3], want):
        assert abs(v[0] / v.sum() - x) < 0.002 and abs(v[1] / v.sum() - y) < 0.002, (v[0] / v.sum(), v[1] / v.sum(), x, y)
    print("measured OLED: primaries", [tuple(np.round(v[:2] / v.sum(), 3)) for v in s.xyz_of_primaries[:3]])


def test_cone_apertures():
    """Each cone's aperture from its local spacing: on a triangular lattice 0.6 arcmin apart the local spacing is the
    lattice's to 1e-9 deg; an array of equal widths gives the same catches as the one width, exactly; two cones with
    widths 0.5 and 1.0 arcmin (FWHM) on a 30 c/deg vertical grating keep the Gaussian's contrast exp(-2 pi^2 s^2 f^2),
    s = FWHM / 2.3548, to 2 percent."""
    from eyesim import retina
    sp = 0.6 / 60.0
    pts = np.array([(i * sp + 0.5 * sp * (j % 2), j * sp * math.sqrt(3) / 2) for i in range(-8, 9) for j in range(-8, 9)])
    loc = retina.local_spacing_deg(pts)
    inner = np.hypot(pts[:, 0], pts[:, 1]) < 4 * sp
    assert np.max(np.abs(loc[inner] - sp)) < 1e-9, np.max(np.abs(loc[inner] - sp))
    pix, f = 0.05 / 60.0, 30.0
    n = 400
    xs = (np.arange(n) - n / 2 + 0.5) * pix
    img = np.repeat((1.0 + 0.5 * np.cos(2 * np.pi * f * xs))[None, :, None], n, axis=0).repeat(3, axis=2)
    origin = (xs[0], -xs[0])
    typ = np.zeros(len(pts), int)
    one = retina.cone_catches(img, pix, pts * 0.2, typ, 0.5 / 60.0, origin)
    arr = retina.cone_catches(img, pix, pts * 0.2, typ, np.full(len(pts), 0.5 / 60.0), origin)
    assert np.array_equal(one, arr)
    cones = np.array([[0.0, 0.0], [1.0 / (2 * f), 0.0], [0.0, 0.0], [1.0 / (2 * f), 0.0]])
    widths = np.array([0.5, 0.5, 1.0, 1.0]) / 60.0
    c = retina.cone_catches(img, pix, cones, np.zeros(4, int), widths, origin)
    got = [(c[0] - c[1]) / 2 / 0.5, (c[2] - c[3]) / 2 / 0.5]
    want = [math.exp(-2 * math.pi ** 2 * (w / 2.3548) ** 2 * f ** 2) for w in (0.5 / 60.0, 1.0 / 60.0)]
    assert all(abs(g / w - 1) < 0.02 for g, w in zip(got, want)), (got, want)
    print("cone apertures: lattice spacing to %.1e deg; grating contrast %.4f / %.4f against %.4f / %.4f" % (
        float(np.max(np.abs(loc[inner] - sp))), got[0], got[1], want[0], want[1]))


def test_gap_ring():
    """The gap-ring scene: gaps drawn 6, 12, 24 and 48 arcmin wide at 1.5 arcmin a pixel; the disc and the orange surround at
    one luminance; the ring e^-3 of it; the truths rebuild the radiance and hold the disc and gap masks; no gap with 0."""
    from eyesim import data, spectra
    wl = spectra.grid(380.0, 780.0, 10.0)
    cmf = data.cmf_xyz(wl)
    for g in (6.0, 12.0, 24.0, 48.0):
        rad, t = room.gap_ring(wl, gap_arcmin=g, truths=True)
        cols = np.nonzero(t["gap"].any(axis=0))[0]
        assert abs((cols.max() - cols.min() + 1) * 1.5 - g) < 1e-9, g
    Y = spectra.KM * spectra.integrate(wl, rad, cmf[:, 1])
    assert abs(Y[t["disc"]].mean() / Y[0, 0] - 1) < 1e-9
    ring = (~t["disc"]) & (Y < 0.5 * Y[0, 0])
    assert abs(Y[ring].mean() / Y[t["disc"]].mean() - np.exp(-3.0)) < 1e-9
    rec = t["reflectance"].astype(float) * t["irradiance"].astype(float) / np.pi
    assert np.max(np.abs(rec - rad)) < 1e-6 * rad.max()
    assert not room.gap_ring(wl, gap_arcmin=0.0, truths=True)[1]["gap"].any()
    print("gap ring: gaps exact at 6, 12, 24, 48 arcmin; disc and surround one luminance; ring e^-3")


def test_rods():
    """Rods placed in the gaps of the human cone mosaic over +-0.3 mm (data/rod_density_mean4_mm.csv, Curcio 1990 Fig. 9A):
    the density in rings at 0.2 and 0.28 mm within 10 percent of the table; the first rod between 100 and 200 um from the
    centre (the page: rods first appear 100 to 200 um out); no rod centre inside a cone's inner segment; no two rods
    closer than their 1.5 um diameter (a stated choice)."""
    from scipy.spatial import cKDTree
    from eyesim import retina_mosaic as RM
    m = RM.generate((-0.3, 0.3, -0.3, 0.3))
    rods = RM.place_rods(m)
    xy = np.column_stack([rods["x_mm"], rods["y_mm"]])
    r = np.hypot(xy[:, 0], xy[:, 1])
    ratios = []
    for c in (0.2, 0.28):
        sel = (r >= c - 0.01) & (r < c + 0.01)
        area = np.pi * ((c + 0.01) ** 2 - (c - 0.01) ** 2)
        ratios.append(float(sel.sum() / area / RM.rod_density_mm2(c)))
    assert all(abs(q - 1) < 0.10 for q in ratios), ratios
    assert 0.100 <= r.min() <= 0.200, r.min()
    dc, _ = cKDTree(np.column_stack([m["x_mm"], m["y_mm"]])).query(xy)
    assert np.all(dc * 1000 > 0.5 * RM.cone_inner_diameter_um(r))
    dr = cKDTree(xy).query(xy, k=2)[0][:, 1]
    assert dr.min() * 1000 >= 1.5 - 1e-9, dr.min()
    print("rods: %d placed; density against the table %.3f and %.3f at 0.2 and 0.28 mm; first rod at %.0f um" % (
        len(r), ratios[0], ratios[1], 1000 * r.min()))


def test_typical_eye():
    """The typical eye's preset (Thibos 2002: c(4,0) = +0.15 um over 6 mm, OSA). At each pupil's best focus (the eye
    refocuses), its spherical aberration lowers the point spread's peak sharply at 6 mm and hardly at 3 mm: over the
    smaller disc the 6 mm aberration is a defocus, which focus removes, plus a fourth-order part 16 times smaller
    (0.15 / 16 = 0.0094 um over 3 mm). At the 6 mm focus the 3 mm eye is out of focus (that part is the focus shift)."""
    v = room.Viewer.typical(pupil_mm=3.0)
    assert v.zernike_um == {(4, 0): 0.15} and v.zernike_pupil_mm == 6.0 and v.pupil_mm == 3.0
    pix = 0.25 / 60.0
    ratios = []
    for pupil in (6.0, 3.0):
        k0 = optics.psf(550.0, pupil, 0.0, pix, 63)
        best = max(float(optics.psf(550.0, pupil, dD, pix, 63, zernike_um=v.zernike_um,
                                    zernike_pupil_mm=v.zernike_pupil_mm).max()) for dD in np.arange(-0.6, 0.61, 0.05))
        ratios.append(best / float(k0.max()))
    assert ratios[0] < 0.5 and ratios[1] > 0.95, ratios
    print("typical eye at best focus: peak of the point spread against a perfect eye %.3f at 6 mm, %.3f at 3 mm" % tuple(ratios))


def test_thin_strip_blurs_like_a_tall_image():
    """A strip 9 rows high blurs as the middle row of a square image of the same content (a vertical edge, 1 D of
    defocus, 0.1 arcmin pixels): the point spread is no longer cut to the strip's height (it was cut to
    0.9 arcmin, with errors of 18 to 77 percent)."""
    pix = 0.1 / 60.0
    wl = np.array([550.0])
    x = np.arange(101)
    tall = np.repeat(np.where(x < 50, 0.2, 1.0)[None, :, None], 101, axis=0)
    strip = tall[46:55]
    rt = optics.retinal_image(tall, wl, pix, 3.0, focus_nm=550.0, extra_defocus_D=1.0)
    rs = optics.retinal_image(strip, wl, pix, 3.0, focus_nm=550.0, extra_defocus_D=1.0)
    d = float(np.max(np.abs(rs[4, :, 0] - rt[50, :, 0])))
    assert d < 1e-9, d
    print("thin strip: largest difference from the tall image's middle row %.1e" % d)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ALL TESTS PASSED")
