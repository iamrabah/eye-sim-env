"""A model for eyesim. Write one function, model(inputs), using numpy only, and run it:

    python -m eyesim --model examples/model_template.py --out out/mine

inputs is a dict (all arrays are numpy; full list and units in INTERFACE.md). The most used:
    wavelengths_nm    (n,)          the spectral grid, nm
    screen_radiance   (H, W, n)     light reaching the eye from the screen, W sr^-1 m^-2 nm^-1
    screen_xyz        (H, W, 3)     its CIE 1931 2 degree XYZ, cd/m^2
    display_xyz       (H0, W0, 3)   the same averaged over each content pixel
    screen_lms        (H, W, 3)     its cone excitations (L, M, S fundamentals, cd/m^2-like units)
    screen_white_xyz  (3,)          the screen's white, cd/m^2
    retinal_lms       (H, W, 3)     cone excitations after the eye's optics
    cone_xy_deg       (N, 2)        cone positions, degrees (0, 0 = fovea; may be empty)
    cone_type         (N,)          0 L, 1 M, 2 S
    cone_catch        (N,)          each cone's excitation
    pixel_deg         float         image pixel size, degrees
    viewer            dict          pupil_mm, focus_nm, age_years, distance_m, ...

Return a dict with "lightness": (H0, W0) on the content's pixels, (H, W) on the image grid, or (N,) one value per cone, and optionally "range": (lo, hi)
for the panel (default 0 to 100). Anything else you return is saved with the run.
"""
import numpy as np


def model(inputs):
    Y = inputs["display_xyz"][..., 1]
    Yn = float(inputs["screen_white_xyz"][1])
    lightness = 100.0 * np.clip(Y / Yn, 0.0, None) ** 0.5     # replace with your model
    return {"lightness": lightness, "range": (0.0, 100.0)}
