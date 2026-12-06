"""Writes examples/example_input.npz: one full inputs dict (float32) from a small synthetic chart on the synthetic
screen, with a small mosaic, so a model can be written and tried without running the environment."""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from eyesim import pipeline, room, run, screen as scr, spectra  # noqa: E402


def main():
    from eyesim import data
    if not os.path.exists(os.path.join(data.DATA, data.CIE_LMS_2DEG)):
        raise SystemExit('fetch the CIE cone fundamentals first (python tools/build_data.py --fetch-cie)')
    wl = spectra.grid(380.0, 780.0, 10.0)
    rad = room.test_chart(wl, rows=2, cols=3, patch_px=6, border_px=2)
    s = scr.synthetic_screen(wl, layout="rgb_stripe")
    dens = lambda e: np.full(np.shape(e), 10000.0)
    inputs = pipeline.simulate(rad, wl, 1.5 / 60.0, s, room.Viewer(), density=dens, mosaic_region_deg=(-0.1, 0.1, -0.1, 0.1),
                               mosaic_kw={"iterations": 10, "raster_per_cone": 20})
    small = {k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype.kind == "f" else v) for k, v in inputs.items()}
    path = os.path.join(ROOT, "examples", "example_input.npz")
    run.save_inputs(path, small)
    print("wrote", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
