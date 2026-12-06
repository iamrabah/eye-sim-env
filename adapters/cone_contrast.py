"""An example that works on the cone mosaic: each cone's excitation over the mean of its own class, as a lightness-like
number per cone (log2 contrast scaled to 0..100 around 50). numpy only; needs a mosaic (--cone-density)."""
import numpy as np


def model(inputs):
    c = np.asarray(inputs["cone_catch"], dtype=float)
    t = np.asarray(inputs["cone_type"])
    out = np.zeros_like(c)
    for k in (0, 1, 2):
        m = t == k
        if np.any(m):
            out[m] = 50.0 + 12.5 * np.log2(np.maximum(c[m], 1e-12) / max(float(c[m].mean()), 1e-12))
    return {"lightness": out, "range": (0.0, 100.0)}
