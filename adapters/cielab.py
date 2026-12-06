"""CIELAB lightness L* (CIE 1976) of what the screen shows, relative to the screen's white. numpy only."""
import numpy as np


def model(inputs):
    Y = inputs["display_xyz"][..., 1]
    Yn = float(inputs["screen_white_xyz"][1])
    t = Y / Yn
    d = 6.0 / 29.0
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4.0 / 29.0)
    return {"lightness": 116.0 * f - 16.0, "range": (0.0, 100.0)}
