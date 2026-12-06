"""CAM16 lightness J of what the screen shows, through the colour-science package (BSD-3-Clause; pip install
colour-science). Viewing conditions (choices, stated): the screen's white as the adopted white; adapting luminance L_A =
20 percent of the white's luminance; background Y_b = 20; average surround."""
import numpy as np


def model(inputs, L_A=None, Y_b=20.0):
    import colour
    xyz = inputs["display_xyz"]
    w = np.asarray(inputs["screen_white_xyz"], dtype=float)
    scale = 100.0 / w[1]
    la = 0.2 * w[1] if L_A is None else L_A
    spec = colour.XYZ_to_CAM16(xyz * scale, w * scale, L_A=la, Y_b=Y_b,
                               surround=colour.VIEWING_CONDITIONS_CAM16["Average"])
    return {"lightness": np.asarray(spec.J, dtype=float), "range": (0.0, 100.0)}
