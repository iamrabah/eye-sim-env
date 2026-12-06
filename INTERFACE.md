# The model interface

A model is one Python file with one function:

```python
def model(inputs: dict) -> dict:
    ...
    return {"lightness": L, "range": (0.0, 100.0)}
```

Use numpy only, so the file runs anywhere. `examples/model_template.py` is a starting point; `examples/example_input.npz`
holds one full `inputs` (load it with `numpy.load`; nested keys are flattened as `viewer.pupil_mm` and so on).

## What arrives in `inputs`

| key | shape | units | what it is |
|---|---|---|---|
| `wavelengths_nm` | (n,) | nm | the spectral grid every spectral array uses (last axis) |
| `scene_radiance` | (H0, W0, n) | W sr^-1 m^-2 nm^-1 | the room before the screen (zeros when the input is an encoded image) |
| `scene_pixel_deg` | float | deg | the room image's pixel size |
| `display_radiance` | (H0, W0, n) | W sr^-1 m^-2 nm^-1 | the screen's light averaged over each content pixel (what a colorimeter reads) |
| `display_xyz` | (H0, W0, 3) | cd/m^2 | CIE 1931 2 degree XYZ of `display_radiance` |
| `display_lms` | (H0, W0, 3) | cd/m^2-like | cone excitations of `display_radiance` |
| `screen_radiance` | (H, W, n) | W sr^-1 m^-2 nm^-1 | light reaching the eye from the screen (subpixels resolved, so H, W may be a multiple of H0, W0) |
| `pixel_deg` | float | deg | pixel size of every (H, W) array |
| `image_origin_deg` | (2,) | deg | (x, y) of pixel (0, 0)'s centre; x right, y up, (0, 0) the line of sight |
| `screen_xyz` | (H, W, 3) | cd/m^2 | CIE 1931 2 degree XYZ of `screen_radiance` |
| `screen_lms` | (H, W, 3) | cd/m^2-like | L, M, S cone excitations of `screen_radiance` (683 x integral of radiance x 2 degree cone fundamental) |
| `screen_white_xyz` | (3,) | cd/m^2 | the screen's full white |
| `retinal_radiance` | (H, W, n) | as `screen_radiance` | the image after the eye's optics (pupil, diffraction, chromatic focus error) |
| `retinal_lms` | (H, W, 3) | as `screen_lms` | cone excitations of the retinal image |
| `cone_xy_deg` | (N, 2) | deg | cone positions (N may be 0 when no mosaic is made) |
| `cone_type` | (N,) | | 0 L, 1 M, 2 S |
| `cone_catch` | (N,) | as `retinal_lms` | each cone's excitation through its aperture (a Gaussian of FWHM half the cone's local spacing, unless one is given) |
| `cone_radiance` | (N, n) | as `screen_radiance` | the retinal spectrum at each cone |
| `cone_fundamentals` | (n, 3) | peak 1 | L, M, S fundamentals on the grid (energy units) |
| `cmf_xyz` | (n, 3) | | CIE 1931 2 degree colour matching functions on the grid |
| `viewer` | dict | | `pupil_mm`, `focus_nm`, `extra_defocus_D`, `pupil_offset_mm`, `age_years`, `distance_m`, `gaze_deg`, `zernike_pupil_mm` (the wave aberrations themselves are a Viewer field, `zernike_um`) |
| `screen` | dict | | `name`, `eotf`, `bits`, `layout`, `peak_nits` |
| `time_s` | float | s | the frame's time |
| `cone_rate` | (N,) | isomerisations / s | only when the eye's constants are given |
| `drift_deg`, `cone_catch_frames` | (T, 2), (T, N) | deg, as `cone_catch` | only with fixational drift: the eye's path and each frame's catches |
| `cone_rate_frames` | (T, N) | isomerisations / s | with drift and the eye's constants: each frame with photon noise |
| `eye_path_deg`, `frame_dt_s` | (T, 2), float | deg, s | with a sweep or drift: the eye's path frame by frame and the frame interval (a sweep: the eye crossing the scene at a set speed, back and forth at a set rhythm) |

## How the runner calls it

The runner saves the inputs and their hash first, then calls your model in its own Python process. There the arrays are
read-only, and the model may not open files, list folders, start processes or import packages besides numpy and the
standard library (name any other it needs with `--allow-import NAME`; the record lists it). The runner then checks the
answer: the shape below, finite values, and a range with lo below hi. Each run writes `run_record.json`: the model file's
hash, the inputs' hash and whether they were left unchanged, the input keys the model read, and a tier for them: `eye`
(only the cones, the eye's path and the viewing geometry), `colorimetric` (any XYZ or LMS image) or `oracle` (any
spectrum). `--unguarded` calls the model in the runner's own process, for debugging; its record says so.

## What the model returns

A dict with `lightness` on one of three grids: (H0, W0) the content's pixels, (H, W) the image grid of
`screen_radiance` and `retinal_radiance`, or (N,) one value per cone; and optionally `range` (lo, hi) for the panel's
scale (default 0 to 100). Other keys are saved with the run and are free in form.

## The panel

`waveform.png` draws every value of `lightness` at its column (or its cone's x) and its height, as glowing density on
black, coloured by the spectrum of the light at that place: each 25 nm band of the spectrum in its own colour
(`--colour-by screen` uses the screen's light, `--colour-by scene` the room's own). `--mode parade` gives each band its
own lane.

## Inputs to the runner

`--scene` takes `chart`, `sweep`, a spectral `.npz` (`radiance` (H, W, n), `wavelengths_nm` (n,)) or an 8-bit sRGB
`.png` (shown as encoded content). `--screen` takes `synthetic` or the name of a measured screen in `data/displays/`. `--mosaic-method human` builds the
measured human cone mosaic over the central `--mosaic-deg` (density by eccentricity, the S-free centre and S spacing, the
L fraction); the other methods take a uniform `--cone-density`.

With the synthetic scenes (`chart`, `gradients`, `natural`) the runner also writes `truths.npz` after the model has
returned: the scene's reflectance and irradiance per place and a surface mask (NaN where the scene emits, as the sky).
They are never part of `inputs`; they let a score look at a model's surface and lighting separately.

## Optional: the retina's wiring

`eyesim.wiring.run(cone_xy_deg, cone_type, cone_catch, ...)` returns the generator signals and firing rates of ON and OFF
midget, ON and OFF parasol and small bistratified ganglion cells on their own lattices, from adapted cone signals through
centre-surround receptive fields (published densities, sizes and contrast-response curves, cited in the module), as a
second route a model can be checked against.
