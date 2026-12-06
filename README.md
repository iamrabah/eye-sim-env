# eye-sim-env

A simulated viewing environment for testing models of perceived lightness and colour.

A run goes: a spectral room, shown on a simulated screen, through a simulated eye (optics and a cone mosaic), into one
model function, and out as a waveform panel of the lightness the model returns, drawn in spectral colours.

    pip install -r requirements.txt
    python -m eyesim --model adapters/cielab.py --out out/cielab
    python tests/test_all.py

To test a model, write `model(inputs)` in one file (see `INTERFACE.md` and `examples/model_template.py`) and pass it with
`--model`. `examples/example_input.npz` holds one full set of inputs.
