"""Export the emulator at z = 0 for the interactive figure of the home page.

    python tools/make_demo.py

Writes docs/_static/emupk-demo.json, which describes the arrays, and
docs/_static/emupk-demo.bin, which holds them in double precision: large terms
cancel in the Gaussian Processes, so single precision is not enough. Run it again
after training. docs/_static/emupk-demo.js evaluates them.
"""

import json

import numpy as np
from make_animation import CLASS_FILE, START, STOP
from paths import ROOT
from scipy.interpolate import CubicSpline

from emupk import Emulator, config

FOLDER = ROOT / "docs" / "_static"
K = np.geomspace(2.5e-3, 10, 300)

if __name__ == "__main__":
    emulator = Emulator.load()
    model, arrays = emulator.model, {"k": K}
    for name in ("linear_power", "nonlinear_boost"):
        part, shape = model.components[name], (-1, len(model.k), 1 if name == "linear_power" else len(model.z))

        def on_grid(values, shape=shape):
            """Values at z = 0, interpolated to the wavenumbers of the figure."""
            return CubicSpline(np.log(model.k), values.reshape(shape)[:, :, 0], axis=1)(np.log(K))

        bank = part.bank
        arrays |= {
            f"{name}/inputs": part.inputs,
            f"{name}/centre": bank.mean_theta,
            f"{name}/scale": np.diag(bank.whitening),
            f"{name}/x_train": bank.x_train,
            f"{name}/variance": np.exp(bank.log_params[:, 0]),
            f"{name}/inverse_squares": np.exp(-2 * bank.log_params[:, 1:]),
            f"{name}/beta": bank.beta,
            f"{name}/alpha": bank.alpha,
            f"{name}/mean": on_grid(part.mean),
            f"{name}/patterns": on_grid(part.patterns),
        }
    with np.load(CLASS_FILE) as data:
        arrays["class"] = np.exp(CubicSpline(np.log(data["k"]), np.log(data["power"]))(np.log(K)))
        seconds = float(data["seconds"])

    offset, layout = 0, {}
    for name, values in arrays.items():
        layout[name] = {"offset": offset, "length": int(np.size(values))}
        offset += np.size(values)
    description = {
        "arrays": layout,
        "priors": emulator.priors,
        "k_pivot": config.physics.k_pivot,
        "start": START,
        "stop": STOP,
        "class_seconds": round(seconds),
    }
    (FOLDER / "emupk-demo.json").write_text(json.dumps(description, indent=1) + "\n")
    data = np.concatenate([np.ravel(values).astype("<f8") for values in arrays.values()])
    (FOLDER / "emupk-demo.bin").write_bytes(data.tobytes())
    print(f"emupk-demo.bin: {data.nbytes / 1e3:.0f} kB")
