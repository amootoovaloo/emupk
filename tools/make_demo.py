"""Export the emulator up to z = 3 for the interactive figure of the home page.

    python tools/make_demo.py

Writes docs/_static/emupk-demo.json, which describes the arrays, and
docs/_static/emupk-demo.bin, which holds them. Run it again after training.
docs/_static/emupk-demo.js evaluates them. The Gaussian Processes are in double
precision, because large terms cancel in them; the patterns are in single precision.
"""

import json

import numpy as np
from make_animation import CLASS_FILE, START, STOP, Z_MAX
from paths import ROOT
from scipy.interpolate import CubicSpline

from emupk import Emulator, config

FOLDER = ROOT / "docs" / "_static"
K = np.geomspace(2.5e-3, 10, 250)
Z_STEP = 0.01  # of the dial

if __name__ == "__main__":
    emulator = Emulator.load()
    model, arrays, single = emulator.model, {"k": K}, {}
    # a few more redshifts than needed, so that the spline is the same as with all of them
    nodes = model.z[model.z <= Z_MAX + 0.81]
    dial = np.arange(round(Z_MAX / Z_STEP) + 1) * Z_STEP
    arrays["z_weights"] = CubicSpline(nodes, np.eye(len(nodes)))(dial)

    for name, part in model.components.items():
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
        }
        # the mean and the patterns, of shape (1 + G, k or 1, z or 1)
        table = np.vstack([part.mean, part.patterns])
        table = table.reshape(len(table), 1 if name == "growth" else len(model.k), -1)
        if name != "growth":
            table = CubicSpline(np.log(model.k), table, axis=1)(np.log(K))
        single[f"{name}/table"] = table[:, :, : len(nodes)]

    with np.load(CLASS_FILE) as data:
        single["class"] = CubicSpline(np.log(data["k"]), np.log(data["power"]))(np.log(K))[:, : len(nodes)]
        seconds = float(data["seconds"])

    layout, content = {}, b""
    for group, kind in ((arrays, "<f8"), (single, "<f4")):
        for name, values in group.items():
            layout[name] = {"offset": len(content), "length": int(np.size(values)), "type": kind}
            content += np.ravel(values).astype(kind).tobytes()
    description = {
        "arrays": layout,
        "priors": emulator.priors,
        "k_pivot": config.physics.k_pivot,
        "z_max": Z_MAX,
        "z_step": Z_STEP,
        "start": START,
        "stop": STOP,
        "class_seconds": round(seconds),
    }
    (FOLDER / "emupk-demo.json").write_text(json.dumps(description, indent=1) + "\n")
    (FOLDER / "emupk-demo.bin").write_bytes(content)
    print(f"emupk-demo.bin: {len(content) / 1e3:.0f} kB")
