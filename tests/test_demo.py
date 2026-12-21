"""The interactive figure of the documentation must use the current model (see tools/make_demo.py)."""

import json
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parent.parent / "docs" / "_static"


@pytest.mark.parametrize("name", ["linear_power", "nonlinear_boost"])
def test_the_figure_uses_the_current_model(emulator, name):
    description = json.loads((FOLDER / "emupk-demo.json").read_text())
    data = np.frombuffer((FOLDER / "emupk-demo.bin").read_bytes(), dtype="<f8")
    where = description["arrays"][f"{name}/alpha"]
    alpha = data[where["offset"] : where["offset"] + where["length"]]
    np.testing.assert_array_equal(alpha, emulator.model.components[name].bank.alpha.ravel())
    assert {key: tuple(limits) for key, limits in description["priors"].items()} == emulator.priors
