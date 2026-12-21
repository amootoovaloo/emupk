"""The interactive figure of the documentation must use the current model (see tools/make_demo.py)."""

import json
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parent.parent / "docs" / "_static"


@pytest.mark.parametrize("name", ["linear_power", "growth", "nonlinear_boost"])
def test_the_figure_uses_the_current_model(emulator, name):
    description = json.loads((FOLDER / "emupk-demo.json").read_text())
    where = description["arrays"][f"{name}/alpha"]
    content = (FOLDER / "emupk-demo.bin").read_bytes()
    alpha = np.frombuffer(content, where["type"], where["length"], where["offset"])
    np.testing.assert_array_equal(alpha, emulator.model.components[name].bank.alpha.ravel())
    assert {key: tuple(limits) for key, limits in description["priors"].items()} == emulator.priors
