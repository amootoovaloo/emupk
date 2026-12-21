from pathlib import Path

import numpy as np
import pytest

from emupk import Emulator

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def emulator():
    return Emulator.load(ROOT / "models" / "emupk.npz")


@pytest.fixture(scope="session")
def reference():
    """CLASS spectra for ten cosmologies that were not used in training."""
    with np.load(ROOT / "tests" / "reference" / "class.npz") as data:
        return dict(data)


@pytest.fixture(scope="session")
def params(emulator, reference):
    return dict(zip(emulator.parameters, reference["points"][0]))
