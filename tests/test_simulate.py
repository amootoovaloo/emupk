"""CLASS runs; skipped unless classy is installed."""

import numpy as np
import pytest

from emupk.config import Setup
from emupk.cosmology.simulate import power_spectra


def test_scale_covers_the_prior_box():
    setup = Setup()
    np.testing.assert_allclose(setup.scale(np.array([np.zeros(5), np.ones(5)])), setup.bounds)


def test_no_jumps_in_the_worst_corner_of_the_box():
    pytest.importorskip("classy")
    setup = Setup(nk=20, nz=51)
    nonlinear, linear = power_spectra({n: low for n, (low, _) in setup.priors.items()}, setup)
    assert nonlinear.shape == linear.shape == (20, 51)


def test_a_jump_is_an_error():
    pytest.importorskip("classy")
    outside = {"omega_cdm": 0.08, "omega_b": 0.026, "ln10^{10}A_s": 2.5, "n_s": 0.84, "h": 0.64}
    with pytest.raises(RuntimeError, match="jumps"):
        power_spectra(outside, Setup(nk=20, class_k_max=50.0))
