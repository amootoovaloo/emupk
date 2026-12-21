"""Lensing against the original emuPK code with CLASS as its simulator.

tests/reference/lensing.npz holds, for two cosmologies and three redshift bins,
CLASS distances, growth and Omega_m, and the original code's spectra without and
with baryon feedback (with k in h/Mpc, as the published fit requires).
"""

from pathlib import Path

import numpy as np
import pytest

from emupk import RedshiftBins, WeakLensing
from emupk.cosmology.background import Background

PAIRS = tuple(zip(*[(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]))


@pytest.fixture(scope="module")
def original():
    with np.load(Path(__file__).parent / "reference" / "lensing.npz") as data:
        return dict(data)


def test_background_against_class(emulator, original):
    z = original["z"][1:]
    for i, point in enumerate(original["params"]):
        params = dict(zip(emulator.parameters, point))
        background = Background(params, 0.06, 5.0)
        assert background.expansion(0.0) == pytest.approx(1.0, abs=1e-12)
        assert background.omega_m == pytest.approx(original["omega_m"][i], rel=2e-5)
        np.testing.assert_allclose(background.distance(z), original["chi"][i, 1:], rtol=2e-5)
        growth = np.sqrt(emulator.predict_growth(params, z).mean)
        np.testing.assert_allclose(growth, original["growth"][i, 1:], rtol=5e-3)


@pytest.mark.parametrize("a_bary", [0, 1])
def test_spectra_against_the_original_code(emulator, original, a_bary):
    lensing = WeakLensing(emulator, RedshiftBins(original["z"], original["n"]), original["ells"])
    for i, point in enumerate(original["params"]):
        result = lensing.spectra(dict(zip(emulator.parameters, point)), a_bary=float(a_bary))
        new = (result.shear, result.shear_intrinsic, result.intrinsic)
        for term, old, tolerance in zip(new, original["spectra"][i, a_bary], (2e-3, 5e-3, 1e-2)):
            np.testing.assert_allclose(term[(slice(None), *PAIRS)].T, old, rtol=tolerance, atol=1e-4 * old.max())
            np.testing.assert_allclose(term, np.swapaxes(term, 1, 2))


def test_total_with_intrinsic_alignment(emulator, params):
    bins = RedshiftBins.gaussian([0.5, 1.0], 0.1, np.linspace(0, 2, 200))
    result = WeakLensing(emulator, bins, [100, 1000]).spectra(params)
    np.testing.assert_allclose(result.total(), result.shear)
    assert np.all(result.total(0.5)[:, 1, 0] < result.shear[:, 1, 0])


def test_integrals_have_converged(emulator, params):
    bins = RedshiftBins.gaussian([0.5, 1.0], 0.1, np.linspace(0, 2, 400))
    ells = [10, 300, 3000]
    coarse, fine = (WeakLensing(emulator, bins, ells, *steps).spectra(params) for steps in ((), (8000,)))
    for name in ("shear", "shear_intrinsic", "intrinsic"):
        np.testing.assert_allclose(getattr(coarse, name), getattr(fine, name), rtol=5e-4)


def test_redshift_bins():
    z = np.linspace(0, 3, 300)
    for bins in (RedshiftBins.gaussian([0.5, 1.0], [0.1, 0.2], z), RedshiftBins.smail([0.3, 0.6], z)):
        np.testing.assert_allclose([np.trapezoid(n, z) for n in bins.n], 1.0)
    with pytest.raises(ValueError):
        RedshiftBins(z[::-1], np.ones((1, 300)))


def test_bins_beyond_the_emulator(emulator):
    with pytest.raises(ValueError, match="must end at z = 5"):
        WeakLensing(emulator, RedshiftBins.smail(1.0, np.linspace(0, 6, 100)), [100])


@pytest.mark.parametrize("nuisance", [{}, {"a_ia": 0.8, "a_bary": 1.0, "ia_slope": 0.5}])
def test_prediction_and_gradient(emulator, params, nuisance):
    bins = RedshiftBins.gaussian([0.5, 1.0], 0.15, np.linspace(0, 2, 200))
    lensing = WeakLensing(emulator, bins, [30, 300, 1500])
    result = lensing.predict(params, first_der=True, **nuisance)
    terms = {name: value for name, value in nuisance.items() if name != "a_ia"}

    def mean(changed):
        return lensing.spectra(changed, **terms).total(nuisance.get("a_ia", 0.0))

    np.testing.assert_allclose(result.mean, mean(params), rtol=1e-9)
    for name, (low, high) in emulator.priors.items():
        step = 5e-3 * (high - low)
        near = [mean({**params, name: params[name] + n * step}) for n in (-2, -1, 1, 2)]
        numeric = (near[0] - 8 * near[1] + 8 * near[2] - near[3]) / (12 * step)
        np.testing.assert_allclose(result.derivative(name), numeric, rtol=1e-3)


def test_lensing_error_from_random_power_spectra(emulator, params):
    """The error must match the scatter when the errors of ln P are drawn at random."""
    import dataclasses

    bins = RedshiftBins.gaussian([0.5, 1.0], 0.15, np.linspace(0, 2, 200))
    lensing = WeakLensing(emulator, bins, [30, 1500], steps=200)
    result = lensing.predict(params, error=True, a_ia=1.0)
    theta = np.array(list(params.values()))
    rng, draws = np.random.default_rng(0), []
    for _ in range(300):
        parts = {}
        for name, part in emulator.model.components.items():
            patterns = part.error_patterns(theta)
            parts[name] = dataclasses.replace(part, mean=part.mean + rng.normal(size=len(patterns)) @ patterns)
        other = type(emulator)(dataclasses.replace(emulator.model, components=parts))
        draws.append(WeakLensing(other, bins, [30, 1500], steps=200).spectra(params).total(1.0))
    np.testing.assert_allclose(np.std(draws, axis=0), result.error, rtol=0.2)


@pytest.mark.parametrize(("a_ia", "a_bary"), [(0.0, 0.0), (0.8, 0.6)])
def test_derivatives_of_the_nuisance_parameters(emulator, params, a_ia, a_bary):
    bins = RedshiftBins.gaussian([0.5, 1.0], 0.15, np.linspace(0, 2, 200))
    lensing, step = WeakLensing(emulator, bins, [30, 300, 1500]), 0.01
    at = {"a_ia": a_ia, "a_bary": a_bary}
    result = lensing.predict(params, first_der=True, nuisance=True, ia_slope=0.5, **at)
    assert result.parameters == (*emulator.parameters, "a_ia", "a_bary") and result.first_der.shape == (3, 2, 2, 7)
    for name in at:
        up, down = (lensing.predict(params, ia_slope=0.5, **{**at, name: at[name] + s}).mean for s in (step, -step))
        np.testing.assert_allclose(result.derivative(name), (up - down) / (2 * step), rtol=1e-8)
    default = lensing.predict(params, first_der=True, ia_slope=0.5, **at)
    np.testing.assert_array_equal(result.first_der[..., :5], default.first_der)
