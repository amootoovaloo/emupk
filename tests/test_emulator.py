from pathlib import Path

import numpy as np
import pytest

from emupk import Emulator, OutsidePriorError, baryon_feedback
from emupk.gp.bank import polynomial

# fourth-order central differences
STENCIL = {-2: 1 / 12, -1: -2 / 3, 1: 2 / 3, 2: -1 / 12}


def test_accuracy_and_error_on_unseen_cosmologies(emulator, reference):
    k, z = reference["k"], reference["z"]
    error, sigma = [], []
    for point, pk in zip(reference["points"], reference["nonlinear"]):
        params = dict(zip(emulator.parameters, point))
        error.append(emulator.pk(params, k, z) / pk - 1)
        sigma.append(emulator.predict_power(params, k, z, error=True).error / pk)
    error, sigma = np.abs(error), np.array(sigma)
    assert np.percentile(error, 99) < 0.002
    assert np.mean(error < 2 * sigma) > 0.9
    assert np.median(sigma) < 0.001


def test_derivatives(emulator, reference, params):
    k, z = reference["k"][1:-1:9], reference["z"][::2]
    _, grad, hess = emulator.pk_derivatives(params, k, z, order=2)
    np.testing.assert_allclose(hess, np.swapaxes(hess, -1, -2), rtol=1e-10)
    for i, (name, (low, high)) in enumerate(emulator.priors.items()):
        step = 2e-3 * (high - low)
        near = {n: emulator.pk_derivatives({**params, name: params[name] + n * step}, k, z) for n in STENCIL}
        for order, exact in enumerate((grad[..., i], hess[..., i])):
            numeric = sum(w * near[n][order] for n, w in STENCIL.items()) / step
            np.testing.assert_allclose(numeric, exact, rtol=0, atol=1e-5 * np.abs(exact).max())


def test_covariance_agrees_with_the_error(emulator, params):
    k, z = np.geomspace(1e-3, 40, 12), np.linspace(0, 5, 4)
    covariance = emulator.log_pk_covariance(params, k, z)
    relative = emulator.predict_power(params, k, z, error=True).error / emulator.pk(params, k, z)
    np.testing.assert_allclose(np.sqrt(np.diag(covariance)), relative.ravel(), rtol=1e-10)
    np.testing.assert_allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() > -1e-12 * covariance.max()


def test_gp_prediction_and_variance_from_the_definition(emulator, params):
    """The mean and variance of the full GP, with the polynomial as part of its kernel."""
    theta = np.array(list(params.values()))
    bank = emulator.model.components["nonlinear_boost"].bank
    x = (bank.whitening @ (theta - bank.mean_theta))[None]
    for g in (0, 5, len(bank) - 1):
        amplitude, scales = np.exp(bank.log_params[g, 0]), np.exp(bank.log_params[g, 1:])

        def kernel(a, b):
            distance = (((a[:, None] - b) / scales) ** 2).sum(axis=-1)
            return amplitude * np.exp(-0.5 * distance) + bank.beta_var[g] * polynomial(a) @ polynomial(b).T

        noise = np.exp(bank.log_noise[g])
        cross = kernel(x, bank.x_train)[0]
        np.testing.assert_allclose(bank.predict(theta)[0][g], cross @ bank.alpha[g], rtol=1e-6)
        total = kernel(bank.x_train, bank.x_train) + noise * np.eye(len(bank.x_train))
        variance = kernel(x, x)[0, 0] + noise - cross @ np.linalg.solve(total, cross)
        np.testing.assert_allclose(bank.variance(theta)[g], variance, rtol=1e-3)


def test_baryon_feedback(emulator, params):
    k, z = np.geomspace(1e-3, 40, 20), np.linspace(0, 5, 5)
    feedback = baryon_feedback(k, z)
    np.testing.assert_allclose(emulator.pk(params, k, z, a_bary=1.0), emulator.pk(params, k, z) * feedback)
    np.testing.assert_allclose(baryon_feedback(k, z, amplitude=0.0), 1.0)
    # AGN feedback removes power at a few h/Mpc today and nothing on large scales
    assert baryon_feedback([3.0], [0.0])[0, 0] < 0.95
    assert abs(baryon_feedback([1e-3], [0.0])[0, 0] - 1) < 0.01


def test_amplitude_is_exact_on_large_scales(emulator, params):
    more = {**params, "ln10^{10}A_s": params["ln10^{10}A_s"] + 0.05}
    ratio = emulator.pk(more, k=[1e-3], z=[0.0]) / emulator.pk(params, k=[1e-3], z=[0.0])
    np.testing.assert_allclose(ratio, np.exp(0.05), rtol=1e-4)


@pytest.mark.parametrize("method", ["pk", "predict_growth", "predict_power", "pk_derivatives", "log_pk_covariance"])
def test_outside_the_prior_box(emulator, params, method):
    outside = {**params, "h": 0.9, "n_s": 0.8}
    assert emulator.in_prior(params) and not emulator.in_prior(outside)
    with pytest.raises(OutsidePriorError, match=r"n_s = 0.8 is outside \[0.93, 1.1\]; h = 0.9"):
        getattr(emulator, method)(outside)
    with pytest.raises(OutsidePriorError):
        getattr(emulator, method)({**params, "h": float("nan")})


def test_limits_of_the_prior_box_are_allowed(emulator):
    for side in (0, 1):
        assert np.all(emulator.pk({name: limits[side] for name, limits in emulator.priors.items()}) > 0)


def test_rejects_other_bad_input(emulator, params):
    with pytest.raises(ValueError, match="k must be between"):
        emulator.pk(params, k=[100.0])
    with pytest.raises(ValueError, match="z must be between"):
        emulator.pk(params, z=[float("nan")])
    with pytest.raises(ValueError, match="expected the parameters"):
        emulator.pk({"h": 0.7})


def test_save_and_load(emulator, params, tmp_path):
    emulator.model.save(tmp_path / "model.npz")
    again = Emulator.load(tmp_path / "model.npz")
    np.testing.assert_array_equal(again.pk(params), emulator.pk(params))
    np.testing.assert_array_equal(
        again.predict_power(params, error=True).error, emulator.predict_power(params, error=True).error
    )


def test_pk_at_agrees_with_the_grid(emulator, params):
    k, z = np.geomspace(1e-3, 40, 9), np.linspace(0, 5, 7)
    grid = emulator.pk(params, k, z, a_bary=1.0)
    np.testing.assert_allclose(emulator.pk_at(params, k[::-1, None], z[::-1], a_bary=1.0), grid[::-1, ::-1])


def test_linear_power_and_growth(emulator, params):
    """On large scales P is linear, and grows as A(z)."""
    k, z = np.array([6e-4, 2e-3]), np.array([0.0, 1.0, 4.0])
    linear = emulator.predict_linear_power(params, k).mean[:, None] * emulator.predict_growth(params, z).mean
    np.testing.assert_allclose(emulator.pk(params, k, z), linear, rtol=5e-3)
    assert emulator.predict_growth(params, [0.0]).mean[0] == pytest.approx(1.0)


PREDICTIONS = {
    "growth": lambda emulator, params: emulator.predict_growth(params, np.linspace(0, 5, 9), True, True),
    "linear power": lambda emulator, params: emulator.predict_linear_power(
        params, np.geomspace(1e-3, 40, 15), True, True
    ),
    "boost": lambda emulator, params: emulator.predict_boost(
        params, np.geomspace(1e-3, 40, 9), [0.0, 0.7, 3.3], True, True
    ),
    "power": lambda emulator, params: emulator.predict_power(
        params, np.geomspace(1e-3, 40, 9), [0.0, 0.7], True, True, 1.0
    ),
}


@pytest.mark.parametrize("name", PREDICTIONS)
def test_gradients_of_the_predictions(emulator, params, name):
    predict = PREDICTIONS[name]
    result = predict(emulator, params)
    assert result.error.shape == result.mean.shape and np.all(result.error >= 0)
    for parameter, (low, high) in emulator.priors.items():
        step = 5e-3 * (high - low)
        numeric = (
            sum(
                w * predict(emulator, {**params, parameter: params[parameter] + n * step}).mean
                for n, w in STENCIL.items()
            )
            / step
        )
        exact = result.derivative(parameter)
        np.testing.assert_allclose(
            numeric, exact, rtol=0, atol=1e-5 * np.abs(exact).max() + 1e-6 * np.abs(result.first_der).max()
        )


def test_the_components_multiply_to_the_power(emulator, params):
    k, z = np.geomspace(6e-4, 45, 20), np.array([0.05, 1.33, 4.9])
    growth, boost = emulator.predict_growth(params, z, error=True), emulator.predict_boost(params, k, z, error=True)
    linear, power = (
        emulator.predict_linear_power(params, k, error=True),
        emulator.predict_power(params, k, z, error=True),
    )
    np.testing.assert_allclose(growth.mean * boost.mean * linear.mean[:, None], power.mean, rtol=1e-10)
    np.testing.assert_allclose(emulator.pk(params, k, z), power.mean, rtol=1e-10)
    relative = [(growth.error / growth.mean) ** 2, (boost.error / boost.mean) ** 2]
    relative.append(((linear.error / linear.mean) ** 2)[:, None])
    np.testing.assert_allclose(np.sqrt(sum(relative)), power.error / power.mean, rtol=1e-8)


def test_error_and_derivatives_are_optional(emulator, params):
    everything = emulator.predict_power(params, error=True, first_der=True)
    for error in (False, True):
        for first_der in (False, True):
            result = emulator.predict_power(params, error=error, first_der=first_der)
            np.testing.assert_allclose(result.mean, everything.mean, rtol=1e-13)
            assert (result.error is not None) == error and (result.first_der is not None) == first_der
    with pytest.raises(ValueError, match="first_der=True"):
        emulator.predict_power(params).derivative("h")


def test_first_derivatives_against_class(emulator):
    """Fourth-order finite differences of CLASS runs, for d ln X times the prior width."""
    with np.load(Path(__file__).parent / "reference" / "derivatives.npz") as data:
        reference = dict(data)
    cosmo, k, z = dict(zip(emulator.parameters, reference["cosmo"])), reference["k"], reference["z"]
    results = {
        "power": emulator.predict_power(cosmo, k, z, first_der=True),
        "linear_power": emulator.predict_linear_power(cosmo, k, first_der=True),
        "growth": emulator.predict_growth(cosmo, z, first_der=True),
    }
    for quantity, result in results.items():
        for name, (low, high) in emulator.priors.items():
            difference = result.derivative(name) / result.mean - reference[f"{quantity}/{name}"]
            assert np.abs(difference).max() * (high - low) < 0.01


def test_the_trained_model_comes_with_the_package():
    from emupk import config

    assert config.default_model.is_file()
    assert Emulator.load().parameters == ["omega_cdm", "omega_b", "ln10^{10}A_s", "n_s", "h"]


@pytest.mark.parametrize("a_bary", [0.0, 0.7])
def test_derivative_of_the_baryon_feedback(emulator, params, a_bary):
    k, z, step = np.geomspace(1e-3, 40, 12), [0.0, 1.0], 0.01

    def predict(amplitude, **options):
        return emulator.predict_power(params, k, z, a_bary=amplitude, baryon_model="REF", **options)

    result = predict(a_bary, first_der=True, nuisance=True)
    assert result.parameters == (*emulator.parameters, "a_bary") and result.first_der.shape == (12, 2, 6)
    numeric = (predict(a_bary + step).mean - predict(a_bary - step).mean) / (2 * step)
    np.testing.assert_allclose(result.derivative("a_bary"), numeric, atol=1e-9 * result.mean.max())
    # the derivatives of the cosmological parameters are the same, and the default has only these
    default = predict(a_bary, first_der=True)
    assert default.parameters == tuple(emulator.parameters)
    np.testing.assert_array_equal(result.first_der[..., :5], default.first_der)
