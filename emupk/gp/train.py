"""Training of the emulator: a semi-parametric GP for each principal component.

Each GP is a second-order polynomial with a Gaussian prior on its coefficients, plus
a residual with an RBF kernel (see `emupk.gp.bank.GPBank`). The coefficients are
marginalised analytically, and the kernel parameters maximise the evidence.
"""

from multiprocessing import get_context

import numpy as np
from scipy import linalg
from scipy.optimize import minimize

from emupk import config
from emupk.config import Setup
from emupk.gp.bank import GPBank, polynomial
from emupk.gp.model import Component, Model, log_primordial


def log_parts(data: dict) -> dict[str, np.ndarray]:
    r"""Splits the spectra into the components of the model.

    Args:
        data: The result of `emupk.cosmology.simulate.simulate`.

    Returns:
        :math:`\ln P_\mathrm{lin}(k, 0)`, :math:`\ln A(z)` and
        :math:`\ln[1 + q(k, z)]` for every cosmology, by the name of the component.
    """
    linear, nonlinear = np.log(data["linear"]), np.log(data["nonlinear"])
    linear_power = linear[:, :, 0]
    growth = linear[:, 0, :] - linear[:, 0, :1]
    boost = nonlinear - linear_power[:, :, None] - growth[:, None, :]
    return {"linear_power": linear_power, "growth": growth, "nonlinear_boost": boost}


def negative_log_evidence(params, y, prior, squares) -> tuple[float, np.ndarray]:
    r"""Negative log-evidence of one GP, and its gradient.

    .. math::

        -\ln p(\mathbf{y}) = \frac{1}{2}\mathbf{y}^\top \mathbf{K}^{-1} \mathbf{y}
        + \frac{1}{2}\ln|\mathbf{K}| + \frac{n}{2}\ln 2\pi,

    where :math:`\mathbf{K}` is the sum of the kernel, the covariance from the
    polynomial and the noise.

    Args:
        params: Ln of the kernel variance, of the lengthscales and of the noise
            variance, of shape (d + 2,).
        y: The targets, of shape (n,).
        prior: Covariance of the targets from the polynomial, (n, n).
        squares: Squared differences between the inputs, (d, n, n).

    Returns:
        The negative log-evidence, and its gradient with respect to params.
    """
    n = len(y)
    inv_sq_scale = np.exp(-2.0 * params[1:-1])
    kernel = np.exp(params[0] - 0.5 * np.tensordot(inv_sq_scale, squares, 1))
    noise = np.exp(params[-1])
    total = kernel + prior
    total[np.diag_indices(n)] += noise
    try:
        chol = linalg.cholesky(total, lower=True, overwrite_a=True, check_finite=False)
    except linalg.LinAlgError:
        return 1e25, np.zeros(len(params))
    eta = linalg.cho_solve((chol, True), y)
    inverse = linalg.lapack.dpotri(chol, lower=1)[0]
    inverse = np.tril(inverse) + np.tril(inverse, -1).T
    bracket = np.outer(eta, eta) - inverse
    weighted = bracket * kernel
    grad = np.concatenate(
        [[weighted.sum()], np.tensordot(squares, weighted, 2) * inv_sq_scale, [noise * np.trace(bracket)]]
    )
    value = 0.5 * y @ eta + np.log(np.diag(chol)).sum() + 0.5 * n * np.log(2 * np.pi)
    return value, -0.5 * grad


def fit_gp(job) -> dict[str, np.ndarray]:
    """Trains one GP.

    Args:
        job: The inputs, of shape (n, d), and the targets, of shape (n,).

    Returns:
        The values of the GP for the fields of a `GPBank` that are not shared.

    Raises:
        RuntimeError: If the covariance is not positive definite at any starting
            point.
    """
    x, y = job
    d = x.shape[1]
    scale = y.std()
    y = y / scale
    phi = polynomial(x)
    settings = config.training
    prior = settings.prior_variance * phi @ phi.T
    squares = np.array([(x[:, [i]] - x[:, i]) ** 2 for i in range(d)])
    bounds = [settings.log_amplitude_bounds] + [settings.log_scale_bounds] * d + [settings.log_noise_bounds]
    fits = [
        minimize(
            negative_log_evidence,
            np.r_[0.0, np.full(d, start), settings.log_noise_start],
            (y, prior, squares),
            "L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": settings.max_iterations},
        )
        for start in settings.log_scale_starts
    ]
    best = min(fits, key=lambda fit: fit.fun)
    if best.fun >= 1e25:
        raise RuntimeError("the covariance matrix is not positive definite at any starting point")
    log_amplitude, *log_scales, log_noise = best.x

    kernel = np.exp(log_amplitude - 0.5 * np.tensordot(np.exp(-2.0 * np.array(log_scales)), squares, 1))
    total = kernel + prior + np.exp(log_noise) * np.eye(len(y))
    alpha = linalg.cho_solve(linalg.cho_factor(total, lower=True), y)
    # back to the units of the target
    return {
        "log_params": np.r_[log_amplitude + 2 * np.log(scale), log_scales],
        "log_noise": log_noise + 2 * np.log(scale),
        "beta_var": settings.prior_variance * scale**2,
        "beta": scale * settings.prior_variance * phi.T @ alpha,
        "alpha": alpha / scale,
    }


def train(data: dict, setup: Setup, workers: int = 4) -> Model:
    """Trains the emulator.

    Args:
        data: The result of `emupk.cosmology.simulate.simulate`.
        setup: The setup with which it was made.
        workers: Number of processes.

    Returns:
        The trained model.
    """
    names = list(setup.priors)
    low, high = setup.bounds
    centre, whitening = 0.5 * (low + high), np.diag(2.0 / (high - low))
    k, z, points = data["k"], data["z"], data["points"]
    parts = log_parts(data)
    parts["linear_power"] = parts["linear_power"] - np.array(
        [log_primordial(dict(zip(names, p)), k)[0] for p in points]
    )

    components = {}
    with get_context("spawn").Pool(workers) as pool:
        for name, values in parts.items():
            # neither P_lin, once its exact part is removed, nor its growth depends on these
            inputs = [
                i for i, p in enumerate(names) if name == "nonlinear_boost" or p not in config.training.exact_in_linear
            ]
            x = ((points - centre) @ whitening)[:, inputs]
            flat = values.reshape(len(values), -1)
            mean = flat.mean(axis=0)
            u, s, patterns = np.linalg.svd(flat - mean, full_matrices=False)
            left_out = np.sqrt(np.append(np.cumsum(s[::-1] ** 2)[::-1], 0.0) / flat.size)
            count = max(1, int(np.argmax(left_out <= config.training.pca_tolerance[name])))
            weights = (u * s)[:, :count]
            fits = pool.map(fit_gp, [(x, w) for w in weights.T], chunksize=1)
            bank = GPBank(
                x,
                centre[inputs],
                whitening[np.ix_(inputs, inputs)],
                **{key: np.array([fit[key] for fit in fits]) for key in fits[0]},
            )
            # the next components, times the rms of their weights
            rest = np.cumsum(s[count:] ** 2) / np.sum(s[count:] ** 2)
            kept = count + int(np.argmax(rest >= 1 - config.training.left_out_tolerance)) + 1
            scaled = s[count:kept, None] / np.sqrt(len(flat)) * patterns[count:kept]
            components[name] = Component(bank, np.array(inputs), mean, patterns[:count], scaled.astype(np.float32))
    return Model(components, k, z, setup.as_dict())
