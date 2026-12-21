r"""The matter power spectrum and its components, with errors and derivatives.

Everything is computed and interpolated as :math:`\ln P`, on a grid in
:math:`\ln k` and :math:`z`, and the exponential is taken once at the end.
:math:`k` is in :math:`h/\mathrm{Mpc}` and :math:`P` in
:math:`(\mathrm{Mpc}/h)^3`.
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

from emupk import config
from emupk.cosmology.baryons import baryon_feedback, feedback_at
from emupk.gp.interpolation import GridSpline
from emupk.gp.model import Model
from emupk.prediction import Prediction


class OutsidePriorError(ValueError):
    """A parameter is outside the prior box on which the emulator was trained."""


class Emulator:
    r"""The matter power spectrum for a dictionary of cosmological parameters.

    It is split as

    .. math::

        P(k, z) = A(z)\,[1 + q(k, z)]\,P_\mathrm{lin}(k, 0).

    The ``predict`` methods return each part, or :math:`P(k, z)`, as a
    `Prediction`: its mean and, if asked for, its error and first derivatives.
    `pk` returns the mean of :math:`P(k, z)` as an array.

    In every method, parameters outside the prior box raise `OutsidePriorError`. Use
    `in_prior` to check first, for example to return a log-likelihood of minus
    infinity in a sampler.

    Args:
        model: The trained model.

    Attributes:
        model: The trained model.
        priors: Lower and upper limit of each parameter.
        parameters: Names of the parameters, in order.
        k: Wavenumbers of the training grid, in :math:`h\,\mathrm{Mpc}^{-1}`.
        z: Redshifts of the training grid.
    """

    model: Model
    priors: dict
    parameters: list[str]
    k: np.ndarray
    z: np.ndarray

    def __init__(self, model: Model):
        self.model = model
        self.priors = {name: tuple(limits) for name, limits in model.setup["priors"].items()}
        self.parameters = model.parameters
        self.k, self.z = model.k, model.z
        self._spline = GridSpline(self.k, self.z)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Emulator":
        """Loads a trained emulator.

        Args:
            path: The ``.npz`` file of a model. By default, the one of the package.

        Returns:
            The emulator.
        """
        return cls(Model.load(config.default_model if path is None else path))

    def in_prior(self, cosmo: dict) -> bool:
        """Whether the parameters are inside the prior box.

        Args:
            cosmo: Cosmological parameters, by name.

        Returns:
            True if every parameter is within its limits.
        """
        return not self._outside(cosmo)

    def predict_growth(
        self, cosmo: dict, z: np.ndarray | None = None, error: bool = False, first_der: bool = False
    ) -> Prediction:
        r"""Growth of the linear power spectrum.

        .. math::

            A(z) = \frac{P_\mathrm{lin}(k, z)}{P_\mathrm{lin}(k, 0)}

        It is measured at the smallest :math:`k`, because massive neutrinos make the
        growth depend slightly on :math:`k`.

        Args:
            cosmo: Cosmological parameters, by name.
            z: Redshifts, increasing. Training grid by default.
            error: Whether to compute the :math:`1\sigma` error.
            first_der: Whether to compute the first derivatives.

        Returns:
            The prediction, of shape :math:`(n_z{,})`.
        """
        _, z = self._grid(None, z)
        return self._predict(cosmo, ("growth",), self.k[:1], z, error, first_der, lambda x: x[0])

    def predict_linear_power(
        self, cosmo: dict, k: np.ndarray | None = None, error: bool = False, first_der: bool = False
    ) -> Prediction:
        r"""Linear power spectrum today, :math:`P_\mathrm{lin}(k, 0)`.

        Args:
            cosmo: Cosmological parameters, by name.
            k: Wavenumbers in :math:`h\,\mathrm{Mpc}^{-1}`, increasing. Training grid by default.
            error: Whether to compute the :math:`1\sigma` error.
            first_der: Whether to compute the first derivatives.

        Returns:
            The prediction in :math:`(\mathrm{Mpc}/h)^3`, of shape :math:`(n_k{,})`.
        """
        k, _ = self._grid(k, None)
        return self._predict(cosmo, ("linear_power",), k, self.z[:1], error, first_der, lambda x: x[:, 0])

    def predict_boost(
        self,
        cosmo: dict,
        k: np.ndarray | None = None,
        z: np.ndarray | None = None,
        error: bool = False,
        first_der: bool = False,
    ) -> Prediction:
        r"""Effect of non-linear clustering, :math:`1 + q(k, z)`.

        Args:
            cosmo: Cosmological parameters, by name.
            k: Wavenumbers in :math:`h\,\mathrm{Mpc}^{-1}`, increasing. Training grid by default.
            z: Redshifts, increasing. Training grid by default.
            error: Whether to compute the :math:`1\sigma` error.
            first_der: Whether to compute the first derivatives.

        Returns:
            The prediction, of shape :math:`(n_k, n_z)`.
        """
        return self._predict(cosmo, ("nonlinear_boost",), *self._grid(k, z), error, first_der)

    def predict_power(
        self,
        cosmo: dict,
        k: np.ndarray | None = None,
        z: np.ndarray | None = None,
        error: bool = False,
        first_der: bool = False,
        a_bary: float = 0.0,
        baryon_model: str = "AGN",
        nuisance: bool = False,
    ) -> Prediction:
        r"""Non-linear power spectrum, :math:`P(k, z)`.

        Args:
            cosmo: Cosmological parameters, by name.
            k: Wavenumbers in :math:`h\,\mathrm{Mpc}^{-1}`, increasing. Training grid by default.
            z: Redshifts, increasing. Training grid by default.
            error: Whether to compute the :math:`1\sigma` error.
            first_der: Whether to compute the first derivatives.
            a_bary: Baryon feedback: 0 is none, and 1 the published fit.
            baryon_model: ``"AGN"``, ``"REF"`` or ``"DBLIM"``.
            nuisance: Whether the last derivative is that of ``a_bary``.

        Returns:
            The prediction in :math:`(\mathrm{Mpc}/h)^3`, of shape :math:`(n_k, n_z)`.
        """
        k, z = self._grid(k, z)
        # the feedback does not depend on the cosmological parameters
        factor = baryon_feedback(k, z, a_bary, baryon_model) if a_bary else 1.0
        result = self._predict(cosmo, tuple(self.model.components), k, z, error, first_der, factor=factor)
        if not (first_der and nuisance):
            return result
        # the feedback is linear in its amplitude
        slope = baryon_feedback(k, z, 1.0, baryon_model) - 1.0
        return result._with_derivative("a_bary", result.mean / factor * slope)

    def _predict(self, cosmo, names, k, z, error, first_der, select=lambda x: x, factor=1.0) -> Prediction:
        """The product of the named components and a factor, from the sum of their logarithms."""
        theta = self._theta(cosmo)
        logs, variance = [0.0] * (1 + first_der), 0.0
        for name in names:
            terms = self.model.log_component(name, theta, int(first_der))
            logs = [total + self._spline.on_grid(term, k, z) for total, term in zip(logs, terms)]
            if error:
                variance = variance + (self._spline.on_grid(self.model.log_error(name, theta), k, z) ** 2).sum(axis=-1)
        mean = select(factor * np.exp(logs[0]))
        return Prediction(
            mean,
            mean * select(np.sqrt(variance)) if error else None,
            mean[..., None] * select(logs[1]) if first_der else None,
            tuple(self.parameters),
        )

    def pk(
        self,
        cosmo: dict,
        k: np.ndarray | None = None,
        z: np.ndarray | None = None,
        a_bary: float = 0.0,
        baryon_model: str = "AGN",
    ) -> np.ndarray:
        r"""Mean of the non-linear :math:`P(k, z)`, as an array.

        Args:
            cosmo: Cosmological parameters, by name.
            k: Wavenumbers in :math:`h\,\mathrm{Mpc}^{-1}`, increasing. Training grid by default.
            z: Redshifts, increasing. Training grid by default.
            a_bary: Baryon feedback: 0 is none, and 1 the published fit.
            baryon_model: ``"AGN"``, ``"REF"`` or ``"DBLIM"``.

        Returns:
            :math:`P` in :math:`(\mathrm{Mpc}/h)^3`, of shape :math:`(n_k, n_z)`.
        """
        theta = self._theta(cosmo)
        k, z = self._grid(k, z)
        spline = RectBivariateSpline(np.log(self.k), self.z, self.model.log_pk(theta)[0])
        pk = np.exp(spline(np.log(k), z))
        return pk * baryon_feedback(k, z, a_bary, baryon_model) if a_bary else pk

    def pk_at(
        self, cosmo: dict, k: np.ndarray, z: np.ndarray, a_bary: float = 0.0, baryon_model: str = "AGN"
    ) -> np.ndarray:
        r"""Mean of the non-linear :math:`P` at pairs of :math:`k` and :math:`z`.

        Args:
            cosmo: Cosmological parameters, by name.
            k: Wavenumbers in :math:`h\,\mathrm{Mpc}^{-1}`, in any order.
            z: Redshifts, broadcast against :math:`k`.
            a_bary: Baryon feedback: 0 is none, and 1 the published fit.
            baryon_model: ``"AGN"``, ``"REF"`` or ``"DBLIM"``.

        Returns:
            :math:`P` in :math:`(\mathrm{Mpc}/h)^3`, of the broadcast shape.
        """
        theta = self._theta(cosmo)
        k, z = np.broadcast_arrays(np.asarray(k, dtype=float), z)
        self._grid(k, z)
        spline = RectBivariateSpline(np.log(self.k), self.z, self.model.log_pk(theta)[0])
        pk = np.exp(spline.ev(np.log(k), z))
        return pk * feedback_at(k, z, a_bary, baryon_model) if a_bary else pk

    def log_pk_covariance(self, cosmo: dict, k: np.ndarray | None = None, z: np.ndarray | None = None) -> np.ndarray:
        r"""Covariance of the error of :math:`\ln P` between all points of a grid.

        For the covariance of :math:`P` itself, multiply by the outer product of
        :math:`P`.

        Args:
            cosmo: Cosmological parameters, by name.
            k: Wavenumbers in :math:`h\,\mathrm{Mpc}^{-1}`, increasing. Training grid by default.
            z: Redshifts, increasing. Training grid by default.

        Returns:
            The covariance, of shape :math:`(n_k n_z, n_k n_z)`, in the order of
            ``pk(...).ravel()``.
        """
        theta = self._theta(cosmo)
        k, z = self._grid(k, z)
        shape = (len(k), len(z))
        covariance = np.zeros((len(k) * len(z),) * 2)
        for name in self.model.components:
            patterns = self._spline.on_grid(self.model.log_error(name, theta), k, z)
            flat = np.broadcast_to(patterns, shape + patterns.shape[2:]).reshape(len(covariance), -1)
            covariance += flat @ flat.T
        return covariance

    def pk_derivatives(
        self, cosmo: dict, k: np.ndarray | None = None, z: np.ndarray | None = None, order: int = 2
    ) -> tuple[np.ndarray, ...]:
        r"""First and second derivatives of :math:`P(k, z)`, without baryon feedback.

        The gradient has one more axis than :math:`P`, for the parameters, and the
        Hessian has two.

        Args:
            cosmo: Cosmological parameters, by name.
            k: Wavenumbers in :math:`h\,\mathrm{Mpc}^{-1}`, increasing. Training grid by default.
            z: Redshifts, increasing. Training grid by default.
            order: Highest derivative to compute: 1 or 2.

        Returns:
            :math:`P`, of shape :math:`(n_k, n_z)`, its gradient and, for order 2, its Hessian.

        Raises:
            ValueError: If the order is not 1 or 2.
        """
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        theta = self._theta(cosmo)
        k, z = self._grid(k, z)
        log_pk, grad, *hess = (self._spline.on_grid(term, k, z) for term in self.model.log_pk(theta, order))
        pk = np.exp(log_pk)
        out = [pk, pk[..., None] * grad]
        if order == 2:
            outer = grad[..., :, None] * grad[..., None, :]
            out.append(pk[..., None, None] * (hess[0] + outer))
        return tuple(out)

    def _outside(self, cosmo: dict) -> list[str]:
        """A message for each parameter outside its limits."""
        if set(cosmo) != set(self.parameters):
            raise ValueError(f"expected the parameters {self.parameters}, got {list(cosmo)}")
        return [
            f"{name} = {cosmo[name]:g} is outside [{low:g}, {high:g}]"
            for name, (low, high) in self.priors.items()
            if not low <= cosmo[name] <= high
        ]

    def _theta(self, cosmo: dict) -> np.ndarray:
        """The parameters as an array, after checking that they are inside the prior box."""
        outside = self._outside(cosmo)
        if outside:
            raise OutsidePriorError("the emulator was not trained here: " + "; ".join(outside))
        return np.array([cosmo[name] for name in self.parameters], dtype=float)

    def _grid(self, k, z) -> tuple[np.ndarray, np.ndarray]:
        """The arrays k and z, or the training grid, after checking their range."""
        k = self.k if k is None else np.atleast_1d(k)
        z = self.z if z is None else np.atleast_1d(z)
        for name, new, grid in (("k", k, self.k), ("z", z, self.z)):
            if not (new.min() >= grid[0] * (1 - 1e-12) and new.max() <= grid[-1] * (1 + 1e-12)):
                raise ValueError(f"{name} must be between {grid[0]:g} and {grid[-1]:g}")
        return k, z
