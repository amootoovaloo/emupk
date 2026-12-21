"""Many semi-parametric Gaussian Processes, evaluated together."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import linalg


def polynomial(x: np.ndarray) -> np.ndarray:
    """Basis functions :math:`1`, :math:`x` and :math:`x^2`.

    Args:
        x: Points, of shape (n, d).

    Returns:
        The basis functions, of shape (n, 1 + 2 d).
    """
    return np.hstack([np.ones((len(x), 1)), x, x**2])


@dataclass(frozen=True)
class GPBank:
    r"""Trained GPs that share the same training inputs.

    Each GP is a second-order polynomial, with a Gaussian prior on its coefficients,
    plus a residual with an RBF kernel. Both are functions of the scaled inputs
    :math:`\mathbf{x} = \mathbf{W}(\boldsymbol\theta - \bar{\boldsymbol\theta})`.
    The mean prediction is

    .. math::

        f(\mathbf{x}) = \boldsymbol\phi(\mathbf{x})^\top \boldsymbol\beta
        + \sum_{n=1}^{N} k(\mathbf{x}, \mathbf{x}_n)\,\alpha_n,

    where :math:`\boldsymbol\phi = (1, \mathbf{x}, \mathbf{x}^2)`, and the kernel is

    .. math::

        k(\mathbf{x}, \mathbf{x}') = \sigma^2 \exp\left[-\frac{1}{2}
        \sum_{i=1}^{d} \frac{(x_i - x_i')^2}{\ell_i^2}\right].

    The shapes are for G GPs, N training points and d inputs.

    Attributes:
        x_train: Scaled training inputs, (N, d).
        mean_theta: Centre of the inputs, :math:`\bar{\boldsymbol\theta}`, (d,).
        whitening: Scaling matrix of the inputs, :math:`\mathbf{W}`, (d, d).
        log_params: Ln of the kernel variance :math:`\sigma^2`, then of the
            lengthscales :math:`\ell_i`, (G, 1 + d).
        log_noise: Ln of the noise variance, (G,).
        beta_var: Prior variance of the polynomial coefficients, (G,).
        beta: Posterior mean of the coefficients :math:`\boldsymbol\beta`, (G, 1 + 2 d).
        alpha: Kernel weights :math:`\alpha_n`, (G, N).
    """

    x_train: np.ndarray
    mean_theta: np.ndarray
    whitening: np.ndarray
    log_params: np.ndarray
    log_noise: np.ndarray
    beta_var: np.ndarray
    beta: np.ndarray
    alpha: np.ndarray

    def __len__(self) -> int:
        """Number of GPs."""
        return len(self.alpha)

    def predict(self, theta: np.ndarray, order: int = 0) -> list[np.ndarray]:
        """Mean predictions and their derivatives.

        Args:
            theta: The inputs, of shape (d,).
            order: Highest derivative to compute: 0, 1 or 2.

        Returns:
            The mean (G,) and, up to the given order, its first derivatives (G, d) and
            second derivatives (G, d, d).
        """
        x = self.whitening @ (theta - self.mean_theta)
        d = len(x)
        diff = self.x_train - x
        inv_sq_scale = np.exp(-2.0 * self.log_params[:, 1:])
        linear, quadratic = self.beta[:, 1 : 1 + d], self.beta[:, 1 + d :]

        # contribution of each training point to each GP, (G, N)
        weights = self._kernel(diff) * self.alpha
        residual = weights.sum(axis=1)
        out = [self.beta[:, 0] + linear @ x + quadratic @ x**2 + residual]
        if order >= 1:
            grad = linear + 2 * quadratic * x + (weights @ diff) * inv_sq_scale
            out.append(grad @ self.whitening)
        if order >= 2:
            pairs = (diff[:, :, None] * diff[:, None, :]).reshape(-1, d * d)
            hess = (weights @ pairs).reshape(-1, d, d)
            hess *= inv_sq_scale[:, :, None] * inv_sq_scale[:, None, :]
            i = np.arange(d)
            hess[:, i, i] += 2 * quadratic - inv_sq_scale * residual[:, None]
            out.append(self.whitening.T @ hess @ self.whitening)
        return out

    def variance(self, theta: np.ndarray) -> np.ndarray:
        """Predictive variances, including the noise.

        The first call factorises the training covariances, and keeps 8 N^2 bytes for
        each GP.

        Args:
            theta: The inputs, of shape (d,).

        Returns:
            The variances, of shape (G,).
        """
        x = self.whitening @ (theta - self.mean_theta)
        phi = polynomial(x[None])[0]
        prior = np.exp(self.log_params[:, 0]) + self.beta_var * (phi @ phi)
        cross = self._kernel(self.x_train - x) + np.outer(self.beta_var, polynomial(self.x_train) @ phi)
        solved = [linalg.solve_triangular(c, v, lower=True, check_finite=False) for c, v in zip(self._choleskys, cross)]
        explained = np.array([v @ v for v in solved])
        return np.maximum(prior - explained, 0.0) + np.exp(self.log_noise)

    def _kernel(self, diff: np.ndarray) -> np.ndarray:
        """Kernel of every GP, (G, n), for the differences (n, d) between two sets of points."""
        inv_sq_scale = np.exp(-2.0 * self.log_params[:, 1:])
        return np.exp(self.log_params[:, :1] - 0.5 * inv_sq_scale @ (diff**2).T)

    @cached_property
    def _choleskys(self) -> list[np.ndarray]:
        """Cholesky factor of the training covariance of every GP."""
        n = len(self.x_train)
        phi = polynomial(self.x_train)
        squares = (self.x_train[:, None] - self.x_train) ** 2
        out = []
        for params, noise, beta_var in zip(self.log_params, self.log_noise, self.beta_var):
            total = np.exp(params[0] - 0.5 * squares @ np.exp(-2.0 * params[1:])) + beta_var * phi @ phi.T
            total[np.diag_indices(n)] += np.exp(noise)
            out.append(linalg.cholesky(total, lower=True, overwrite_a=True, check_finite=False))
        return out
