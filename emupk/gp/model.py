r"""The trained model: its three components, and its file format.

.. math::

    \ln P(k, z) = \ln P_\mathrm{lin}(k, 0) + \ln A(z) + \ln[1 + q(k, z)]

The components are

- ``linear_power``, :math:`P_\mathrm{lin}(k, 0)`: the linear power spectrum today
- ``growth``, :math:`A(z)`: its growth with redshift, equal to 1 today
- ``nonlinear_boost``, :math:`1 + q(k, z)`: the effect of non-linear clustering
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from emupk import config
from emupk.gp.bank import GPBank


def log_primordial(params: dict, k: np.ndarray) -> tuple[np.ndarray, dict, dict]:
    r"""The exact dependence of :math:`\ln P_\mathrm{lin}` on :math:`A_s` and :math:`n_s`.

    .. math::

        \ln(10^{10} A_s) + n_s \ln\frac{k h}{k_\mathrm{pivot}}

    Args:
        params: Cosmological parameters, by name.
        k: Wavenumbers in h/Mpc, of shape (nk,).

    Returns:
        The values (nk,), the non-zero first derivatives by parameter, and the
        non-zero second derivatives by pair of parameters.
    """
    a_s, n_s, h = params["ln10^{10}A_s"], params["n_s"], params["h"]
    tilt = np.log(k * h / config.physics.k_pivot)
    one = np.ones_like(k)
    first = {"ln10^{10}A_s": one, "n_s": tilt, "h": n_s / h * one}
    second = {("n_s", "h"): one / h, ("h", "n_s"): one / h, ("h", "h"): -n_s / h**2 * one}
    return a_s + n_s * tilt, first, second


@dataclass(frozen=True)
class Component:
    r"""One component of :math:`\ln P`: a mean plus patterns weighted by GPs.

    The shapes are for M grid points, G GPs, d' inputs and R further patterns.

    Attributes:
        bank: The GPs, one for the weight of each pattern.
        inputs: Which of the parameters the GPs use, (d',).
        mean: Mean over the training set, (M,).
        patterns: Principal components, (G, M).
        left_out: The next principal components, times the rms of their weights,
            (R, M). They are only used in the error.
    """

    bank: GPBank
    inputs: np.ndarray
    mean: np.ndarray
    patterns: np.ndarray
    left_out: np.ndarray

    def predict(self, theta: np.ndarray, order: int) -> list[np.ndarray]:
        """Values and derivatives with respect to all d parameters.

        Args:
            theta: The parameters, of shape (d,).
            order: Highest derivative to compute: 0, 1 or 2.

        Returns:
            The values (M,) and, up to the given order, their first derivatives (M, d)
            and second derivatives (M, d, d).
        """
        d = len(theta)
        terms = self.bank.predict(theta[self.inputs], order)
        out = [self.mean + terms[0] @ self.patterns]
        for n, term in enumerate(terms[1:], start=1):
            full = np.zeros((len(self.mean),) + (d,) * n)
            full[(slice(None),) + np.ix_(*[self.inputs] * n)] = np.tensordot(self.patterns, term, (0, 0))
            out.append(full)
        return out

    def error_patterns(self, theta: np.ndarray) -> np.ndarray:
        """Independent one-sigma patterns of the error.

        They come from the predictive variance of the GPs, and from the principal
        components that were left out.

        Args:
            theta: The parameters, of shape (d,).

        Returns:
            The patterns, of shape (G + R, M).
        """
        from_gps = np.sqrt(self.bank.variance(theta[self.inputs]))[:, None] * self.patterns
        return np.concatenate([from_gps, self.left_out])


@dataclass(frozen=True)
class Model:
    """The three components on a grid of k and z, and how they were made.

    Attributes:
        components: The components, by name.
        k: Wavenumbers in h/Mpc, (nk,).
        z: Redshifts, (nz,).
        setup: The `config.Setup` of the training set, as a dictionary.
    """

    components: dict[str, Component]
    k: np.ndarray
    z: np.ndarray
    setup: dict

    @property
    def parameters(self) -> list[str]:
        """Names of the cosmological parameters, in order."""
        return list(self.setup["priors"])

    def log_component(self, name: str, theta: np.ndarray, order: int = 0) -> list[np.ndarray]:
        """Ln of one component, and its derivatives.

        Args:
            name: Name of the component.
            theta: The parameters, of shape (d,).
            order: Highest derivative to compute: 0, 1 or 2.

        Returns:
            The values and, up to the given order, their derivatives, with the
            parameters on the last axes. The first two axes are k and z, of length 1 if
            the component does not depend on them.
        """
        d, nk, nz = len(theta), len(self.k), len(self.z)
        shape = {"linear_power": (nk, 1), "growth": (1, nz), "nonlinear_boost": (nk, nz)}[name]
        terms = [term.reshape(shape + term.shape[1:]) for term in self.components[name].predict(theta, order)]
        if name == "linear_power":
            names = self.parameters
            value, first, second = log_primordial(dict(zip(names, theta)), self.k)
            exact = [value, np.zeros((nk, d)), np.zeros((nk, d, d))]
            for a, term in first.items():
                exact[1][:, names.index(a)] = term
            for (a, b), term in second.items():
                exact[2][:, names.index(a), names.index(b)] = term
            terms = [term + known[:, None] for term, known in zip(terms, exact)]
        return terms

    def log_pk(self, theta: np.ndarray, order: int = 0) -> list[np.ndarray]:
        r"""Value of :math:`\ln P(k, z)`, and its derivatives.

        Args:
            theta: The parameters, of shape (d,).
            order: Highest derivative to compute: 0, 1 or 2.

        Returns:
            The values (nk, nz) and, up to the given order, their first derivatives
            (nk, nz, d) and second derivatives (nk, nz, d, d).
        """
        parts = [self.log_component(name, theta, order) for name in self.components]
        return [sum(part[n] for part in parts) for n in range(order + 1)]

    def log_error(self, name: str, theta: np.ndarray) -> np.ndarray:
        """One-sigma patterns of the error of ln of one component.

        Args:
            name: Name of the component.
            theta: The parameters, of shape (d,).

        Returns:
            The patterns, with the shape of the component and a last axis for the
            patterns. Each is fully correlated over k and z, and independent of the
            others.
        """
        shape = self.log_component(name, theta)[0].shape
        return self.components[name].error_patterns(theta).T.reshape(shape + (-1,))

    def save(self, path: str | Path) -> None:
        """Saves the model to one .npz file.

        Args:
            path: The file to write.
        """
        arrays = {"k": self.k, "z": self.z, "setup": json.dumps(self.setup)}
        for name, part in self.components.items():
            for owner in (part, part.bank):
                arrays |= {f"{name}/{f.name}": getattr(owner, f.name) for f in fields(owner) if f.name != "bank"}
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        """Loads a model written by `save`.

        Args:
            path: The file to read.

        Returns:
            The model.
        """
        with np.load(path, allow_pickle=False) as data:

            def read(kind, name):
                return {f.name: data[f"{name}/{f.name}"] for f in fields(kind) if f.name != "bank"}

            names = ("linear_power", "growth", "nonlinear_boost")
            components = {name: Component(GPBank(**read(GPBank, name)), **read(Component, name)) for name in names}
            return cls(components, data["k"], data["z"], json.loads(str(data["setup"])))
