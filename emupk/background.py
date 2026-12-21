r"""Expansion history and distances in flat :math:`\Lambda`\ CDM, without CLASS."""

import numpy as np
from scipy.interpolate import CubicSpline

from emupk.config import physics


def _momentum_quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for integrals over the neutrino momentum, over its temperature."""
    nodes, weights = np.polynomial.legendre.leggauss(80)
    momentum = 15.0 * (nodes + 1.0)
    return momentum, 15.0 * weights * momentum**2 / (np.exp(momentum) + 1.0)


class Background:
    r"""Expansion rate and distances for one cosmology.

    The universe is flat, with massive neutrinos. The gradients are with respect to
    `parameters`. They follow from

    .. math::

        E(z)^2 = 1 + \frac{S(z)}{h^2},

    where :math:`S` is linear in :math:`\omega_\mathrm{cdm} + \omega_b`.

    Args:
        params: Cosmological parameters, by name.
        M_tot: Sum of the neutrino masses, in eV.
        z_max: Largest redshift at which distances are needed.

    Attributes:
        parameters: Names of the parameters on which the background depends.
        omega_m: Density of matter today, including the massive neutrinos, over
            the critical density.
    """

    parameters = ("omega_cdm", "omega_b", "h")
    _momentum, _weights = _momentum_quadrature()

    def __init__(self, params: dict, M_tot: float, z_max: float):
        h2 = params["h"] ** 2
        self._photons = physics.omega_photon_h2 / h2
        self._massless = physics.n_massless * 7 / 8 * (4 / 11) ** (4 / 3) * self._photons
        self._mass = M_tot / physics.n_massive / (physics.neutrino_temperature * physics.t_cmb * physics.boltzmann)
        self._cold = (params["omega_cdm"] + params["omega_b"]) / h2
        neutrinos = float(self._neutrinos(np.zeros(1))[0])
        self.omega_m = self._cold + neutrinos
        self._lambda = 1.0 - self.omega_m - self._photons - self._massless
        self._h = params["h"]
        z = np.linspace(0.0, z_max, 1001)
        expansion = self.expansion(z)
        self._distance = CubicSpline(z, physics.hubble_distance / expansion).antiderivative()
        slopes = -physics.hubble_distance * self.log_expansion_gradient(z) / expansion
        self._distance_gradient = CubicSpline(z, slopes, axis=1).antiderivative()

    def expansion(self, z: np.ndarray) -> np.ndarray:
        """Expansion rate, :math:`E(z) = H(z) / H_0`.

        Args:
            z: Redshifts.

        Returns:
            E(z), of the same shape.
        """
        z = np.asarray(z, dtype=float)
        radiation = (self._photons + self._massless) * (1 + z) ** 4
        return np.sqrt(self._cold * (1 + z) ** 3 + radiation + self._neutrinos(z) + self._lambda)

    def distance(self, z: np.ndarray) -> np.ndarray:
        r"""Comoving distance.

        .. math::

            \chi(z) = \frac{c}{H_0} \int_0^z \frac{\mathrm{d}z'}{E(z')}

        Args:
            z: Redshifts, up to z_max.

        Returns:
            Distances in Mpc/h, of the same shape.
        """
        return self._distance(z)

    # Gradients with respect to the parameters. They follow from
    # E(z)^2 = 1 + S(z) / h^2, where S is linear in omega_cdm + omega_b.

    @property
    def log_omega_m_gradient(self) -> np.ndarray:
        r"""Gradient of :math:`\ln\Omega_m`, of shape (3,)."""
        matter = 1 / (self.omega_m * self._h**2)
        return np.array([matter, matter, -2 / self._h])

    def log_expansion_gradient(self, z: np.ndarray) -> np.ndarray:
        r"""Gradient of :math:`\ln E(z)`.

        Args:
            z: Redshifts, of shape (nz,).

        Returns:
            The gradient, of shape (3, nz).
        """
        squared = self.expansion(z) ** 2
        matter = 0.5 * ((1 + z) ** 3 - 1) / (self._h**2 * squared)
        return np.array([matter, matter, -(squared - 1) / (self._h * squared)])

    def distance_gradient(self, z: np.ndarray) -> np.ndarray:
        """Gradient of the comoving distance.

        Args:
            z: Redshifts, of shape (nz,).

        Returns:
            The gradient in Mpc/h, of shape (3, nz).
        """
        return self._distance_gradient(z)

    def _neutrinos(self, z: np.ndarray) -> np.ndarray:
        """Density of the massive neutrinos at z, over the critical density today."""
        energy = np.sqrt(self._momentum**2 + (self._mass / (1 + z[..., None])) ** 2)
        per_photon = 15 / np.pi**4 * physics.neutrino_temperature**4 * (energy @ self._weights)
        return physics.n_massive * per_photon * self._photons * (1 + z) ** 4
