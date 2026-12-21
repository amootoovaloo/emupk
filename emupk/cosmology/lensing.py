r"""Weak lensing angular power spectra from the emulator, in the Limber approximation.

.. math::

    C_\ell^{ij} = \int \mathrm{d}\chi\,\frac{W_i(\chi)\,W_j(\chi)}{\chi^2}\,
    P\left(\frac{\ell + 1/2}{\chi}, z(\chi)\right)

The kernel of each redshift bin is :math:`W_i = g_i - A_\mathrm{IA} I_i`, with the
lensing efficiency

.. math::

    g_i(\chi) = \frac{3 \Omega_m H_0^2}{2 c^2}\,(1 + z)\,\chi
    \int_\chi^\infty \mathrm{d}\chi'\,n_i(\chi')\,\frac{\chi' - \chi}{\chi'}

and the intrinsic alignment kernel

.. math::

    I_i(\chi) = \frac{C_1 \rho_\mathrm{crit} \Omega_m}{D(z)}\,n_i(\chi),
    \qquad D(z) = \sqrt{A(z)}.

No CLASS run is needed: :math:`P(k, z)` and the growth come from the emulator, and
distances from `emupk.cosmology.background`.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RectBivariateSpline

from emupk import config
from emupk.cosmology.background import Background
from emupk.cosmology.baryons import feedback_at, feedback_slope_at
from emupk.emulator import Emulator
from emupk.gp.interpolation import GridSpline
from emupk.prediction import Prediction


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Weights of the trapezoidal rule for the points x."""
    steps = np.diff(x)
    return 0.5 * (np.append(steps, 0.0) + np.insert(steps, 0, 0.0))


@dataclass(frozen=True)
class RedshiftBins:
    r"""Redshift distributions of the sources.

    Every distribution is normalised to one, and is linear between the redshifts.

    Attributes:
        z: Redshifts, increasing, of shape :math:`(n_z{,})`.
        n: Distribution of each bin, of shape :math:`(n_\mathrm{bins}, n_z)`.

    Raises:
        ValueError: If ``z`` does not increase, or ``n`` is negative or of the wrong shape.
    """

    z: np.ndarray
    n: np.ndarray

    def __post_init__(self):
        """Checks and normalises the distributions."""
        z, n = np.asarray(self.z, dtype=float), np.atleast_2d(np.asarray(self.n, dtype=float))
        if n.shape[1] != len(z) or np.any(np.diff(z) <= 0) or z[0] < 0 or np.any(n < 0):
            raise ValueError("z must increase from z >= 0, and n must be positive with shape (nbins, len(z))")
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "n", n / (n @ _trapezoid_weights(z))[:, None])

    @classmethod
    def gaussian(cls, centres: np.ndarray, widths: float | np.ndarray, z: np.ndarray) -> "RedshiftBins":
        """Gaussian distributions.

        Args:
            centres: Mean redshift of each bin.
            widths: Standard deviation, one for all bins or one for each.
            z: Redshifts at which to tabulate them.

        Returns:
            The redshift bins.
        """
        centres, widths = np.broadcast_arrays(np.atleast_1d(centres), widths)
        return cls(z, np.exp(-0.5 * ((z - centres[:, None]) / widths[:, None]) ** 2))

    @classmethod
    def smail(cls, z0: np.ndarray, z: np.ndarray, alpha: float = 2.0, beta: float = 1.5) -> "RedshiftBins":
        r"""Distributions of the form of Smail et al. 1994.

        .. math::

            n(z) \propto z^\alpha \exp\left[-\left(\frac{z}{z_0}\right)^\beta\right]

        Args:
            z0: Characteristic redshift :math:`z_0` of each bin.
            z: Redshifts at which to tabulate them.
            alpha: Power :math:`\alpha` of :math:`z` at low redshift.
            beta: Steepness :math:`\beta` of the cut-off at high redshift.

        Returns:
            The redshift bins.
        """
        return cls(z, z**alpha * np.exp(-((z / np.atleast_1d(z0)[:, None]) ** beta)))


@dataclass(frozen=True)
class LensingSpectra:
    r"""The terms of :math:`C_\ell`, each of shape :math:`(n_\ell, n_\mathrm{bins}, n_\mathrm{bins})`.

    The intrinsic alignment terms are positive numbers, for an amplitude
    :math:`A_\mathrm{IA} = 1`.

    Attributes:
        ells: The multipoles :math:`\ell`.
        shear: Cosmic shear.
        shear_intrinsic: Shear and intrinsic alignment.
        intrinsic: Intrinsic alignment with itself.
    """

    ells: np.ndarray
    shear: np.ndarray
    shear_intrinsic: np.ndarray
    intrinsic: np.ndarray

    def total(self, a_ia: float = 0.0) -> np.ndarray:
        r"""Observed spectrum, including intrinsic alignments.

        .. math::

            C_\ell = C_\ell^\mathrm{shear}
            - A_\mathrm{IA}\,C_\ell^\mathrm{shear\text{-}intrinsic}
            + A_\mathrm{IA}^2\,C_\ell^\mathrm{intrinsic}

        Args:
            a_ia: Amplitude :math:`A_\mathrm{IA}` of the intrinsic alignments.

        Returns:
            :math:`C_\ell`, of shape :math:`(n_\ell, n_\mathrm{bins}, n_\mathrm{bins})`.
        """
        return self.shear - a_ia * self.shear_intrinsic + a_ia**2 * self.intrinsic


class WeakLensing:
    r"""Tomographic lensing spectra from an emulator.

    Args:
        emulator: The emulator of :math:`P(k, z)`.
        bins: Redshift distributions of the sources.
        ells: The multipoles :math:`\ell`.
        steps: Number of redshifts in the integrals.

    Attributes:
        emulator: The emulator of :math:`P(k, z)`.
        ells: The multipoles :math:`\ell`.

    Raises:
        ValueError: If the bins extend beyond the redshifts of the emulator.
    """

    emulator: Emulator
    ells: np.ndarray

    def __init__(self, emulator: Emulator, bins: RedshiftBins, ells: np.ndarray, steps: int = config.lensing.steps):
        if bins.z[-1] > emulator.z[-1]:
            raise ValueError(f"the redshift bins must end at z = {emulator.z[-1]:g} or below")
        self.emulator = emulator
        # the integrals start at the observer, where they vanish, so leave out z = 0
        self._z = np.linspace(0.0, bins.z[-1], steps + 1)[1:]
        self._n = np.array([np.interp(self._z, bins.z, n, left=0.0) for n in bins.n])
        self.ells = np.atleast_1d(np.asarray(ells, dtype=float))

    def spectra(
        self, cosmo: dict, a_bary: float = 0.0, baryon_model: str = "AGN", ia_slope: float = 0.0
    ) -> LensingSpectra:
        r"""Every term of the spectra separately, without errors.

        Args:
            cosmo: Cosmological parameters, by name.
            a_bary: Baryon feedback: 0 is none, and 1 the published fit.
            baryon_model: ``"AGN"``, ``"REF"`` or ``"DBLIM"``.
            ia_slope: Slope :math:`\eta` of the alignments, as :math:`[(1 + z) / 1.3]^{-\eta}`.

        Returns:
            The terms, as `~emupk.cosmology.lensing.LensingSpectra`.
        """
        background, chi = self._background(cosmo)
        growth = self.emulator.predict_growth(cosmo, self._z).mean
        lensing, intrinsic = self._kernels(background, chi, growth, ia_slope)
        k, inside = self._wavenumbers(chi)
        pk = np.zeros_like(k)
        z = np.broadcast_to(self._z, k.shape)
        pk[inside] = self.emulator.pk_at(cosmo, k[inside], z[inside], a_bary, baryon_model)
        weights = pk * _trapezoid_weights(chi) / chi**2

        def project(a, b):
            return np.einsum("lz,iz,jz->lij", weights, a, b, optimize=True)

        cross = project(lensing, intrinsic)
        return LensingSpectra(
            self.ells, project(lensing, lensing), cross + np.swapaxes(cross, 1, 2), project(intrinsic, intrinsic)
        )

    def predict(
        self,
        cosmo: dict,
        error: bool = False,
        first_der: bool = False,
        a_ia: float = 0.0,
        a_bary: float = 0.0,
        baryon_model: str = "AGN",
        ia_slope: float = 0.0,
        nuisance: bool = False,
    ) -> Prediction:
        r"""The observed :math:`C_\ell`, with its error and first derivatives.

        The error follows the correlations over :math:`k` and :math:`z` of the error of
        :math:`P` along the line of sight. The derivatives include the dependence of
        distances, :math:`\Omega_m` and growth on the parameters.

        Args:
            cosmo: Cosmological parameters, by name.
            error: Whether to compute the :math:`1\sigma` error.
            first_der: Whether to compute the first derivatives.
            a_ia: Amplitude :math:`A_\mathrm{IA}` of the intrinsic alignments.
            a_bary: Baryon feedback: 0 is none, and 1 the published fit.
            baryon_model: ``"AGN"``, ``"REF"`` or ``"DBLIM"``.
            ia_slope: Slope :math:`\eta` of the alignments, as :math:`[(1 + z) / 1.3]^{-\eta}`.
            nuisance: Whether the last derivatives are those of ``a_ia`` and ``a_bary``.

        Returns:
            The prediction, of shape :math:`(n_\ell, n_\mathrm{bins}, n_\mathrm{bins})`.
        """
        emulator, z = self.emulator, self._z
        names = tuple(emulator.parameters)
        terms = self.spectra(cosmo, a_bary, baryon_model, ia_slope)
        mean = terms.total(a_ia)
        if not (error or first_der):
            return Prediction(mean, None, None, names)

        d, nbins = len(names), len(self._n)
        theta = np.array([cosmo[name] for name in names], dtype=float)
        background, chi = self._background(cosmo)
        growth = emulator.predict_growth(cosmo, z, first_der=first_der)
        lensing, intrinsic = self._kernels(background, chi, growth.mean, ia_slope)
        kernel = lensing - a_ia * intrinsic  # of the observed ellipticity
        measure = _trapezoid_weights(chi) / chi**2
        log_pk, *d_log_pk = emulator.model.log_pk(theta, int(first_der))
        slope = RectBivariateSpline(np.log(emulator.k), emulator.z, log_pk)
        spline = GridSpline(emulator.k, emulator.z)

        if first_der:
            d_chi, d_kernel, d_measure = self._geometry_gradient(
                background, chi, growth, lensing, intrinsic, a_ia, measure
            )
            d_log_pk = spline.fit(d_log_pk[0])
            gradient = np.zeros((len(self.ells), nbins, nbins, d))
        if error:
            patterns = {name: spline.fit(emulator.model.log_error(name, theta)) for name in emulator.model.components}
            variance = np.zeros((len(self.ells), nbins, nbins))

        for row, (k, inside) in enumerate(zip(*self._wavenumbers(chi))):
            k, at, kernels = k[inside], z[inside], kernel[:, inside]
            feedback = feedback_at(k, at, a_bary, baryon_model) if a_bary else 1.0
            pk = np.exp(slope.ev(np.log(k), at)) * feedback
            weights = pk * measure[inside]

            if first_der:
                # at fixed ell, k changes with the distance
                slope_k = slope.ev(np.log(k), at, dx=1)
                if a_bary:
                    slope_k = slope_k + feedback_slope_at(k, at, a_bary, baryon_model) / feedback
                d_pk = spline.at_pairs(d_log_pk, k, at).T - slope_k * d_chi[:, inside] / chi[inside]
                d_weights = weights * d_pk + pk * d_measure[:, inside]
                changed = np.einsum("piz,z,jz->ijp", d_kernel[..., inside], weights, kernels, optimize=True)
                gradient[row] = np.einsum("iz,pz,jz->ijp", kernels, d_weights, kernels, optimize=True)
                gradient[row] += changed + np.swapaxes(changed, 0, 1)

            if error:
                products = kernels[:, None] * kernels * weights
                # an error of A(z) also changes the intrinsic alignment, as A**-0.5
                mixed = kernels[:, None] * intrinsic[:, inside] + intrinsic[:, None, inside] * kernels
                for name, pattern in patterns.items():
                    effect = products + 0.5 * a_ia * weights * mixed if name == "growth" else products
                    variance[row] += ((effect @ spline.at_pairs(pattern, k, at)) ** 2).sum(axis=-1)
        result = Prediction(mean, np.sqrt(variance) if error else None, gradient if first_der else None, names)
        if not (first_der and nuisance):
            return result
        # the spectra are quadratic in a_ia, and linear in a_bary
        without, with_baryons = (self.spectra(cosmo, a, baryon_model, ia_slope).total(a_ia) for a in (0.0, 1.0))
        result = result._with_derivative("a_ia", 2 * a_ia * terms.intrinsic - terms.shear_intrinsic)
        return result._with_derivative("a_bary", with_baryons - without)

    def _geometry_gradient(self, background, chi, growth, lensing, intrinsic, a_ia, measure):
        """Gradients of the distance (d, nz), the kernel (d, nbins, nz) and the measure (d, nz)."""
        names, nz = self.emulator.parameters, len(self._z)
        rows = [names.index(name) for name in Background.parameters]
        d_chi, d_log_expansion = np.zeros((2, len(names), nz))
        d_log_omega = np.zeros(len(names))
        d_chi[rows] = background.distance_gradient(self._z)
        d_log_expansion[rows] = background.log_expansion_gradient(self._z)
        d_log_omega[rows] = background.log_omega_m_gradient

        d_log_growth = growth.first_der.T / growth.mean
        d_intrinsic = intrinsic * (d_log_omega[:, None] + d_log_expansion - 0.5 * d_log_growth)[:, None]
        d_kernel = self._lensing_gradient(background, chi, d_chi, d_log_omega, lensing) - a_ia * d_intrinsic
        d_steps = np.array([_trapezoid_weights(row) for row in d_chi])
        return d_chi, d_kernel, d_steps / chi**2 - 2 * measure * d_chi / chi

    def _background(self, cosmo: dict) -> tuple[Background, np.ndarray]:
        """The background, and the distance to every redshift of the integrals."""
        background = Background(cosmo, self.emulator.model.setup["M_tot"], self.emulator.z[-1])
        return background, background.distance(self._z)

    def _wavenumbers(self, chi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Wavenumbers along the line of sight, and where P(k) is known; beyond, it is negligible."""
        k = (self.ells[:, None] + 0.5) / chi
        return k, k <= self.emulator.k[-1]

    def _behind(self, integrand: np.ndarray) -> np.ndarray:
        """Integral over the redshifts beyond each z, for the last axis."""
        slices = 0.5 * (integrand[..., 1:] + integrand[..., :-1]) * np.diff(self._z)
        out = np.zeros_like(integrand)
        out[..., :-1] = np.cumsum(slices[..., ::-1], axis=-1)[..., ::-1]
        return out

    def _kernels(self, background, chi, growth, ia_slope) -> tuple[np.ndarray, np.ndarray]:
        """Lensing efficiency and intrinsic alignment kernel of each bin, (nbins, nz)."""
        z, n = self._z, self._n
        # the integral over sources behind chi of n(z') (chi' - chi) / chi'
        efficiency = self._behind(n) - chi * self._behind(n / chi)
        lensing = 1.5 * background.omega_m / config.physics.hubble_distance**2 * (1 + z) * chi * efficiency
        amplitude = config.lensing.alignment_strength * background.omega_m / np.sqrt(growth)
        amplitude = amplitude * ((1 + z) / (1 + config.lensing.alignment_pivot)) ** -ia_slope
        # n(chi) = n(z) dz/dchi
        return lensing, amplitude * n * background.expansion(z) / config.physics.hubble_distance

    def _lensing_gradient(self, background, chi, d_chi, d_log_omega, lensing) -> np.ndarray:
        """Gradient of the lensing efficiency, (d, nbins, nz)."""
        z, n = self._z, self._n
        weighted = self._behind(n / chi)
        d_weighted = -self._behind(n * d_chi[:, None] / chi**2)
        d_efficiency = d_chi[:, None] * (self._behind(n) - 2 * chi * weighted) - chi**2 * d_weighted
        scale = 1.5 * background.omega_m / config.physics.hubble_distance**2 * (1 + z)
        return lensing * d_log_omega[:, None, None] + scale * d_efficiency
