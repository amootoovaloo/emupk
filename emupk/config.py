"""Every setting of the emulator, grouped by what it is for.

Use them through the module, for example ``config.training.prior_variance``:

    Setup      the prior box, the grid and the settings of CLASS
    physics    physical constants, and the neutrinos
    lensing    the weak lensing integrals and intrinsic alignments
    training   principal components, priors and optimiser of the GPs
    baryons    the published fits of baryon feedback

All logarithms are natural, wavenumbers are in h/Mpc and power spectra in
(Mpc/h)^3. The one exception is the baryon fit, which is published with log10(k).
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Setup:
    """The prior box and grid of the emulator, and the settings of CLASS.

    The prior box and class_k_max were chosen together, so that CLASS finds the
    non-linear scale everywhere in the box up to z_max.

    Attributes:
        priors: Lower and upper limit of each cosmological parameter. The order
            is that of the parameters everywhere else.
        k_min: Smallest wavenumber, in h/Mpc.
        k_max: Largest wavenumber, in h/Mpc.
        nk: Number of wavenumbers, equally spaced in ln k. 401 resolve the BAO
            wiggles.
        z_max: Largest redshift. The smallest is 0.
        nz: Number of redshifts, equally spaced.
        class_k_max: Largest wavenumber of CLASS itself, in h/Mpc. Halofit needs
            it to be much larger than k_max.
        M_tot: Sum of the neutrino masses, in eV.
    """

    priors: dict = field(
        default_factory=lambda: {
            "omega_cdm": (0.10, 0.20),
            "omega_b": (0.019, 0.026),
            "ln10^{10}A_s": (2.85, 3.5),
            "n_s": (0.93, 1.1),
            "h": (0.64, 0.82),
        }
    )
    k_min: float = 5e-4
    k_max: float = 50.0
    nk: int = 401
    z_max: float = 5.0
    nz: int = 26
    class_k_max: float = 200.0
    M_tot: float = 0.06

    @property
    def k(self) -> np.ndarray:
        """Wavenumbers of the grid, in h/Mpc."""
        return np.geomspace(self.k_min, self.k_max, self.nk)

    @property
    def z(self) -> np.ndarray:
        """Redshifts of the grid."""
        return np.linspace(0.0, self.z_max, self.nz)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper limits of the prior box."""
        low, high = np.array(list(self.priors.values())).T
        return low, high

    def scale(self, unit: np.ndarray) -> np.ndarray:
        """Maps points in the unit cube, such as a Latin hypercube, to the prior box.

        Args:
            unit: Points between 0 and 1, of shape (n, d) for d parameters.

        Returns:
            The parameters, of the same shape.
        """
        low, high = self.bounds
        return low + (high - low) * np.asarray(unit)

    def as_dict(self) -> dict:
        """The settings as a dictionary, to be saved with a trained model."""
        return asdict(self)


@dataclass(frozen=True)
class Physics:
    """Physical constants, and the neutrinos in the notation of CLASS.

    Attributes:
        k_pivot: Pivot scale of the primordial power spectrum, in 1/Mpc.
        t_cmb: Temperature of the CMB today, in K.
        boltzmann: Boltzmann constant, in eV/K.
        omega_photon_h2: Density of the photons, for t_cmb.
        hubble_distance: :math:`c / H_0`, in Mpc/h.
        n_massless: Effective number of massless neutrinos, N_ur.
        n_massive: Number of massive neutrinos, all of the same mass, deg_ncdm.
        neutrino_temperature: Of the massive neutrinos, relative to t_cmb, T_ncdm.
    """

    k_pivot: float = 0.05
    t_cmb: float = 2.7255
    boltzmann: float = 8.617333262e-5
    omega_photon_h2: float = 2.47282e-5
    hubble_distance: float = 2997.92458
    n_massless: float = 0.00641
    n_massive: int = 3
    neutrino_temperature: float = 0.71611


@dataclass(frozen=True)
class Lensing:
    r"""Settings of the weak lensing spectra.

    Attributes:
        steps: Number of redshifts in the integrals. Their error is below 0.05%
            with 1000, and 0.4% with 200.
        alignment_strength: :math:`C_1 \rho_\mathrm{crit}` of the intrinsic alignment
            model, for :math:`C_1 = 5 \times 10^{-14}\,\mathrm{Mpc}^3 / (h^2 M_\odot)`.
        alignment_pivot: Redshift at which an intrinsic alignment that varies
            with redshift is normalised.
    """

    steps: int = 1000
    alignment_strength: float = 5e-14 * 2.77536627e11
    alignment_pivot: float = 0.3


@dataclass(frozen=True)
class Training:
    r"""Settings of the principal components and of the Gaussian Processes.

    The kernel parameters are for inputs scaled to [-1, 1] and targets of unit
    variance. The starting points are fixed, so training is reproducible if each
    worker uses one thread (OMP_NUM_THREADS=1).

    Attributes:
        exact_in_linear: Parameters on which :math:`\ln P_\mathrm{lin}` depends exactly, so that
            its GPs do not use them.
        pca_tolerance: For each component, the rms error of ln P allowed from
            leaving out principal components.
        left_out_tolerance: Fraction of the variance of the principal components
            left out that is not kept in the error.
        prior_variance: Prior variance of the polynomial coefficients.
        log_amplitude_bounds: Limits of the ln of the kernel variance.
        log_scale_bounds: Limits of the ln of each lengthscale.
        log_noise_bounds: Limits of the ln of the noise variance.
        log_scale_starts: Starting points for the ln of every lengthscale; the
            best of the resulting fits is kept.
        log_noise_start: Starting point for the ln of the noise variance.
        max_iterations: Of the optimiser, for each starting point.
    """

    exact_in_linear: tuple[str, ...] = ("ln10^{10}A_s", "n_s")
    pca_tolerance: dict[str, float] = field(
        default_factory=lambda: {"linear_power": 1e-5, "growth": 1e-5, "nonlinear_boost": 1e-4}
    )
    left_out_tolerance: float = 0.01
    prior_variance: float = 10.0
    log_amplitude_bounds: tuple[float, float] = (-12.0, 12.0)
    log_scale_bounds: tuple[float, float] = (-3.0, 6.0)
    log_noise_bounds: tuple[float, float] = (-23.0, 0.0)
    log_scale_starts: tuple[float, ...] = (0.0, 1.0)
    log_noise_start: float = -10.0
    max_iterations: int = 300


@dataclass(frozen=True)
class BaryonFit:
    r"""Fit of the baryon feedback in one simulation.

    From Table 2 of Harnois-Deraps et al. 2014 (arXiv:1407.4301). Each term is a
    polynomial in the scale factor :math:`a = 1 / (1 + z)`, given by its coefficients of
    :math:`a^2`, :math:`a` and 1. See `emupk.cosmology.baryons` for the formula.

    Attributes:
        a_z: The amplitude of the suppression.
        b_z: How steeply it sets in with :math:`\log_{10} k`.
        c_z: Where it sets in.
        d_z: The amplitude of the rise at large k.
        e_z: How steep that rise is.
    """

    a_z: tuple[float, float, float]
    b_z: tuple[float, float, float]
    c_z: tuple[float, float, float]
    d_z: tuple[float, float, float]
    e_z: tuple[float, float, float]


# the trained model that comes with the package
default_model = Path(__file__).parent / "models" / "emupk.npz"

physics = Physics()
lensing = Lensing()
training = Training()
baryons = {
    "AGN": BaryonFit(
        a_z=(-0.11900, 0.30800, 0.15000),
        b_z=(0.1300, -0.6600, 1.2200),
        c_z=(0.6000, -0.7600, 1.3800),
        d_z=(0.002110, -0.002950, 0.001300),
        e_z=(-2.0600, 1.8400, 3.5700),
    ),
    "REF": BaryonFit(
        a_z=(-0.05880, 0.07280, 0.00972),
        b_z=(-0.2510, 0.0381, 1.1200),
        c_z=(-0.9340, 1.0600, 0.7500),
        d_z=(-0.004540, 0.006520, -0.000196),
        e_z=(0.8580, -1.7900, 4.5400),
    ),
    "DBLIM": BaryonFit(
        a_z=(-0.29500, 0.49000, -0.01660),
        b_z=(-0.9890, 0.6420, 1.0500),
        c_z=(-0.0143, -0.0594, 1.3000),
        d_z=(0.001990, -0.002350, 0.001200),
        e_z=(-0.8250, -0.0611, 4.4800),
    ),
}
