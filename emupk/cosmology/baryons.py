r"""Baryon feedback on the matter power spectrum.

The non-linear power spectrum is multiplied by the fit of Harnois-Deraps et al.
2014 (arXiv:1407.4301),

.. math::

    1 - A_\mathrm{bary}\left[a_z\,e^{(b_z x - c_z)^3} - d_z\,x\,e^{e_z x}\right],
    \qquad x = \log_{10}\left(\frac{k}{h\,\mathrm{Mpc}^{-1}}\right),

where :math:`a_z` to :math:`e_z` are polynomials in the scale factor, given by
`emupk.config.BaryonFit`.
"""

import numpy as np

from emupk import config


def _coefficients(z: np.ndarray, model: str) -> list[np.ndarray]:
    """The five terms of the fit at the redshifts z."""
    fit, scale_factor = config.baryons[model], 1.0 / (1.0 + np.asarray(z))
    return [np.polyval(term, scale_factor) for term in (fit.a_z, fit.b_z, fit.c_z, fit.d_z, fit.e_z)]


def feedback_at(k: np.ndarray, z: np.ndarray, amplitude: float, model: str) -> np.ndarray:
    """Feedback at pairs of k and z.

    Args:
        k: Wavenumbers in h/Mpc.
        z: Redshifts, broadcast against k.
        amplitude: 0 means no feedback, and 1 the published fit.
        model: "AGN", "REF" or "DBLIM".

    Returns:
        The factor multiplying P, of the broadcast shape.
    """
    x = np.log10(k)
    a, b, c, d, e = _coefficients(z, model)
    return 1.0 - amplitude * (a * np.exp((b * x - c) ** 3) - d * x * np.exp(e * x))


def feedback_slope_at(k: np.ndarray, z: np.ndarray, amplitude: float, model: str) -> np.ndarray:
    r"""Derivative of `feedback_at` with respect to :math:`\ln k`.

    Args:
        k: Wavenumbers in h/Mpc.
        z: Redshifts, broadcast against k.
        amplitude: 0 means no feedback, and 1 the published fit.
        model: "AGN", "REF" or "DBLIM".

    Returns:
        The derivative, of the broadcast shape.
    """
    x = np.log10(k)
    a, b, c, d, e = _coefficients(z, model)
    step = b * x - c
    return -amplitude * (3 * a * b * step**2 * np.exp(step**3) - d * (1 + e * x) * np.exp(e * x)) / np.log(10)


def baryon_feedback(k: np.ndarray, z: np.ndarray, amplitude: float = 1.0, model: str = "AGN") -> np.ndarray:
    r"""Factor multiplying the non-linear :math:`P(k, z)`.

    The published fit is not reliable far beyond :math:`k = 10\,h/\mathrm{Mpc}`: there the REF and
    DBLIM models rise steeply.

    Args:
        k: Wavenumbers in h/Mpc.
        z: Redshifts.
        amplitude: 0 means no feedback, and 1 the published fit.
        model: "AGN", "REF" or "DBLIM".

    Returns:
        The factor, of shape (len(k), len(z)).
    """
    return feedback_at(np.atleast_1d(k)[:, None], np.atleast_1d(z), amplitude, model)
