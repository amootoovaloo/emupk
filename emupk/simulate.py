"""Matter power spectra from CLASS, for training and testing the emulator.

Needs `classy` 3.4 or later (the "class" extra). Wavenumbers are in h/Mpc and
power spectra in (Mpc/h)^3; the conversion to the units of CLASS, 1/Mpc and
Mpc^3, happens only in `power_spectra`.
"""

import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from emupk import config
from emupk.config import Setup


def class_settings(params: dict, setup: Setup) -> dict:
    """The input of CLASS for one cosmology, exactly as for the training set.

    Args:
        params: Cosmological parameters, by name.
        setup: The grid and the settings of CLASS.

    Returns:
        The input for ``classy.Class.set``.
    """
    physics = config.physics
    return {
        **params,
        "output": "mPk",
        "non_linear": "halofit",
        "P_k_max_h/Mpc": setup.class_k_max,
        "z_max_pk": setup.z_max,
        "k_pivot": physics.k_pivot,
        "N_ur": physics.n_massless,
        "N_ncdm": 1,
        "deg_ncdm": physics.n_massive,
        "T_ncdm": physics.neutrino_temperature,
        "m_ncdm": setup.M_tot / physics.n_massive,
    }


def power_spectra(params: dict, setup: Setup) -> tuple[np.ndarray, np.ndarray]:
    """Runs CLASS for one cosmology.

    Args:
        params: Cosmological parameters, by name.
        setup: The grid and the settings of CLASS.

    Returns:
        The non-linear and the linear P(k, z) in (Mpc/h)^3, each of shape (nk, nz).

    Raises:
        RuntimeError: If CLASS cannot find the non-linear scale at some redshift.
    """
    from classy import Class

    cosmo = Class()
    cosmo.set(class_settings(params, setup))
    try:
        cosmo.compute()
        h = cosmo.h()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            nonlinear, linear = (
                h**3 * np.array([[pk(k * h, z) for z in setup.z] for k in setup.k]) for pk in (cosmo.pk, cosmo.pk_lin)
            )
    finally:
        cosmo.struct_cleanup()
        cosmo.empty()
    # When the non-linear scale is beyond its k_max, CLASS silently returns
    # P_nl = P_lin at that redshift, so the ratio drops from about 30 to 1.
    failed = np.all(nonlinear == linear, axis=0)
    if failed.any():
        raise RuntimeError(f"CLASS found no non-linear scale at z = {setup.z[failed][0]:.2f}; P_nl jumps to P_lin")
    return nonlinear, linear


def _run(job) -> str | None:
    """Runs one cosmology and writes its file. Returns a message if it fails."""
    values, setup, path = job
    try:
        nonlinear, linear = power_spectra(dict(zip(setup.priors, map(float, values))), setup)
    except Exception as error:
        return f"{dict(zip(setup.priors, values.round(4).tolist()))}: {error}"
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, nonlinear=nonlinear, linear=linear, values=values)
    partial.rename(path)
    return None


def simulate(points: np.ndarray, setup: Setup, folder: str | Path, workers: int = 4) -> dict[str, np.ndarray]:
    """Runs CLASS for many cosmologies, in parallel.

    Each result is kept in a file, so an interrupted run continues where it stopped.

    Args:
        points: The parameters of every cosmology, of shape (n, d).
        setup: The grid and the settings of CLASS.
        folder: Where to keep the results.
        workers: Number of processes.

    Returns:
        The arrays "points" (n, d), "k" (nk,), "z" (nz,), and "nonlinear" and
        "linear", both (n, nk, nz).

    Raises:
        RuntimeError: If any cosmology fails, naming them all, or if the folder
            belongs to a different run.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{i:05d}.npz" for i in range(len(points))]
    jobs = [(p, setup, path) for p, path in zip(points, paths) if not path.exists()]
    with get_context("spawn").Pool(workers, maxtasksperchild=20) as pool:
        errors = [e for e in pool.imap_unordered(_run, jobs) if e]
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(points)} cosmologies failed:\n" + "\n".join(errors))
    spectra = {"nonlinear": [], "linear": []}
    for point, path in zip(points, paths):
        with np.load(path) as data:
            if not np.array_equal(data["values"], point) or data["linear"].shape != (setup.nk, setup.nz):
                raise RuntimeError(f"{path} belongs to a different run; use a new folder")
            for name, values in spectra.items():
                values.append(data[name])
    return {"points": np.asarray(points), "k": setup.k, "z": setup.z, **{n: np.array(v) for n, v in spectra.items()}}
