"""Compare the trained emulator with CLASS on data/test.npz.

    python tools/score.py

Prints the accuracy table of the documentation: the absolute relative difference for
each component, P(k, z) and the lensing spectra, over the test cosmologies. It also
saves P(k, z = 0) of CLASS for the tutorial on errors: docs/data/class_test.npz.
"""

import numpy as np
from paths import DATA, MODEL, ROOT
from scipy.interpolate import RectBivariateSpline

from emupk import Emulator, RedshiftBins, WeakLensing


class ClassPower(Emulator):
    """An emulator whose P(k, z) is replaced by that of CLASS, for the lensing spectra."""

    def __init__(self, emulator: Emulator, k: np.ndarray, z: np.ndarray, nonlinear: np.ndarray):
        super().__init__(emulator.model)
        self._table = RectBivariateSpline(np.log(k), z, np.log(nonlinear))

    def pk_at(self, cosmo, k, z, *baryons) -> np.ndarray:
        """P of CLASS at pairs of k and z."""
        return np.exp(self._table.ev(np.log(k), z))


def report(name: str, difference: np.ndarray) -> None:
    """Prints the median, mean and largest absolute difference, in percent."""
    difference = 100 * np.abs(difference)
    print(f"{name:22s} median {np.median(difference):.5f}%  mean {difference.mean():.5f}%  max {difference.max():.3f}%")


def score(emulator: Emulator) -> None:
    """Prints how the emulator compares with CLASS on the test set."""
    with np.load(DATA / "test.npz") as f:
        test = dict(f)
    k, z = np.minimum(test["k"], emulator.k[-1]), test["z"]
    bins = RedshiftBins.gaussian(centres=[0.5, 1.0], widths=0.15, z=np.linspace(0, 2.5, 200))
    ells = np.geomspace(10, 3000, 20)

    names = ("A(z)", "P_lin(k, 0)", "1 + q(k, z)", "P(k, z)", "C_ell")
    difference, pull = {name: [] for name in names}, []
    for point, nonlinear, linear in zip(test["points"], test["nonlinear"], test["linear"]):
        cosmo = dict(zip(emulator.parameters, point))
        growth = linear[0] / linear[0, 0]
        power = emulator.predict_power(cosmo, k, z, error=True)
        table = ClassPower(emulator, k, z, nonlinear)
        pairs = (
            (emulator.predict_growth(cosmo, z).mean, growth),
            (emulator.predict_linear_power(cosmo, k).mean, linear[:, 0]),
            (emulator.predict_boost(cosmo, k, z).mean, nonlinear / (growth * linear[:, :1])),
            (power.mean, nonlinear),
            (WeakLensing(emulator, bins, ells).predict(cosmo).mean, WeakLensing(table, bins, ells).predict(cosmo).mean),
        )
        for name, (emulated, exact) in zip(names, pairs):
            difference[name].append(emulated / exact - 1)
        pull.append(np.abs(power.mean - nonlinear) / power.error)

    print(f"{len(test['points'])} test cosmologies, relative to CLASS:")
    for name, values in difference.items():
        report(name, np.array(values))
    power = np.array(difference["P(k, z)"])
    for low, high in ((0, 0.1), (0.1, 1), (1, 10), (10, 51)):
        report(f"  {low} <= k < {high}", power[:, (k >= low) & (k < high)])
    for low, high in ((0, 1), (1, 3), (3, 5.1)):
        report(f"  {low} <= z < {high}", power[:, :, (z >= low) & (z < high)])
    print(
        "P(k, z) within 1, 2, 3 predicted sigma: "
        + ", ".join(f"{100 * (np.array(pull) < n).mean():.1f}%" for n in (1, 2, 3)),
        "(68.3%, 95.4%, 99.7% if Gaussian)",
    )


def save_today() -> None:
    """Saves P(k, z = 0) of CLASS for the test cosmologies, in single precision."""
    with np.load(DATA / "test.npz") as test:
        power = test["nonlinear"][:, :, 0].astype(np.float32)
        np.savez_compressed(ROOT / "docs" / "data" / "class_test.npz", points=test["points"], k=test["k"], power=power)


if __name__ == "__main__":
    save_today()
    score(Emulator.load(MODEL))
