"""Cubic splines over the training grid, in ln k and z, for many functions at once."""

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.sparse import csr_array


class GridSpline:
    """Interpolates functions that are known on a grid of k and z.

    The functions are arrays of shape (nk or 1, nz or 1, ...), with any number of
    functions on the last axes. A length of 1 means that they do not depend on that
    variable.

    Args:
        k: Wavenumbers of the grid, of shape (nk,).
        z: Redshifts of the grid, of shape (nz,).
    """

    def __init__(self, k: np.ndarray, z: np.ndarray):
        self._axes = (np.log(k), z)
        self._knots = [make_interp_spline(x, x).t for x in self._axes]

    def on_grid(self, values: np.ndarray, k: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Interpolates to every combination of k and z.

        Args:
            values: The functions on the training grid.
            k: New wavenumbers.
            z: New redshifts.

        Returns:
            The functions, of shape (len(k) or 1, len(z) or 1, ...).
        """
        for axis, points in enumerate((np.log(k), z)):
            if values.shape[axis] > 1:
                moved = np.moveaxis(values, axis, 0)
                coefficients = make_interp_spline(self._axes[axis], moved).c
                basis = self._basis(axis, points)
                new = (basis @ coefficients.reshape(len(coefficients), -1)).reshape((-1,) + moved.shape[1:])
                values = np.moveaxis(new, 0, axis)
        return values

    def fit(self, values: np.ndarray) -> np.ndarray:
        """Prepares functions for `at_pairs`.

        Args:
            values: The functions on the training grid.

        Returns:
            Their spline coefficients, of the same shape.
        """
        for axis, x in enumerate(self._axes):
            if values.shape[axis] > 1:
                values = np.moveaxis(make_interp_spline(x, np.moveaxis(values, axis, 0)).c, 0, axis)
        return values

    def at_pairs(self, coefficients: np.ndarray, k: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Interpolates to pairs of k and z.

        Args:
            coefficients: The result of `fit`.
            k: New wavenumbers, of shape (n,).
            z: New redshifts, of shape (n,).

        Returns:
            The functions, of shape (n, ...).
        """
        nk, nz = coefficients.shape[:2]
        bases = [self._basis(axis, x) for axis, x in enumerate((np.log(k), z)) if coefficients.shape[axis] > 1]
        basis = bases[0] if len(bases) == 1 else self._product(*bases)
        return (basis @ coefficients.reshape(nk * nz, -1)).reshape((len(k),) + coefficients.shape[2:])

    def _basis(self, axis: int, points: np.ndarray) -> csr_array:
        """Values of the spline basis functions along one axis, (len(points), n)."""
        x = self._axes[axis]
        return csr_array(BSpline.design_matrix(np.clip(points, x[0], x[-1]), self._knots[axis], 3))

    @staticmethod
    def _product(in_k: csr_array, in_z: csr_array) -> csr_array:
        """The 16 products of the four basis functions in k and in z, for each point."""
        n, nz = in_k.shape[0], in_z.shape[1]
        data = in_k.data.reshape(n, 4, 1) * in_z.data.reshape(n, 1, 4)
        columns = in_k.indices.reshape(n, 4, 1).astype(np.int64) * nz + in_z.indices.reshape(n, 1, 4)
        return csr_array((data.ravel(), columns.ravel(), np.arange(0, 16 * n + 1, 16)), shape=(n, in_k.shape[1] * nz))
