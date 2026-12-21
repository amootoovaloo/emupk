"""What the emulator returns for every quantity: mean, error and first derivatives."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Prediction:
    """A predicted quantity X.

    Attributes:
        mean: X itself.
        error: One-sigma error of X with respect to CLASS, of the same shape, or None
            if it was not asked for. It includes neither the interpolation between
            grid points nor the error of halofit or the baryon model.
        first_der: Derivatives of X, with one more axis at the end for the
            parameters, or None if they were not asked for.
        parameters: Names of the parameters along that axis.
    """

    mean: np.ndarray
    error: np.ndarray | None
    first_der: np.ndarray | None
    parameters: tuple[str, ...]

    def derivative(self, name: str) -> np.ndarray:
        """Derivative with respect to one parameter.

        Args:
            name: Name of the parameter.

        Returns:
            The derivative, of the shape of the mean.

        Raises:
            ValueError: If the prediction was made without first_der=True.
        """
        if self.first_der is None:
            raise ValueError("predict with first_der=True to get the derivatives")
        return self.first_der[..., self.parameters.index(name)]
