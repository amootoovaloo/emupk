"""What the emulator returns for every quantity: mean, error and first derivatives."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Prediction:
    r"""A predicted quantity :math:`X`.

    The error is with respect to CLASS. It includes neither the interpolation between
    grid points nor the error of halofit or the baryon model. The error and the first
    derivatives are None if they were not asked for.

    Attributes:
        mean: The prediction of :math:`X`.
        error: Its :math:`1\sigma` error, of the same shape.
        first_der: Its derivatives, with one more axis at the end.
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
            ValueError: If the prediction was made without ``first_der=True``.
        """
        if self.first_der is None:
            raise ValueError("predict with first_der=True to get the derivatives")
        return self.first_der[..., self.parameters.index(name)]

    def _with_derivative(self, name: str, values: np.ndarray) -> "Prediction":
        """The same prediction with the derivative for one more parameter at the end.

        Args:
            name: Name of the parameter.
            values: The derivative, of the shape of the mean.

        Returns:
            The new prediction.
        """
        first_der = np.concatenate([self.first_der, values[..., None]], axis=-1)
        return replace(self, first_der=first_der, parameters=(*self.parameters, name))
