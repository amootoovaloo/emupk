# Accuracy

The emulator has three parts, for $A(z)$, $P_\mathrm{lin}(k, 0)$ and $1 + q(k, z)$. This is the difference between the
emulator and CLASS for each of them, and for the quantities made from them:

| Quantity | Median | Mean | Largest |
|---|---|---|---|
| $A(z)$ | 0.00004% | 0.0003% | 0.015% |
| $P_\mathrm{lin}(k, 0)$ | 0.0002% | 0.0005% | 0.043% |
| $1 + q(k, z)$ | 0.003% | 0.007% | 0.48% |
| **$P(k, z)$** | **0.003%** | **0.007%** | **0.47%** |
| $C_\ell$ (shear) | 0.005% | 0.006% | 0.044% |

These are absolute relative differences for 200 test cosmologies, drawn from the {ref}`prior box <prior-box>` and not used
in training, over all $k$ and $z$ of the emulator. The test grid is finer than the training grid, so the interpolation is
included.

The difference in $P(k, z)$ comes almost entirely from $1 + q(k, z)$. It is largest around the baryon acoustic oscillations:

| $P(k, z)$ | Median | Mean | Largest |
|---|---|---|---|
| $k < 0.1\,h$/Mpc | 0.001% | 0.003% | 0.19% |
| $0.1 \le k < 1$ | 0.007% | 0.010% | 0.47% |
| $1 \le k < 10$ | 0.005% | 0.008% | 0.18% |
| $10 \le k \le 50$ | 0.007% | 0.013% | 0.27% |

The lensing spectra are compared with the same integrals over the $P(k, z)$ of CLASS, for two redshift bins and
$10 \le \ell \le 3000$.

`python tools/score.py` prints these numbers, once `tools/run_class.py` has made the test set.

## The predicted error

The emulator also predicts its own error. The actual difference of $P(k, z)$ from CLASS is within 1, 2 and 3 predicted
sigma at 80%, 95% and 98% of the points. For a Gaussian this would be 68%, 95% and 99.7%, so there are slightly more large
differences than predicted. They come mostly from interpolating between the training redshifts, which the predicted error
does not include.

:::{note}
All of this is relative to halofit, as computed by CLASS. Halofit itself differs from simulations by several percent.
:::
