---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Challenges with CLASS

`emupk` learns from the power spectra of [CLASS](https://github.com/lesgourg/class_public). Most of the work was not in the
Gaussian Processes, but in making a clean training set. These are the problems that we met, and what we did about them. They may
help you to {doc}`train your own emulator <tutorials/07-retraining>`, with `emupk` or with any other method.

(jumps)=
## The non-linear spectrum can jump

To compute the non-linear power spectrum, halofit first has to find the scale at which structure becomes non-linear. At high
redshift this scale is very small, so it is found at large $k$. If it lies beyond the largest wavenumber that CLASS was given,
CLASS **silently returns the linear power spectrum**, without an error.

The boost $P / P_\mathrm{lin}$ then drops to exactly 1 from one redshift to the next. This is a cosmology with little
small-scale structure, outside our prior box, for three values of the largest wavenumber (`P_k_max_h/Mpc`):

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt
import numpy as np

from emupk.plotting import COLORS, use_style

use_style()
with np.load("data/class_jump.npz") as data:
    z, k_max, outside, inside = (data[name] for name in ("z", "k_max", "outside", "inside"))

fig, ax = plt.subplots()
for limit, values, colour in zip(k_max, outside, ("#f47230", "#00b894", "#6a4ce2")):
    ax.semilogy(z, values, color=colour, label=rf"outside the box, $k_\mathrm{{max}} = {limit}\,h$/Mpc")
ax.semilogy(z, inside, color=COLORS["emulator"], ls=(0, (5, 3)), label=r"inside the box, $k_\mathrm{max} = 200\,h$/Mpc")
ax.set(xlabel="$z$", ylabel=r"$P / P_\mathrm{lin}$  at  $k = 10\,h\,\mathrm{Mpc}^{-1}$")
ax.legend(fontsize=10)
plt.show()
```

No smooth emulator can learn such a jump, and its error spreads to the cosmologies nearby. A larger wavenumber moves the jump to
higher redshift, but makes CLASS slower, and there is always a cosmology for which it is not large enough.

**Which cosmologies are affected?** Those with little power on small scales at high redshift. No single parameter decides this:
it is the combination of a low $\omega_\mathrm{cdm}$, a low $n_s$ and a low $A_s$.

**What we do:**

- The prior box and the largest wavenumber, $200\,h$/Mpc, were chosen together, so that the jump never happens inside the box up
  to $z = 5$. We checked its worst corner, where all three parameters are low.
- Every run is tested. A failure is easy to recognise, because the two spectra are then exactly equal, and it is reported as an
  error.

## Halofit fails when there is too much structure

At the other extreme, with a very large $A_s$, halofit gives a boost that is far too low on small scales and changes quickly with
redshift. We saw this for $\sigma_8$ above about 2, which is far from our Universe. The upper limit of $\ln(10^{10}A_s)$ is 3.5
for this reason.

## The grid must resolve the acoustic oscillations

The baryon acoustic oscillations are narrow features in $k$. With 40 wavenumbers between $5 \times 10^{-4}$ and $50\,h$/Mpc, they
fall between the points of the grid. Interpolation alone then gives errors of up to about 5%, even for a perfect emulator. With
401 wavenumbers the error is about 0.01%.

## Two systems of units

The parameters of CLASS and its Python functions use different units. `P_k_max_h/Mpc` is in $h$/Mpc, but `pk(k, z)` takes $k$ in
1/Mpc, and returns $P$ in Mpc³. It is easy to apply a factor of $h$ twice, or not at all. In `emupk` the conversion happens in a
single function, {func}`~emupk.simulate.power_spectra`:

```python
h = cosmo.h()
power = h**3 * cosmo.pk(k * h, z)  # k in h/Mpc, power in (Mpc/h)^3
```

## Time

A run takes about 3 seconds with a largest wavenumber of $50\,h$/Mpc, and 15 to 20 seconds with $200\,h$/Mpc. The 1,200 runs of the
training and test sets take about 20 minutes on 16 cores. This is why it is worth having an emulator.
