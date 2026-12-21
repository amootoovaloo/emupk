---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Working with CLASS

`emupk` learns from the power spectra of [CLASS](https://github.com/lesgourg/class_public), a fast and precise Boltzmann solver.
An emulator is as good as its training set, so we take care that every spectrum in it is smooth. This page explains how we choose
the settings of CLASS, which also helps if you {doc}`train your own emulator <tutorials/07-retraining>`.

(jumps)=
## Smooth spectra at every redshift

CLASS computes the non-linear power spectrum with halofit, which starts from the scale at which structure becomes non-linear. At
higher redshift this scale is smaller, so it is found at larger $k$. CLASS needs a wavenumber range that reaches it, which is set
by `P_k_max_h/Mpc`. Where the range is too short, CLASS returns the linear power spectrum instead.

The figure shows the boost $P / P_\mathrm{lin}$. The solid lines are a cosmology with little small-scale structure, outside our
prior box. A larger range carries the non-linear spectrum to higher redshift. The dashed line is a cosmology inside our prior box:
it is smooth all the way to $z = 5$.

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

## Our choice

- **The range:** $200\,h$/Mpc, well above the largest $k$ of the emulator.
- **The prior box:** the range that is needed depends on how much small-scale structure there is, through the combination of
  $\omega_\mathrm{cdm}$, $n_s$ and $A_s$. The box and the range were chosen together, so that the non-linear scale is found
  everywhere in the box up to $z = 5$. We confirmed this in the corner where all three parameters are lowest.
- **The check:** every spectrum is tested automatically before it enters the training set.

With these settings, all 1,200 spectra of the training and test sets are smooth, and the emulator can follow them closely, as the
{doc}`accuracy` page shows.
