---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Challenges and Changes

This page explains how the training set is made with CLASS, and how this version of `emupk` differs from the one in the papers.

(working-with-class)=
## Working with CLASS

`emupk` learns from the power spectra of [CLASS](https://github.com/lesgourg/class_public), a fast and precise Boltzmann solver.
An emulator is as good as its training set, so we take care that every spectrum in it is smooth. This section explains how we choose
the settings of CLASS, which also helps if you {doc}`train your own emulator <tutorials/07-retraining>`.

(jumps)=
### Smooth spectra at every redshift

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

### Our choice

- **The range:** $200\,h$/Mpc, well above the largest $k$ of the emulator.
- **The prior box:** the range that is needed depends on how much small-scale structure there is, through the combination of
  $\omega_\mathrm{cdm}$, $n_s$ and $A_s$. The box and the range were chosen together, so that the non-linear scale is found
  everywhere in the box up to $z = 5$. We confirmed this in the corner where all three parameters are lowest.
- **The check:** every spectrum is tested automatically before it enters the training set.

With these settings, all 1,200 spectra of the training and test sets are smooth, and the emulator can follow them closely, as the
{doc}`accuracy` page shows.

(since-the-papers)=
## Changes since the papers

`emupk` was introduced in [2105.02256](https://arxiv.org/abs/2105.02256), after a first application in
[2005.06551](https://arxiv.org/abs/2005.06551). This version is slightly modified. The formalism is the same:

- the decomposition $P(k, z) = A(z)\,[1 + q(k, z)]\,P_\mathrm{lin}(k, 0)$
- semi-parametric Gaussian Processes, with a second-order polynomial and an RBF kernel
- analytic first and second derivatives
- 1,000 training points from the same Latin hypercube

### Principal components

The main change is **what each Gaussian Process learns**. In the original version, there was one for every point of the grid:
20 redshifts for $A$, 40 wavenumbers for $P_\mathrm{lin}$, and all 800 pairs of them for $q$. Now each part is compressed with a
principal component analysis (PCA), and there is one Gaussian Process for the weight of each
{ref}`principal component <principal-components>`.

| | Original | This version |
|---|---|---|
| Gaussian Processes | 860, one for each grid point | 55, one for each principal component |
| Grid | 40 wavenumbers, 20 redshifts | 401 wavenumbers, 26 redshifts |

Neighbouring points of the grid carry almost the same information, so little is lost: the principal components that are left
out change $\ln P$ by about $10^{-4}$. In return, the grid can be much finer, which is needed to resolve the baryon acoustic
oscillations.

### Other changes

| | Original | This version |
|---|---|---|
| Learned quantities | $A$, $q$ (or $1 + q$) and $\log_{10} P_\mathrm{lin}$ | $\ln A$, $\ln(1 + q)$ and $\ln P_\mathrm{lin}$ |
| $A_s$ and $n_s$ in $P_\mathrm{lin}$ | Learned | Known exactly |
| Redshifts | $z \le 4.66$ | $z \le 5$ |
| Prior box | Wider | {ref}`Narrower <prior-box>` |
| Units of $P$ | Mpc³ | (Mpc/$h$)³ |

- **The training set was made again**, with {ref}`settings of CLASS <working-with-class>` that give smooth spectra everywhere in the
  prior box.
- **Baryon feedback** now takes $k$ in $h$/Mpc, as in the published fit. Before, $k$ was divided by $h$ once more.
- **Second derivatives** of $P(k, z)$ are now symmetric. Before, some mixed terms were not combined correctly.
- **The lensing spectra** no longer need CLASS.

### Links in the papers

The papers link to `github.com/Harry45/emuPK` and `emupk.readthedocs.io`. These are the earlier addresses of this repository and
of this documentation. They are now [github.com/amootoovaloo/emupk](https://github.com/amootoovaloo/emupk) and
[amootoovaloo.github.io/emupk](https://amootoovaloo.github.io/emupk/).
