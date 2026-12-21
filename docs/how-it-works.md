---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How it works

## The decomposition

The non-linear power spectrum is split into three parts,

$$
P(k, z) = A(z)\,[1 + q(k, z)]\,P_\mathrm{lin}(k, 0).
$$

- $P_\mathrm{lin}(k, 0)$ is the linear power spectrum today.
- $A(z) = P_\mathrm{lin}(k, z) / P_\mathrm{lin}(k, 0)$ is its growth, at the smallest $k$.
- $1 + q(k, z)$ is what remains.

The split is exact, because $q$ is defined as what remains. Each part is simple, so it is easier to learn than $P(k, z)$ as a
whole. Massive neutrinos make the growth depend slightly on $k$. This is up to 2% and is included in $q$.

## Logarithms

Everything is learned as a natural logarithm, so the product becomes a sum:

$$
\ln P(k, z) = \ln P_\mathrm{lin}(k, 0) + \ln A(z) + \ln[1 + q(k, z)].
$$

This has three advantages: $P$ is always positive, its values cover a much smaller range, and derivatives simply add up. The
exponential is taken once, at the end.

$P_\mathrm{lin}$ depends on $A_s$ and $n_s$ in a way that is known exactly, $\ln(10^{10}A_s) + n_s \ln(kh / k_\mathrm{pivot})$. So
this is not learned. What is left of $P_\mathrm{lin}$, and the growth, depend only on the other three parameters.

(principal-components)=
## Principal components

Each part is known on a grid of $k$ and $z$. For $1 + q$ this is more than 10,000 points, but they do not vary independently: a
few patterns describe all of them. These are the first three, for how $\ln(1 + q)$ varies over the training set at $z = 0$:

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt
import numpy as np

from emupk import Emulator
from emupk.plotting import COLORS, use_style

use_style()
model = Emulator.load("../models/emupk.npz").model
boost = model.components["nonlinear_boost"]
patterns = boost.patterns.reshape(len(boost.patterns), len(model.k), len(model.z))

fig, ax = plt.subplots()
for pattern, colour, name in zip(patterns, ("#257de0", "#f47230", "#00b894"), ("first", "second", "third")):
    ax.semilogx(model.k, pattern[:, 0] / np.abs(pattern[:, 0]).max(), color=colour, label=name)
ax.axhline(0, color=COLORS["zero"], lw=0.8, zorder=1)
ax.set(xlabel=r"$k$  [$h\,\mathrm{Mpc}^{-1}$]", ylabel="pattern at $z = 0$ (scaled to 1)")
ax.legend()
plt.show()
```

We keep as many patterns as needed for an error below $10^{-4}$ in $\ln(1 + q)$, and $10^{-5}$ in the other two parts:

```{code-cell} python3
:tags: [hide-input]

for name, component in model.components.items():
    print(f"{name:16s} {component.patterns.shape[1]:6d} grid points -> {len(component.bank):2d} patterns")
```

## Gaussian Processes

The weight of each pattern depends on the cosmology, and one Gaussian Process learns this dependence from the training set. It
is semi-parametric, with two terms:

- a **second-order polynomial**, which describes most of the variation. Its coefficients have a Gaussian prior, and are
  marginalised analytically.
- a **kernel** (RBF, with one lengthscale for each parameter), which describes what the polynomial misses.

The kernel parameters are those that maximise the evidence. Mean, variance and derivatives of the prediction all have simple
formulas, and `emupk` evaluates all processes together. This is why it is fast.

## The predicted error

The error of $\ln P$ combines the predictive variance of every Gaussian Process, carried through the patterns, with the
patterns that were left out. Both keep their correlations over $k$ and $z$, which matter for the lensing spectra. The
{doc}`tutorial on errors <tutorials/02-errors>` shows them.

(jumps)=
## Jumps in the training set

An emulator can only be as good as its training set. CLASS computes the non-linear power spectrum with halofit, which first has
to find the scale at which structure becomes non-linear. At high redshift this scale is very small, so it is found at large
$k$. If it lies beyond the largest wavenumber that CLASS was given, CLASS **silently returns the linear power spectrum**.

The boost then jumps to exactly 1 from one redshift to the next. This is a cosmology with little small-scale structure, outside
our prior box, for three values of the largest wavenumber:

```{code-cell} python3
:tags: [hide-input]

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

No smooth emulator can learn such a jump, and its error spreads to the cosmologies nearby. So:

- the prior box and the largest wavenumber of CLASS were chosen so that this never happens inside the box
- every run is checked, and a run in which CLASS fails is an error

## Weak lensing

The lensing spectra use the Limber approximation, with $k = (\ell + 1/2) / \chi$. Distances are computed for a flat universe with
massive neutrinos, without CLASS. Intrinsic alignments follow the non-linear alignment model.

The derivatives of the spectra are analytic. They include how distances, $\Omega_m$ and the growth depend on the parameters, and
that $k$ changes with the distance at fixed $\ell$. The error is integrated along the line of sight with its correlations.

## What it is not

- It is trained on **halofit**, which differs from simulations by several percent.
- The **neutrino mass** is fixed to 0.06 eV.
- It covers **flat ΛCDM** only.
