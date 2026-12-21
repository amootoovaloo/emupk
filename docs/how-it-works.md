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

The mean prediction for the scaled parameters $\mathbf{x}$, from the $N$ training points $\mathbf{x}_n$, is

$$
f(\mathbf{x}) = \boldsymbol\phi(\mathbf{x})^\top \boldsymbol\beta + \sum_{n=1}^{N} k(\mathbf{x}, \mathbf{x}_n)\,\alpha_n,
\qquad
k(\mathbf{x}, \mathbf{x}') = \sigma^2 \exp\left[-\frac{1}{2} \sum_i \frac{(x_i - x_i')^2}{\ell_i^2}\right],
$$

where $\boldsymbol\phi = (1, \mathbf{x}, \mathbf{x}^2)$ are the terms of the polynomial, $\boldsymbol\beta$ its coefficients and
$\alpha_n$ the weights of the kernel.

The kernel parameters are those that maximise the evidence. Mean, variance and derivatives of the prediction all have simple
formulas, and `emupk` evaluates all processes together. This is why it is fast.

## The predicted error

The error of $\ln P$ combines the predictive variance of every Gaussian Process, carried through the patterns, with the
patterns that were left out. Both keep their correlations over $k$ and $z$, which matter for the lensing spectra. The
{doc}`tutorial on errors <tutorials/02-errors>` shows how to get it, and {meth}`emupk.Emulator.log_pk_covariance` returns the full
covariance.

## The training set

An emulator can only be as good as its training set. CLASS is run at 1,000 points of a maximin Latin hypercube, which fills the
{ref}`prior box <prior-box>` evenly, and every spectrum is checked. {ref}`working-with-class` explains how the settings are
chosen.

## Weak lensing

The lensing spectra of two redshift bins are an integral of $P(k, z)$ over the comoving distance $\chi$, in the Limber
approximation:

$$
C_\ell^{ij} = \int \mathrm{d}\chi\,\frac{W_i(\chi)\,W_j(\chi)}{\chi^2}\,P\left(\frac{\ell + 1/2}{\chi}, z(\chi)\right).
$$

The kernel of each bin is $W_i = g_i - A_\mathrm{IA} I_i$, with the lensing efficiency and the intrinsic alignment

$$
g_i(\chi) = \frac{3 \Omega_m H_0^2}{2 c^2}\,(1 + z)\,\chi \int_\chi^\infty \mathrm{d}\chi'\,n_i(\chi')\,
\frac{\chi' - \chi}{\chi'},
\qquad
I_i(\chi) = \frac{C_1 \rho_\mathrm{crit} \Omega_m}{\sqrt{A(z)}}\,n_i(\chi).
$$

Distances are computed for a flat universe with massive neutrinos, without CLASS.

The derivatives of the spectra are analytic. They include how distances, $\Omega_m$ and the growth depend on the parameters, and
that $k$ changes with the distance at fixed $\ell$. The error is integrated along the line of sight with its correlations.

## What it is not

- It is trained on **halofit**, which differs from simulations by several percent.
- The **neutrino mass** is fixed to 0.06 eV.
- It covers **flat ΛCDM** only.
