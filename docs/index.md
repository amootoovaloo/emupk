---
hide-toc: true
---

# emupk

```{raw} html
<p class="hero">A fast and accurate emulator of the matter power spectrum and weak lensing spectra of CLASS, with errors and
derivatives.</p>
```

Computing the non-linear matter power spectrum $P(k, z)$ with CLASS takes seconds. A Bayesian analysis needs it many
thousands of times. `emupk` learns it with Gaussian Processes, and predicts it in about a millisecond.

It splits the power spectrum into three parts, and predicts each of them:

$$
P(k, z) = \underbrace{A(z)}_\text{growth}\;\underbrace{[1 + q(k, z)]}_\text{non-linear boost}\;
\underbrace{P_\mathrm{lin}(k, 0)}_\text{linear power today}
$$

```{image} ../examples/figures/04_power.png
:alt: P(k, z) of the emulator (solid) and of CLASS (dashed) at three redshifts
:width: 620px
:align: center
```

```python
from emupk import Emulator

emulator = Emulator.load("models/emupk.npz")
cosmo = {
    "omega_cdm": 0.12,
    "omega_b": 0.0224,
    "ln10^{10}A_s": 3.044,
    "n_s": 0.965,
    "h": 0.67,
}
power = emulator.predict_power(cosmo, error=True, first_der=True)
```

::::{grid} 1 2 2 2
:gutter: 3
:margin: 4 4 0 0

:::{grid-item-card} Get started
:link: get-started
:link-type: doc

Install `emupk` and make a first prediction.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

From the power spectrum to a Fisher forecast and a posterior, step by step.
:::

:::{grid-item-card} How it works
:link: how-it-works
:link-type: doc

The decomposition, the Gaussian Processes and the training set.
:::

:::{grid-item-card} Accuracy
:link: accuracy
:link-type: doc

Each part compared with CLASS, for 200 cosmologies that it has not seen.
:::

::::

```{toctree}
:hidden:

get-started
tutorials/index
how-it-works
working-with-class
accuracy
since-the-papers
```

```{toctree}
:hidden:
:caption: Reference

reference/emulator
reference/lensing
reference/training
reference/internals
citation
```
