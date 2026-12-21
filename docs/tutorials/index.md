# Tutorials

Each tutorial is a notebook. To run them yourself, clone the
[repository](https://github.com/amootoovaloo/emupk): they are in `docs/tutorials`. They are run again whenever this site is built,
so the output is always that of the current code. Only the last one needs CLASS.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} 1. Power spectra
:link: 01-power-spectrum
:link-type: doc

Predict $A(z)$, $1 + q(k, z)$, $P_\mathrm{lin}(k, 0)$ and $P(k, z)$, and compare them with CLASS.
:::

:::{grid-item-card} 2. Errors
:link: 02-errors
:link-type: doc

The confidence interval of the emulator, and the errors of its three parts.
:::

:::{grid-item-card} 3. Derivatives
:link: 03-derivatives
:link-type: doc

First derivatives with respect to the parameters, checked against CLASS.
:::

:::{grid-item-card} 4. Weak lensing
:link: 04-weak-lensing
:link-type: doc

Tomographic spectra and their derivatives, compared with CLASS, and baryon feedback.
:::

:::{grid-item-card} 5. A Fisher forecast
:link: 05-fisher-forecast
:link-type: doc

Use the derivatives to forecast the constraints of a lensing survey.
:::

:::{grid-item-card} 6. Sampling a posterior
:link: 06-sampling
:link-type: doc

Write a likelihood with the emulator, and sample it.
:::

:::{grid-item-card} 7. Train your own emulator
:link: 07-retraining
:link-type: doc

Change the prior box, run CLASS and train.
:::

::::

```{toctree}
:hidden:

01-power-spectrum
02-errors
03-derivatives
04-weak-lensing
05-fisher-forecast
06-sampling
07-retraining
```
