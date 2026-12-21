---
hide-toc: true
---

# emupk

```{raw} html
<p class="hero">A fast and accurate emulator of the matter power spectrum and weak lensing spectra of CLASS, with errors and
derivatives.</p>
```

```{raw} html
<div class="movie">
  <div id="emupk-demo">
    <video class="only-light" muted loop playsinline preload="none" poster="_static/emupk-light.jpg"
           aria-label="The power spectrum changes with each cosmological parameter and with redshift. CLASS then agrees with the emulator.">
      <source src="_static/emupk-light.mp4" type="video/mp4">
    </video>
    <video class="only-dark" muted loop playsinline preload="none" poster="_static/emupk-dark.jpg"
           aria-label="The power spectrum changes with each cosmological parameter and with redshift. CLASS then agrees with the emulator.">
      <source src="_static/emupk-dark.mp4" type="video/mp4">
    </video>
  </div>
  <p>Every curve is a prediction of <code>emupk</code>. The dashed line is CLASS, for the cosmology where the dials stop, at every redshift.</p>
</div>
<script type="module">
  const host = document.getElementById("emupk-demo");
  try {
    const { mount } = await import(new URL("_static/emupk-demo.js", location.href));
    await mount(host, "_static");
  } catch (error) {
    // the film shows the same
    console.warn("The interactive figure could not start.", error);
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    host.querySelectorAll("video").forEach((video) => (still ? (video.controls = true) : video.play()));
  }
</script>
```

Computing the non-linear matter power spectrum $P(k, z)$ with CLASS takes seconds. A Bayesian analysis needs it many
thousands of times. `emupk` learns it with Gaussian Processes, and predicts it in about a millisecond.

It splits the power spectrum into three parts, and predicts each of them:

$$
P(k, z) = \underbrace{A(z)}_\text{growth}\;\underbrace{[1 + q(k, z)]}_\text{non-linear boost}\;
\underbrace{P_\mathrm{lin}(k, 0)}_\text{linear power today}
$$

```python
from emupk import Emulator

emulator = Emulator.load()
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
accuracy
challenges-and-changes
```

```{toctree}
:hidden:
:caption: API

api/emulator
api/lensing
api/settings
```

```{toctree}
:hidden:
:caption: About

citation
```
