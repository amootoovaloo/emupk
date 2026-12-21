# emupk

**An emulator for the 3D matter power spectrum and weak lensing**

[![arXiv](https://img.shields.io/badge/arXiv-2005.06551-red)](https://arxiv.org/abs/2005.06551)
[![arXiv](https://img.shields.io/badge/arXiv-2105.02256-red)](https://arxiv.org/abs/2105.02256)
[![Documentation](https://img.shields.io/badge/docs-amootoovaloo.github.io%2Femupk-1f5eb8)](https://amootoovaloo.github.io/emupk/)
[![License](https://img.shields.io/github/license/amootoovaloo/emupk)](LICENSE)

`emupk` predicts the non-linear matter power spectrum $P(k, z)$ of CLASS (halofit) with Gaussian Processes. It splits it as

$$P(k, z) = A(z)\,[1 + q(k, z)]\,P_\mathrm{lin}(k, 0)$$

and gives each part, $P(k, z)$ and the weak lensing spectra with:

- the **mean**, in about a millisecond for $P(k, z)$
- the **error** of the emulator, if you ask for it
- the **first derivatives** with respect to the cosmological parameters, if you ask for them

You need CLASS only to retrain the emulator.

**[Documentation and tutorials](https://amootoovaloo.github.io/emupk/)**, from a first prediction to a Fisher forecast and a posterior.

![P(k, z) of the emulator (solid) and of CLASS (dashed) at three redshifts](examples/figures/04_power.png)

## Install

From a clone of this repository:

```bash
pip install .            # the emulator
pip install ".[plots]"   # also matplotlib, for the figures
pip install ".[class]"   # also CLASS, to retrain the emulator
```

## Use

```python
import numpy as np
from emupk import Emulator

emulator = Emulator.load("models/emupk.npz")
cosmo = {"omega_cdm": 0.12, "omega_b": 0.0224, "ln10^{10}A_s": 3.044, "n_s": 0.965, "h": 0.67}
k, z = np.geomspace(1e-3, 10, 200), np.linspace(0, 3, 30)

power = emulator.predict_power(cosmo, k, z, error=True, first_der=True)
power.mean  # (200, 30)
power.error  # (200, 30), one sigma
power.first_der  # (200, 30, 5)
power.derivative("omega_cdm")  # (200, 30)
```

`error` and `first_der` are `False` by default, and the results are then `None`. Every quantity works in the same way:

| Method | Quantity |
|---|---|
| `emulator.predict_growth(cosmo, z)` | $A(z)$ |
| `emulator.predict_linear_power(cosmo, k)` | $P_\mathrm{lin}(k, 0)$ |
| `emulator.predict_boost(cosmo, k, z)` | $1 + q(k, z)$ |
| `emulator.predict_power(cosmo, k, z)` | $P(k, z)$; add baryon feedback with `a_bary=1.0` |
| `lensing.predict(cosmo)` | $C_\ell$; add intrinsic alignments with `a_ia=1.0` |

For weak lensing, choose the redshift bins and the multipoles first:

```python
from emupk import RedshiftBins, WeakLensing

bins = RedshiftBins.gaussian(centres=[0.5, 1.0], widths=0.1, z=np.linspace(0, 2, 200))
lensing = WeakLensing(emulator, bins, ells=np.geomspace(10, 3000, 30))
c_ell = lensing.predict(cosmo, error=True, first_der=True)  # mean: (30, 2, 2)
```

$k$ is in $h$/Mpc, $P$ in (Mpc/$h$)³, and all logarithms are natural. The notebook
[examples/quickstart.ipynb](examples/quickstart.ipynb) compares these quantities with CLASS and shows how CLASS was run.

## Prior box

The emulator was trained inside this box, for $0 \le z \le 5$ and $5 \times 10^{-4} \le k \le 50\,h$/Mpc, with the summed
neutrino mass fixed to 0.06 eV:

| Parameter | Lower | Upper |
|---|---|---|
| `omega_cdm` | 0.10 | 0.20 |
| `omega_b` | 0.019 | 0.026 |
| `ln10^{10}A_s` | 2.85 | 3.5 |
| `n_s` | 0.93 | 1.1 |
| `h` | 0.64 | 0.82 |

Outside it, the emulator raises `OutsidePriorError`. In a sampler, check with `emulator.in_prior(cosmo)` first.

## Accuracy

The emulator has three parts, for $A(z)$, $P_\mathrm{lin}(k, 0)$ and $1 + q(k, z)$. This is the difference between the
emulator and CLASS for each of them, and for the quantities made from them:

| Quantity | Median | Mean | Largest |
|---|---|---|---|
| $A(z)$ | 0.00004% | 0.0003% | 0.015% |
| $P_\mathrm{lin}(k, 0)$ | 0.0002% | 0.0005% | 0.043% |
| $1 + q(k, z)$ | 0.003% | 0.007% | 0.48% |
| **$P(k, z)$** | **0.003%** | **0.007%** | **0.47%** |
| $C_\ell$ (shear) | 0.005% | 0.006% | 0.044% |

These are absolute relative differences for 200 test cosmologies, drawn from the prior box and not used in training,
over all $k$ and $z$ of the emulator. The test grid is finer than the training grid, so interpolation is included. The error
of $P(k, z)$ comes almost entirely from $1 + q(k, z)$. $C_\ell$ is compared with the same lensing integrals over the
$P(k, z)$ of CLASS, for two redshift bins and $10 \le \ell \le 3000$.

`python tools/score.py` prints this table, once `tools/run_class.py` has made the test set.

## Retrain

```bash
python tools/run_class.py --workers 8                    # about 20 minutes on 16 cores
OMP_NUM_THREADS=1 python tools/train.py --workers 8      # about a minute
```

The prior box, the grid and all other settings are in [emupk/config.py](emupk/config.py). If you widen the prior box, CLASS
may no longer find the non-linear scale at high redshift. The first script then stops and lists those cosmologies.

`OMP_NUM_THREADS=1` stops the workers from competing for cores, and makes the result reproducible.

## Contents

| Path | What it contains |
|---|---|
| `emupk/emulator.py` | $P(k, z)$ and its parts, with errors and derivatives |
| `emupk/lensing.py` | Weak lensing spectra and redshift bins |
| `emupk/prediction.py` | What the `predict` methods return |
| `emupk/config.py` | Every setting |
| `emupk/background.py` | Distances and expansion rate |
| `emupk/baryons.py` | Baryon feedback |
| `emupk/model.py`, `emupk/gp.py`, `emupk/interpolation.py` | The trained model, its Gaussian Processes and splines |
| `emupk/simulate.py`, `emupk/train.py` | CLASS runs and training |
| `emupk/plotting/` | Figure style |
| `models/` | The trained emulator |
| `design/` | The Latin hypercube of the training set |
| `tools/` | Scripts that make the training set and the model |
| `docs/` | The documentation and its tutorials |
| `examples/` | Quickstart notebook and its figures |
| `tests/` | Tests, run with `pytest` |

To work on the code, run `uv sync`, then `uv run pytest` and `uv run ruff check`. Docstrings follow the Google style, which
`ruff` checks.

## Changes since the papers

This is a slightly modified version of the emulator in the papers below. The formalism is the same, but each part of
$P(k, z)$ is now compressed with a **principal component analysis (PCA)**. There is one Gaussian Process for each principal
component (55 in total), instead of one for each point of the grid in $k$ and $z$ (860). It was also trained on new CLASS runs.
The documentation [lists all changes](https://amootoovaloo.github.io/emupk/since-the-papers.html).

## Citation

If you use this code in your research, please cite [2005.06551](https://arxiv.org/abs/2005.06551) and
[2105.02256](https://arxiv.org/abs/2105.02256):

```bibtex
@ARTICLE{2020MNRAS.497.2213M,
       author = {{Mootoovaloo}, Arrykrishna and {Heavens}, Alan F. and {Jaffe}, Andrew H. and {Leclercq}, Florent},
        title = {Parameter inference for weak lensing using Gaussian Processes and MOPED},
      journal = {\mnras},
         year = 2020,
        month = jul,
       volume = {497},
       number = {2},
        pages = {2213-2226},
          doi = {10.1093/mnras/staa2102},
archivePrefix = {arXiv},
       eprint = {2005.06551},
 primaryClass = {astro-ph.CO}
}

@ARTICLE{2022A&C....3800508M,
       author = {{Mootoovaloo}, A. and {Jaffe}, A.~H. and {Heavens}, A.~F. and {Leclercq}, F.},
        title = {Kernel-based emulator for the 3D matter power spectrum from CLASS},
      journal = {Astronomy and Computing},
         year = 2022,
        month = jan,
       volume = {38},
          eid = {100508},
        pages = {100508},
          doi = {10.1016/j.ascom.2021.100508},
archivePrefix = {arXiv},
       eprint = {2105.02256},
 primaryClass = {astro-ph.CO}
}
```
