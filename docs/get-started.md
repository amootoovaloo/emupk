# Get started

## Install

`emupk` needs Python 3.10 or later, NumPy and SciPy. The trained emulator comes with it:

```bash
pip install git+https://github.com/amootoovaloo/emupk.git
```

There are two optional extras:

```bash
pip install "emupk[plots] @ git+https://github.com/amootoovaloo/emupk.git"   # matplotlib, for the figures of the tutorials
pip install "emupk[class] @ git+https://github.com/amootoovaloo/emupk.git"   # CLASS, only to compare with it or to retrain
```

## First prediction

Load the trained emulator, and describe a cosmology by its five parameters:

```python
import numpy as np
from emupk import Emulator

emulator = Emulator.load()
cosmo = {
    "omega_cdm": 0.12,
    "omega_b": 0.0224,
    "ln10^{10}A_s": 3.044,
    "n_s": 0.965,
    "h": 0.67,
}

k = np.geomspace(1e-3, 10, 200)
z = np.linspace(0, 3, 30)
power = emulator.predict_power(cosmo, k, z)
power.mean  # shape (200, 30)
```

Ask for the error and the first derivatives when you need them. They are `None` otherwise:

```python
power = emulator.predict_power(cosmo, k, z, error=True, first_der=True)
power.error  # one sigma, shape (200, 30)
power.first_der  # shape (200, 30, 5)
power.derivative("omega_cdm")  # shape (200, 30)
```

## What it can predict

| Method | Quantity |
|---|---|
| `emulator.predict_growth(cosmo, z)` | Growth, $A(z)$ |
| `emulator.predict_linear_power(cosmo, k)` | Linear power spectrum today, $P_\mathrm{lin}(k, 0)$ |
| `emulator.predict_boost(cosmo, k, z)` | Non-linear boost, $1 + q(k, z)$ |
| `emulator.predict_power(cosmo, k, z)` | Non-linear power spectrum, $P(k, z)$ |
| `lensing.predict(cosmo)` | Lensing spectra, $C_\ell$ ({doc}`tutorial <tutorials/04-weak-lensing>`) |

`predict_power` and `lensing.predict` can also include baryon feedback, with the amplitude `a_bary`, and `lensing.predict` intrinsic
alignments, with the amplitude `a_ia`. Both are 0 by default. Add `nuisance=True` to get their derivatives too:

```python
power = emulator.predict_power(cosmo, k, z, first_der=True, a_bary=1.0, nuisance=True)
power.derivative("a_bary")  # shape (200, 30)
```

(units)=
## Units

- Wavenumbers $k$ are in $h$/Mpc.
- Power spectra are in (Mpc/$h$)³.
- All logarithms are natural.

(prior-box)=
## Prior box

The emulator was trained inside this box, for $0 \le z \le 5$ and $5 \times 10^{-4} \le k \le 50\,h$/Mpc. The summed
neutrino mass is fixed to 0.06 eV.

| Parameter | Lower | Upper |
|---|---|---|
| `omega_cdm` | 0.10 | 0.20 |
| `omega_b` | 0.019 | 0.026 |
| `ln10^{10}A_s` | 2.85 | 3.5 |
| `n_s` | 0.93 | 1.1 |
| `h` | 0.64 | 0.82 |

Outside the box, the emulator raises an error that names the parameter:

```text
OutsidePriorError: the emulator was not trained here: h = 0.9 is outside [0.64, 0.82]
```

In a sampler, check with `emulator.in_prior(cosmo)` first, as in the {doc}`sampling tutorial <tutorials/06-sampling>`.

## Work on the code

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/amootoovaloo/emupk.git
cd emupk
uv sync             # install the package and its development tools
uv run pytest       # run the tests
uv run ruff check   # check the style, including Google-style docstrings
```
