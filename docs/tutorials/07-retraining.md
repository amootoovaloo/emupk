# 7. Train your own emulator

You may need another prior box, a finer grid or different CLASS settings. Then you have to make a new training set and train
again. It takes about 20 minutes on 16 cores, most of it for CLASS.

```{note}
This is the only tutorial that needs CLASS, so it is not run when this site is built.
```

## 1. Install CLASS

Clone the repository, and install it with CLASS. The option `-e` makes sure that your changes to the settings are used:

```bash
git clone https://github.com/amootoovaloo/emupk.git
cd emupk
pip install -e ".[class]"
```

## 2. Choose the settings

Everything is in `emupk/config.py`. The prior box and the grid are in {class}`~emupk.Setup`:

```python
priors = {
    "omega_cdm": (0.10, 0.20),
    "omega_b": (0.019, 0.026),
    "ln10^{10}A_s": (2.85, 3.5),
    "n_s": (0.93, 1.1),
    "h": (0.64, 0.82),
}
k_min, k_max, nk = 5e-4, 50.0, 401
z_max, nz = 5.0, 26
class_k_max = 200.0
```

Some advice:

- **Match `class_k_max` to your prior box.** Lower values of `omega_cdm`, `ln10^{10}A_s` and `n_s`, or a higher `z_max`, need a
  larger one ({ref}`why <jumps>`). CLASS then takes longer.
- **Keep `nk` at 400 or more.** This resolves the baryon acoustic oscillations.
- **A larger box needs more training points** for the same accuracy.

## 3. Test the worst corner

Before you start a long run, check the corner where the power on small scales is lowest. This takes less than a minute:

```python
from emupk.config import Setup
from emupk.cosmology.simulate import power_spectra

setup = Setup()
corner = {name: low for name, (low, high) in setup.priors.items()}
power_spectra(corner, setup)
```

If the range of wavenumbers is too short, a message tells you at which redshift, and you can raise `class_k_max`:

```text
RuntimeError: CLASS found no non-linear scale at z = 4.20; P_nl jumps to P_lin
```

## 4. Run CLASS

```bash
python tools/run_class.py --workers 8
```

This runs the 1,000 training points and 200 test points, and writes `data/train.npz` and `data/test.npz`. If you stop it, it
continues where it stopped. If any cosmology fails, it lists them all at the end.

The training points are a maximin Latin hypercube, which fills the box evenly. It is in `design/`, as numbers between 0 and 1,
and is scaled to your prior box.

```{warning}
Delete the folders in `data/` when you change the settings, so that old and new runs are not mixed. The script also checks this.
```

## 5. Train

```bash
OMP_NUM_THREADS=1 python tools/train.py --workers 8 --output my_emulator.npz
```

This takes about a minute. It writes `my_emulator.npz` and compares the emulator with CLASS on the test points, like the
table on the {doc}`accuracy page <../accuracy>`. One thread for each worker is faster, and makes the result reproducible.

## 6. Use it

```python
emulator = Emulator.load("my_emulator.npz")
emulator.priors  # your new box
```

The prior box is saved with the model, so the emulator raises an error outside your new limits.

## More accuracy

Almost all of the error comes from $1 + q(k, z)$. In order of effort:

1. Lower `pca_tolerance["nonlinear_boost"]` in {class}`~emupk.config.Training`, to keep more principal components.
2. Raise `nz`, to reduce the interpolation error between redshifts.
3. Use more training points. `design/make_latin_hypercube.R` makes a new design.
