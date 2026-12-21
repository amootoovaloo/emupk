"""Make the training and test sets with CLASS: data/train.npz and data/test.npz.

    python tools/run_class.py [--workers 8]

Training points are the 1000-point maximin Latin hypercube, scaled to the prior
box. The 200 test points are independent of it, and use a finer grid in k and z
so that the test also measures the interpolation error.
"""

import argparse
from dataclasses import replace

import numpy as np
from paths import DATA, DESIGN
from scipy.stats import qmc

from emupk.config import Setup
from emupk.cosmology.simulate import simulate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    workers = parser.parse_args().workers

    setup = Setup()
    design = np.loadtxt(DESIGN, delimiter=",", skiprows=1, usecols=range(1, 6), quotechar='"')
    fine = replace(setup, nk=801, nz=51)
    sobol = qmc.Sobol(len(setup.priors), seed=1).random(256)[:200]
    for name, unit, grid in (("test", sobol, fine), ("train", design, setup)):
        data = simulate(setup.scale(unit), grid, DATA / f"{name}_runs", workers)
        np.savez_compressed(DATA / f"{name}.npz", **data)
        print(name, "done:", len(unit), "cosmologies", flush=True)
