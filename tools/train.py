"""Train the emulator on data/train.npz, then compare it with CLASS (see score.py).

    python tools/train.py [--workers 8]

Writes models/emupk.npz, and a small sample of the test set for the unit tests.
Set OMP_NUM_THREADS=1 so that the workers do not compete for cores.
"""

import argparse
import time

import numpy as np
from paths import DATA, MODEL, TEST_SAMPLE
from score import score

from emupk import Emulator, Setup
from emupk.gp.train import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    workers = parser.parse_args().workers

    setup = Setup()
    with np.load(DATA / "train.npz") as f:
        data = dict(f)
    start = time.time()
    model = train(data, setup, workers)
    model.save(MODEL)
    sizes = {name: len(part.bank) for name, part in model.components.items()}
    print(f"trained {sum(sizes.values())} GPs {sizes} in {time.time() - start:.0f} s")

    score(Emulator.load(MODEL))

    with np.load(DATA / "test.npz") as f:
        test = dict(f)
    np.savez_compressed(
        TEST_SAMPLE,
        points=test["points"][::20],
        k=test["k"][::4],
        z=test["z"][::5],
        nonlinear=test["nonlinear"][::20, ::4, ::5],
    )
