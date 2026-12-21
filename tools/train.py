"""Train the emulator on data/train.npz, then compare it with CLASS (see score.py).

    python tools/train.py [--workers 8] [--output my_emulator.npz]

By default it replaces the model that comes with the package, and the small
sample of the test set for the unit tests. With --output it writes only that file.
Set OMP_NUM_THREADS=1 so that the workers do not compete for cores.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from paths import DATA, MODEL, TEST_SAMPLE
from score import score

from emupk import Emulator, Setup
from emupk.gp.train import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=MODEL)
    arguments = parser.parse_args()

    setup = Setup()
    with np.load(DATA / "train.npz") as f:
        data = dict(f)
    start = time.time()
    model = train(data, setup, arguments.workers)
    model.save(arguments.output)
    sizes = {name: len(part.bank) for name, part in model.components.items()}
    print(f"trained {sum(sizes.values())} GPs {sizes} in {time.time() - start:.0f} s")

    score(Emulator.load(arguments.output))

    if arguments.output == MODEL:
        with np.load(DATA / "test.npz") as f:
            test = dict(f)
        np.savez_compressed(
            TEST_SAMPLE,
            points=test["points"][::20],
            k=test["k"][::4],
            z=test["z"][::5],
            nonlinear=test["nonlinear"][::20, ::4, ::5],
        )
