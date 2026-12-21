"""Where the scripts read and write files."""

from pathlib import Path

ROOT = Path(__file__).parent.parent
DESIGN = ROOT / "design" / "latin_hypercube_1000x5.csv"
DATA = ROOT / "data"
MODEL = ROOT / "emupk" / "models" / "emupk.npz"
TEST_SAMPLE = ROOT / "tests" / "reference" / "class.npz"
