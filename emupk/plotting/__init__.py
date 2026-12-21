"""emupk figure style and helpers, the same as those of boltzemu (requires matplotlib).

    from emupk.plotting import CLASS_LINE, COLORS, PARAMETERS, confidence_band, use_style

Emulator curves are solid and coloured; CLASS is a thin dashed black line on top.
"""

from pathlib import Path

import matplotlib.pyplot as plt

STYLE = Path(__file__).with_name("emupk.mplstyle")

COLORS = {
    "class": "#191919",  # reference solver: near-black
    "emulator": "#257de0",  # emupk: blue
    "zero": "#9c9c9c",  # zero line
    "annotation": "#666666",  # secondary text
}

CLASS_LINE = dict(color=COLORS["class"], lw=1.2, ls=(0, (5, 4)), zorder=5)

# label of each cosmological parameter
PARAMETERS = {
    "omega_cdm": r"$\omega_\mathrm{cdm}$",
    "omega_b": r"$\omega_b$",
    "ln10^{10}A_s": r"$\ln(10^{10}A_s)$",
    "n_s": r"$n_s$",
    "h": r"$h$",
}

# ordered values (e.g. three redshifts): one hue, light to dark
SEQUENTIAL_BLUES = ["#7fb2ee", "#257de0", "#0d4a91"]


def use_style():
    """Applies the emupk style to all following figures."""
    plt.style.use(STYLE)


def confidence_band(ax, x, mean, sigma, color=COLORS["emulator"]):
    """Fills the 68% and 95% intervals of a Gaussian prediction.

    Args:
        ax: The axes to draw on.
        x: Horizontal coordinates.
        mean: Mean of the prediction.
        sigma: Its standard deviation.
        color: Colour of both intervals.
    """
    ax.fill_between(x, mean - 1.96 * sigma, mean + 1.96 * sigma, color=color, alpha=0.18, lw=0, label="95%")
    ax.fill_between(x, mean - sigma, mean + sigma, color=color, alpha=0.35, lw=0, label="68%")


def note(ax, text, loc=(0.03, 0.05), **kw):
    """Writes small grey text inside the axes.

    Args:
        ax: The axes to draw on.
        text: The text.
        loc: Its position, in units of the axes.
        **kw: Further arguments of ``ax.text``.
    """
    ax.text(*loc, text, transform=ax.transAxes, fontsize=10, color=COLORS["annotation"], **kw)
