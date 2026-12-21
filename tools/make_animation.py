"""Make the animation of the home page and of the README.

    python tools/make_animation.py class     # one CLASS run: docs/data/animation.npz
    python tools/make_animation.py light     # docs/_static/emupk-light.mp4 (or dark)

It shows k P(k). Every curve is a prediction of the emulator. The dashed curve is CLASS, for
the cosmology where the parameters stop, at every redshift. Needs matplotlib and ffmpeg.
"""

import subprocess
import sys
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from paths import ROOT
from scipy.interpolate import RectBivariateSpline

from emupk import Emulator, Setup
from emupk.cosmology.background import Background
from emupk.plotting import PARAMETERS, use_style

CLASS_FILE = ROOT / "docs" / "data" / "animation.npz"
FPS, SIZE, DPI = 30, (8, 5), 160
K = np.geomspace(2.5e-3, 10, 600)

START = {"omega_cdm": 0.145, "omega_b": 0.0225, "ln10^{10}A_s": 3.15, "n_s": 1.0, "h": 0.72}
STOP = {"omega_cdm": 0.118, "omega_b": 0.0205, "ln10^{10}A_s": 3.38, "n_s": 0.96, "h": 0.78}
LABELS = {**PARAMETERS, "ln10^{10}A_s": "$A_s$", "z": "$z$"}
Z_MAX = 3.0
MEANING = {
    "omega_cdm": "how much dark matter there is",
    "omega_b": "how much ordinary matter there is",
    "ln10^{10}A_s": "how strong the first fluctuations were",
    "n_s": "how they were spread over scales",
    "h": "how fast the Universe expands today",
}
THEMES = {
    "light": dict(back="#ffffff", text="#16191f", soft="#8a93a3", track="#dfe5ee", line="#1f5eb8", trail="#7fb2ee"),
    "dark": dict(back="#0e1116", text="#e8ebf0", soft="#8d96a7", track="#2a313d", line="#80b1f5", trail="#3f74bd"),
}

# the scenes, in seconds
HOLD, SWEEP, REDSHIFT, MOVE, DRAW, COMPARE, BACK = 0.6, 1.5, 4.0, 1.3, 0.9, 1.4, 1.1


def ease(t):
    """Smooth start and stop, for t from 0 to 1."""
    t = np.clip(t, 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def years_ago(cosmo, z):
    """How long ago light at redshift z was emitted, in billions of years."""
    redshifts = np.linspace(0, z, 400)
    expansion = Background(cosmo, Setup().M_tot, Z_MAX).expansion(redshifts)
    return 9.7779 / cosmo["h"] * np.trapezoid(1 / ((1 + redshifts) * expansion), redshifts)


def timeline(priors):
    """For every frame: the parameters, the one that moves, and the progress of CLASS and its label."""
    names, frames = list(START), []

    def add(seconds, scene):
        count = round(seconds * FPS)
        frames.extend(scene((n + 1) / count) for n in range(count))

    def sweep(name):
        reach = 0.88 * min(START[name] - priors[name][0], priors[name][1] - START[name])

        def scene(t):
            shift = np.sin(2 * np.pi * ease(t)) * reach
            return {**START, name: START[name] + shift}, name, min(1, 6 * t, 6 * (1 - t)), 0.0, 0.0

        return scene

    def redshift(t):
        return {**STOP, "z": Z_MAX * ease(1 - abs(2 * t - 1))}, "z", 1.0, 1.0, 1.0

    def between(a, b, t):
        return {name: a[name] + ease(t) * (b[name] - a[name]) for name in names}

    add(HOLD, lambda t: (START, None, 0.0, 0.0, 0.0))
    for name in names:
        add(SWEEP, sweep(name))
    add(MOVE, lambda t: (between(START, STOP, t), None, 0.0, 0.0, 0.0))
    add(DRAW, lambda t: (STOP, None, 0.0, ease(t), ease(2 * t - 1)))
    add(COMPARE, lambda t: (STOP, None, 0.0, 1.0, 1.0))
    add(REDSHIFT, redshift)
    add(BACK, lambda t: (between(STOP, START, t), None, 0.0, max(0, 1 - 4 * t) * 1j, max(0, 1 - 4 * t)))
    return frames


def dial(ax, colour, centre, label, theme):
    """A dial, and a function that sets its value from 0 to 1."""
    angle = np.linspace(1.25 * np.pi, -0.25 * np.pi, 120)
    x, y = centre + np.cos(angle), np.sin(angle)
    ax.plot(x, y, color=theme["track"], lw=5, solid_capstyle="round")
    (arc,) = ax.plot([], [], color=colour, lw=5, solid_capstyle="round")
    (knob,) = ax.plot([], [], "o", color=theme["back"], mec=colour, mew=2.6, ms=9.5, zorder=5)
    ax.text(centre, -0.08, label, color=theme["text"], ha="center", va="center", fontsize=14)
    value = ax.text(centre, -1.12, "", color=theme["soft"], ha="center", va="center", fontsize=10)

    def update(fraction, text, active):
        count = 1 + int(round(fraction * 119))
        arc.set_data(x[:count], y[:count])
        knob.set_data([x[count - 1]], [y[count - 1]])
        knob.set_markersize(9.5 + 3 * active)
        value.set_text(text)

    return update


def render(name):
    """Draw every frame, and pipe them to ffmpeg."""
    theme, emulator = THEMES[name], Emulator.load()
    with np.load(CLASS_FILE) as data:
        class_log_power = RectBivariateSpline(np.log(data["k"]), data["z"], np.log(data["power"]))
        seconds = float(data["seconds"])

    matplotlib.use("Agg")  # draw off screen, at exactly the size of the video
    use_style()
    plt.rcParams.update({"xtick.top": False, "ytick.right": False, "axes.edgecolor": theme["soft"]})
    fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor=theme["back"])
    ax = fig.add_axes((0.105, 0.37, 0.865, 0.56), facecolor=theme["back"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xscale="log", xlim=(K[0], K[-1]), ylim=(0, 1750))
    ax.set_xlabel(r"$k$  [$h\,\mathrm{Mpc}^{-1}$]", color=theme["soft"], labelpad=1)
    ax.set_ylabel(r"$k\,P(k)$  [$(\mathrm{Mpc}/h)^2$]", color=theme["soft"])
    ax.tick_params(colors=theme["soft"], which="both", labelcolor=theme["soft"], labelsize=10)

    trail = LineCollection([], colors=theme["trail"], lw=1.1, zorder=2)
    ax.add_collection(trail)
    (curve,) = ax.plot([], [], color=theme["line"], lw=3.2, zorder=4)
    (exact,) = ax.plot([], [], color=theme["text"], lw=1.5, ls=(0, (5, 4)), zorder=5)
    meaning = ax.text(0.03, 0.9, "", transform=ax.transAxes, color=theme["text"], fontsize=15)
    when = ax.text(0.99, 0.9, "", transform=ax.transAxes, color=theme["text"], fontsize=15, ha="right")
    speed = [
        ax.text(0.03, 0.9, "emupk", transform=ax.transAxes, color=theme["line"], fontsize=15, weight="bold"),
        ax.text(0.15, 0.9, "1 millisecond", transform=ax.transAxes, color=theme["text"], fontsize=15),
        ax.text(0.03, 0.79, "CLASS", transform=ax.transAxes, color=theme["text"], fontsize=15, weight="bold"),
        ax.text(0.15, 0.79, f"{seconds:.0f} seconds", transform=ax.transAxes, color=theme["text"], fontsize=15),
    ]

    panel = fig.add_axes((0.03, 0.015, 0.94, 0.235), facecolor="none")
    panel.set(xlim=(-1.5, 18.0), ylim=(-1.45, 1.3), aspect="equal")
    panel.axis("off")
    dials = {p: dial(panel, theme["line"], 3.3 * n, label, theme) for n, (p, label) in enumerate(LABELS.items())}
    digits = {"omega_cdm": 3, "omega_b": 4, "n_s": 3, "h": 3, "z": 2}
    limits = {**emulator.priors, "z": (0.0, Z_MAX)}

    def written(parameter, value):
        if parameter == "ln10^{10}A_s":
            return rf"${np.exp(value) / 10:.2f} \times 10^{{-9}}$"
        return f"{value:.{digits[parameter]}f}"

    output = ROOT / "docs" / "_static" / f"emupk-{name}.mp4"
    width, height = SIZE[0] * DPI, SIZE[1] * DPI
    command = f"ffmpeg -v error -y -f rawvideo -pix_fmt rgba -s {width}x{height} -r {FPS} -i - -an -c:v libx264"
    command += " -preset veryslow -crf 22 -pix_fmt yuv420p -movflags +faststart"
    pipe = subprocess.Popen([*command.split(), str(output)], stdin=subprocess.PIPE)

    past = []
    for cosmo, active, strength, drawn, label in timeline(emulator.priors):
        z = cosmo.get("z", 0.0)
        parameters = {parameter: cosmo[parameter] for parameter in START}
        power = K * emulator.pk(parameters, K, [z])[:, 0]
        curve.set_data(K, power)
        past = [(line, age + 1) for line, age in past if age < 26]
        trail.set_segments([line for line, _ in past[::2]])
        trail.set_color([to_rgba(theme["trail"], 0.5 * (1 - age / 27) ** 1.5) for _, age in past[::2]])
        past.append((np.column_stack([K, power]), 0))

        fading = isinstance(drawn, complex)
        shown = len(K) if fading else int(drawn * len(K))
        exact.set_data(K[:shown], (K * np.exp(class_log_power(np.log(K), z)[:, 0]))[:shown])
        exact.set_alpha(drawn.imag if fading else 1.0)
        for text in speed:
            text.set_alpha(label)
        meaning.set_text(f"{LABELS[active]}:  {MEANING[active]}" if active in MEANING else "")
        when.set_text(f"looking back {years_ago(parameters, z):.1f} billion years" if z > 0.005 else "")
        top = 1750 / (1 + z) ** 0.8  # zoom in a little on the smaller spectra of the past
        ax.set_ylim(0, top)
        ax.set_yticks(np.arange(0, top, 500 if top > 1200 else 200 if top > 600 else 100))
        ax.minorticks_off()
        meaning.set_alpha(strength)
        for parameter, update in dials.items():
            low, high = limits[parameter]
            value = cosmo.get(parameter, 0.0)
            update((value - low) / (high - low), written(parameter, value), strength * (parameter == active))
        fig.canvas.draw()
        pipe.stdin.write(fig.canvas.buffer_rgba())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")
    print(f"{output.relative_to(ROOT)}: {output.stat().st_size / 1e6:.2f} MB")


def run_class():
    """The CLASS curve, with the settings of the training set, and the time that it takes."""
    from emupk.cosmology.simulate import power_spectra

    start = time.perf_counter()
    setup = Setup()
    nonlinear, _ = power_spectra(STOP, setup)
    seconds = time.perf_counter() - start
    np.savez_compressed(CLASS_FILE, k=setup.k, z=setup.z, power=nonlinear, seconds=seconds)
    difference = Emulator.load().pk(STOP, setup.k.clip(max=50.0), setup.z) / nonlinear - 1
    print(f"CLASS took {seconds:.1f} s; largest difference {100 * np.abs(difference).max():.3f}%")


if __name__ == "__main__":
    run_class() if sys.argv[1] == "class" else render(sys.argv[1])
