"""Figures for the tutorial page "Kernels and linear filters".

Run from the worktree root: ``.venv/bin/python docs/figures/linear.py``.
The script writes PNG files to ``docs/quarto/images/linear/``. Every filtered value
and kernel weight in the figures comes from an reducers call. The
summed-area table diagram is drawn with NumPy and checked against
``variable_mean_filter``.
"""

from __future__ import annotations

import logging

import _style
import matplotlib.pyplot as plt
import numpy as np
import reducers.ndfilters as rdf
from matplotlib.patches import Rectangle

logger = logging.getLogger(__name__)

TOPIC = "linear"
# Crop of the test image with stars, cosmic rays, and no NaN pixel within
# 9 pixels, so filters with a radius up to 8 pixels stay finite in the crop.
CLEAN = (slice(66, 126), slice(0, 58))
# Crop around the NaN bad column (the same crop as the windows page).
COLUMN = (slice(4, 52), slice(46, 94))
SIGMA = 2.0  # Gaussian width in pixels for the image figures (arbitrary choice).
WINDOW = 15  # Savitzky-Golay window length for the signal figures (arbitrary).
DEGREE = 3  # Savitzky-Golay polynomial degree for the signal figures (arbitrary).


def signed_limits(values: np.ndarray) -> tuple[float, float]:
    """Return symmetric display limits for a signed map.

    Parameters
    ----------
    values : numpy.ndarray
        Finite signed values.

    Returns
    -------
    tuple of float
        ``(-v, v)`` with ``v`` the 99th percentile of ``abs(values)``. The
        percentile is an arbitrary display choice that saturates the brightest stars.
    """
    limit = float(np.percentile(np.abs(values), 99.0))
    return -limit, limit


def overview() -> None:
    """Smooth the test image with a box and a Gaussian kernel via convolve."""
    data = _style.demo_image().data
    box = rdf.kernels.box(size=7, ndim=2)
    gauss = rdf.kernels.gaussian(sigma=SIGMA, ndim=2)
    labels = ("data", "box(size=7)", f"gaussian(sigma={SIGMA:g})")
    results = (
        (labels[0], data, None),
        (f"convolve with\n{labels[1]}", rdf.convolve(data, weights=box), box),
        (f"convolve with\n{labels[2]}", rdf.convolve(data, weights=gauss), gauss),
    )
    fig = plt.figure(figsize=(_style.WIDTH, 2.4))
    grid = fig.add_gridspec(1, 4, width_ratios=(1, 1, 1, 1.45), wspace=0.08)
    limits = None
    row = 106  # Image row through the close star pair.
    hit = (14, 32)  # One-pixel cosmic ray, (y, x) inside the crop.
    streak = (34, 21.5)  # Center of the 4-pixel cosmic-ray streak, inside the crop.
    notes = ("1-pixel\ncosmic ray", "7 x 7\nsquare", "round\nblur")
    for column, (title, values, weights) in enumerate(results):
        ax = fig.add_subplot(grid[0, column])
        drawn = _style.show(ax, values[CLEAN], title, limits=limits)
        limits = drawn.get_clim()
        ax.title.set_fontsize(9)
        ax.axhline(row - CLEAN[0].start, color=_style.COLORS["sky"], lw=0.8, ls="--")
        ax.annotate(
            notes[column],
            xy=(hit[1], hit[0]),
            xytext=(13, 2),
            color="white",
            fontsize=7,
            ha="center",
            va="bottom",
            arrowprops={"arrowstyle": "->", "color": "white", "shrinkB": 5},
        )
        if column == 0:
            ax.annotate(
                "4-pixel\ncosmic ray",
                xy=(streak[1], streak[0]),
                xytext=(44, 30),
                color="white",
                fontsize=7,
                ha="center",
                va="center",
                arrowprops={"arrowstyle": "->", "color": "white", "shrinkB": 4},
            )
        if weights is not None:
            inset = ax.inset_axes((0.64, 0.64, 0.34, 0.34))
            inset.imshow(weights, cmap="magma", vmin=0, vmax=weights.max())
            inset.set_xticks([])
            inset.set_yticks([])
            ax.text(
                0.81,
                0.62,
                "kernel",
                transform=ax.transAxes,
                color="white",
                fontsize=7,
                ha="center",
                va="top",
            )
    profile = fig.add_subplot(grid[0, 3])
    x = np.arange(CLEAN[1].start, CLEAN[1].stop)
    styles = (".", "-", "-")
    colors = (_style.COLORS["data"], _style.COLORS["orange"], _style.COLORS["blue"])
    for (_, values, _), style, color, label in zip(
        results, styles, colors, labels, strict=True
    ):
        profile.plot(x, values[row, CLEAN[1]], style, color=color, label=label, ms=3)
    profile.set_ylim(5, 38)  # Room above the star peak (26) for the legend.
    profile.set_xlabel("x (pixel)")
    profile.set_ylabel(f"value along row {row} (dashed)")
    profile.yaxis.set_label_position("right")
    profile.yaxis.tick_right()
    profile.spines[["left"]].set_visible(False)
    profile.spines[["right"]].set_visible(True)
    profile.legend(loc="upper right")
    _style.save(fig, TOPIC, "overview")


def orientation() -> None:
    """Show, in 1-D, how correlate and convolve place the kernel weights."""
    signal = np.zeros(7)
    signal[3] = 1.0  # The single 1.
    weights = np.array([1.0, 2.0, 3.0])
    symmetric = np.array([1.0, 2.0, 1.0])
    output = 2  # Output index whose window the figure draws.
    window = slice(output - 1, output + 2)
    correlated = rdf.correlate(signal, weights=weights)
    convolved = rdf.convolve(signal, weights=weights)
    sym_correlated = rdf.correlate(signal, weights=symmetric)
    if not np.array_equal(sym_correlated, rdf.convolve(signal, weights=symmetric)):
        raise RuntimeError("convolve and correlate differ for a symmetric kernel")
    for used, result in ((weights, correlated), (weights[::-1], convolved)):
        if np.dot(used, signal[window]) != result[output]:
            raise RuntimeError("drawn window sum does not match the reducers output")
    rows = (
        ("input: zeros and a single 1", signal, "input"),
        (
            "correlate: kernel [1, 2, 3] as given,\non the window of output 2",
            weights,
            "kernel",
        ),
        ("correlate output", correlated, "output"),
        (
            "convolve: kernel flipped to [3, 2, 1],\non the window of output 2",
            weights[::-1],
            "kernel",
        ),
        ("convolve output", convolved, "output"),
        (
            "symmetric kernel [1, 2, 1]:\ncorrelate = convolve output",
            sym_correlated,
            "output",
        ),
    )
    sums = {
        1: "sum of weight × input:\n1·0 + 2·0 + 3·1 = 3",
        3: "sum of weight × input:\n3·0 + 2·0 + 1·1 = 1",
    }
    orange = _style.COLORS["orange"]
    fig, ax = plt.subplots(figsize=(_style.WIDTH, 3.2))
    for number, (label, values, kind) in enumerate(rows):
        y = -number
        ax.text(-0.75, y, label, ha="right", va="center", fontsize=8)
        if kind == "kernel":
            columns = range(window.start, window.stop)
            cells = zip(columns, values, strict=True)
        else:
            cells = enumerate(values)
        for column, value in cells:
            fill = "white"
            if kind == "kernel":
                fill = orange if signal[column] == 1.0 else "#cfe6f7"
            elif kind == "input" and value == 1.0:
                fill = orange
            elif kind == "output" and number in (2, 4) and column == output:
                fill = orange
            ax.add_patch(
                Rectangle((column - 0.45, y - 0.4), 0.9, 0.8, fc=fill, ec="0.6", lw=0.8)
            )
            ax.text(
                column,
                y,
                f"{value:g}",
                ha="center",
                va="center",
                color="black" if value else "0.6",
            )
        if kind == "kernel" or (kind == "output" and number in (2, 4)):
            ax.add_patch(
                Rectangle(
                    (output - 0.45, y - 0.4), 0.9, 0.8, fill=False, ec="black", lw=2
                )
            )
        if number in sums:
            ax.text(3.65, y, sums[number], ha="left", va="center", fontsize=8)
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylim(-len(rows) + 0.45, 0.5)
    ax.set_xticks(range(signal.size))
    ax.set_yticks([])
    ax.spines[["left"]].set_visible(False)
    ax.set_xlabel("sample index")
    handles = (
        Rectangle((0, 0), 1, 1, fc="#cfe6f7", ec="0.6"),
        Rectangle((0, 0), 1, 1, fc=orange, ec="0.6"),
        Rectangle((0, 0), 1, 1, fc="white", ec="black", lw=2),
    )
    ax.legend(
        handles,
        (
            "kernel weights, under the input samples they multiply",
            "the single 1, the weight on it, and the output it makes",
            "kernel center (middle weight) and output 2, which it computes",
        ),
        loc="lower center",
        bbox_to_anchor=(0.4, 1.0),
        ncol=1,
        fontsize=7.5,
        handlelength=1.2,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.3, right=0.99)
    _style.save(fig, TOPIC, "orientation")


def kernel_gallery() -> None:
    """Draw the rdf.kernels factories as images and as radial profiles."""
    radius = 7  # Common canvas half-width in pixels (arbitrary).
    # Rotation as in the page snippet: column p is the axis of sigma[p] in (y, x)
    # order, so sigma[1] (the long axis) turns counterclockwise from the x axis.
    angle = np.deg2rad(30.0)  # Arbitrary.
    rotation = np.array(
        [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    )
    # Each entry: factory name, the arguments shown in the title, the other
    # arguments, an extra title line, and the bottom panel ("flat", "smooth",
    # or None for no profile).
    plain = {"ndim": 2, "normalize": False}
    subpixels = {"oversample": 5, **plain}
    kernels = (
        ("box", {"size": 7}, plain, "", None),
        ("tophat", {"radius": 3}, subpixels, "", "flat"),
        ("ring", {"radius_in": 1.5, "radius_out": 3}, subpixels, "", "flat"),
        ("gaussian", {"sigma": 1.5}, plain, "", "smooth"),
        ("moffat", {"alpha": 2, "beta": 2.5, "radius": radius}, plain, "", "smooth"),
        ("student_t", {"scale": 1.5, "df": 1, "radius": radius}, plain, "", "smooth"),
        (
            "gaussian",
            {"sigma": (1, 3), "radius": radius},
            {"rotation": rotation, "normalize": False},
            "\nturned 30°\ncounterclockwise",
            None,
        ),
    )
    fig = plt.figure(figsize=(_style.WIDTH, 3.9))
    grid = fig.add_gridspec(2, 7, height_ratios=(1, 1.5), hspace=0.95, wspace=0.12)
    flat = fig.add_subplot(grid[1, :3])
    smooth = fig.add_subplot(grid[1, 4:])
    colors = iter([_style.COLORS[key] for key in ("blue", "red")])
    smooth_colors = iter([_style.COLORS[key] for key in ("blue", "red", "green")])
    markers = iter(("o", "s", "^"))
    for column, (name, shown, other, note, family) in enumerate(kernels):
        weights = getattr(rdf.kernels, name)(**shown, **other)
        canvas = np.zeros((2 * radius + 1, 2 * radius + 1))
        half = (np.array(weights.shape) - 1) // 2
        canvas[
            radius - half[0] : radius + half[0] + 1,
            radius - half[1] : radius + half[1] + 1,
        ] = weights
        ax = fig.add_subplot(grid[0, column])
        ax.imshow(canvas, cmap="magma", vmin=0, vmax=canvas.max())
        ax.set_xticks([])
        ax.set_yticks([])
        arguments = "\n".join(f"{key}={value}" for key, value in shown.items())
        ax.set_title(f"{name}\n{arguments}{note}", fontsize=7.5)
        if family is None:
            continue
        dy, dx = np.indices(weights.shape) - half[:, None, None]
        distance = np.hypot(dy, dx).ravel()
        if family == "flat":
            first = name == "tophat"
            flat.plot(
                distance,
                weights.ravel(),
                "o" if first else ".",
                mfc="none" if first else None,
                color=next(colors),
                ms=7 if first else 5,
                label=name,
            )
        else:
            smooth.plot(
                distance,
                weights.ravel(),
                next(markers),
                color=next(smooth_colors),
                ms=3,
                label=name,
            )
    fig.text(
        0.5,
        0.555,
        "Each image: 15 x 15 pixels (smaller kernels padded with 0), brightness ="
        " weight, scaled to its own maximum.\nBelow: one dot per pixel of the five"
        " round kernels.",
        ha="center",
        va="center",
        fontsize=7.5,
    )
    notes = (
        (1.5, "ring\nradius_in", -0.08, "right"),
        (3.0, "tophat radius,\nring radius_out", 0.08, "left"),
    )
    for edge, note, shift, side in notes:
        flat.axvline(edge, color="0.5", ls=":", lw=1)
        flat.text(edge + shift, 1.37, note, fontsize=7, va="top", ha=side, color="0.35")
    flat.set_title("tophat, ring: fraction of pixel inside", fontsize=8.5)
    flat.set_ylim(-0.05, 1.4)
    flat.set_xlim(-0.2, 6.2)
    flat.set_ylabel("weight (normalize=False)")
    flat.legend(loc="center right")
    smooth.set_title("moffat, student_t fall slowly", fontsize=8.5)
    smooth.set_yscale("log")
    smooth.set_ylim(1e-5, 3)  # The lowest decade holds the legend.
    smooth.set_ylabel("weight (log scale)")
    smooth.legend(loc="lower left")
    for ax in (flat, smooth):
        ax.set_xlabel("distance from center (pixel)")
    _style.save(fig, TOPIC, "kernels")


def missing_image() -> None:
    """Compare convolve and nanconvolve across the test image's bad column."""
    data = _style.demo_image().data
    weights = rdf.kernels.gaussian(sigma=1.5, ndim=2)
    retained = rdf.convolve(np.isfinite(data).astype(np.float64), weights=weights)
    panels = (
        ("data\n(red: NaN)", data),
        ("convolve\n(red: NaN)", rdf.convolve(data, weights=weights)),
        ("nanconvolve\n", rdf.nanconvolve(data, weights=weights)),
    )
    fig = plt.figure(figsize=(_style.WIDTH, 2.3))
    grid = fig.add_gridspec(1, 4, width_ratios=(1, 1, 1, 1.45), wspace=0.08)
    limits = None
    row = 30  # Image row of the profile, inside the bad column's extent.
    for column, (title, values) in enumerate(panels):
        ax = fig.add_subplot(grid[0, column])
        drawn = _style.show(ax, values[COLUMN], title, limits=limits)
        limits = drawn.get_clim()
        ax.axhline(row - COLUMN[0].start, color=_style.COLORS["sky"], lw=0.8, ls="--")
        ax.title.set_fontsize(9)
        if column == 0:
            ax.annotate(
                "NaN pixel",
                xy=(13, 43),
                xytext=(27, 45),
                color="white",
                fontsize=7,
                va="center",
                arrowprops={"arrowstyle": "->", "color": "white", "shrinkB": 3},
            )
    profile = fig.add_subplot(grid[0, 3])
    x = np.arange(COLUMN[1].start, COLUMN[1].stop)
    profile.plot(x, retained[row, COLUMN[1]], color=_style.COLORS["green"])
    profile.axvline(70, color=_style.COLORS["red"], lw=0.8)
    profile.text(
        68, 0.72, "bad column", color=_style.COLORS["red"], fontsize=8, ha="right"
    )
    lowest = retained[row, 70]
    profile.text(71.5, lowest, f"{lowest:.2f}", fontsize=8, va="center")
    profile.set_ylim(0.7, 1.03)
    profile.set_xlabel("x (pixel)")
    profile.set_title("W: weight on retained pixels", fontsize=9)
    profile.yaxis.set_label_position("right")
    profile.yaxis.tick_right()
    profile.spines[["left"]].set_visible(False)
    profile.spines[["right"]].set_visible(True)
    profile.set_ylabel(f"W along row {row} (dashed)")
    _style.save(fig, TOPIC, "missing_image")


def gaussian_edges() -> None:
    """Apply Gaussian derivatives and the edge operators to the test image."""
    data = _style.demo_image().data
    panels = (
        ("data\n", data, False),
        (
            f"gaussian_filter\nsigma={SIGMA:g}",
            rdf.gaussian_filter(data, sigma=SIGMA),
            False,
        ),
        (
            "gaussian_filter\norder=(0, 1): d/dx",
            rdf.gaussian_filter(data, sigma=SIGMA, order=(0, 1)),
            True,
        ),
        (
            f"gaussian_laplace\nsigma={SIGMA:g}",
            rdf.gaussian_laplace(data, sigma=SIGMA),
            True,
        ),
        ("gaussian_gradient_\nmagnitude", None, False),
        ("sobel(axis=-1)\nd/dx", rdf.sobel(data, axis=-1), True),
        ("prewitt(axis=-1)\nd/dx", rdf.prewitt(data, axis=-1), True),
        ("laplace\n", rdf.laplace(data), True),
    )
    magnitude = rdf.gaussian_gradient_magnitude(data, sigma=SIGMA)
    fig, axes = plt.subplots(
        2, 4, figsize=(_style.WIDTH, 3.4), gridspec_kw={"hspace": 0.45}
    )
    limits = None
    for ax, (title, values, signed) in zip(axes.flat, panels, strict=True):
        if values is None:
            crop = magnitude[CLEAN]
            _style.show(
                ax, crop, title, cmap="magma", limits=(0, signed_limits(crop)[1])
            )
        elif signed:
            crop = values[CLEAN]
            _style.show(ax, crop, title, cmap="RdBu_r", limits=signed_limits(crop))
        else:
            drawn = _style.show(ax, values[CLEAN], title, limits=limits)
            limits = drawn.get_clim()
        ax.title.set_fontsize(8)
    axes[1, 1].annotate(
        "cosmic ray",
        xy=(32, 14),
        xytext=(44, 3),
        fontsize=7,
        ha="center",
        color="0.3",
        arrowprops={"arrowstyle": "->", "color": "0.3", "shrinkB": 4},
    )
    fig.text(
        0.5,
        0.06,
        "Red-white-blue maps: red > 0, white = 0, blue < 0 (range symmetric about 0)."
        "\ngaussian_gradient_magnitude: bright = steep change.",
        ha="center",
        va="top",
        fontsize=7.5,
    )
    _style.save(fig, TOPIC, "gaussian_edges")


def savgol_fit() -> None:
    """Draw the local polynomial fit of one window, complete and over the gap."""
    signal = _style.demo_signal()
    half = WINDOW // 2
    fit = {"window_length": WINDOW, "polyorder": DEGREE}
    plain = rdf.savgol_filter(signal.data, **fit)
    omit = rdf.nansavgol_filter(signal.data, **fit)
    slope_plain = rdf.savgol_filter(signal.data, deriv=1, **fit)
    slope_omit = rdf.nansavgol_filter(signal.data, deriv=1, **fit)
    cases = (
        ("savgol_filter, window with no NaN", 60, plain, slope_plain),
        ("nansavgol_filter, window over the NaN gap", 123, omit, slope_omit),
    )
    fig, axes = plt.subplots(1, 2, figsize=(_style.WIDTH, 2.6), sharey=False)
    for ax, (title, center, value, slope) in zip(axes, cases, strict=True):
        window = slice(center - half, center + half + 1)
        index = np.arange(window.start, window.stop)
        segment = signal.data[window]
        logger.info(
            "output %d: window %d-%d, %d retained samples, value %.3f, slope %.4f",
            center,
            window.start,
            window.stop - 1,
            np.isfinite(segment).sum(),
            value[center],
            slope[center],
        )
        # On exactly WINDOW samples with mode="interp", every output uses the
        # same window, so the outputs trace one polynomial at every position.
        curve = rdf.nansavgol_filter(segment, **fit)
        if not np.isclose(curve[half], value[center]):
            raise RuntimeError("polynomial trace does not match the filter output")
        context = slice(center - half - 6, center + half + 7)
        ax.plot(
            np.arange(context.start, context.stop),
            signal.data[context],
            ".",
            color="0.8",
            ms=4,
            label="samples outside the window",
        )
        ax.axvspan(
            window.start - 0.5,
            window.stop - 0.5,
            color="0.93",
            zorder=0,
            label=f"window of the output ({WINDOW} samples)",
        )
        missing = index[np.isnan(segment)]
        if missing.size:
            ax.axvspan(
                missing[0] - 0.5,
                missing[-1] + 0.5,
                color=_style.COLORS["red"],
                alpha=0.15,
            )
        ax.plot(
            index,
            segment,
            "o",
            color=_style.COLORS["data"],
            ms=4,
            label="samples in the window",
        )
        ax.plot(
            index,
            curve,
            color=_style.COLORS["blue"],
            label=f"least-squares polynomial (degree {DEGREE})",
        )
        tangent = value[center] + slope[center] * (index - center)
        ax.plot(
            index,
            tangent,
            "--",
            color=_style.COLORS["orange"],
            label="slope at t = 0 (deriv=1 output)",
        )
        ax.plot(
            center,
            value[center],
            "o",
            color="black",
            ms=6,
            label="output = polynomial at t = 0",
        )
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("sample index")
        offset = ax.secondary_xaxis(
            "top",
            functions=(
                lambda i, center=center: i - center,
                lambda t, center=center: t + center,
            ),
        )
        offset.set_xticks((-7, 0, 7))
        offset.set_xlabel("offset t (samples)", fontsize=8)
        low = np.nanmin(signal.data[context]) - 0.2
        high = np.nanmax(signal.data[context]) + 0.35
        ax.set_ylim(low, high)
    axes[0].set_ylabel("value")
    handles, labels = axes[0].get_legend_handles_labels()
    order = (1, 2, 0, 3, 5, 4)  # window, inside, outside, fit, output, slope.
    fig.legend(
        [handles[k] for k in order],
        [labels[k] for k in order],
        loc="lower center",
        ncol=3,
        fontsize=7.5,
        bbox_to_anchor=(0.5, -0.25),
    )
    axes[1].text(
        122.5,
        axes[1].get_ylim()[1] - 0.05,
        "NaN",
        color=_style.COLORS["red"],
        ha="center",
        va="top",
    )
    _style.save(fig, TOPIC, "savgol_fit")


def cell_grid(ax: plt.Axes, shape: tuple[int, int], labelsize: float = 7) -> None:
    """Draw cell borders and integer index ticks for a small array diagram.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes that already shows an array of `shape` with ``imshow``.
    shape : tuple of int
        Array shape ``(rows, columns)``.
    labelsize : float
        Font size of the index tick labels.
    """
    ax.set_xticks(range(shape[1]))
    ax.set_yticks(range(shape[0]))
    ax.set_xticks(np.arange(shape[1] - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(shape[0] - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="0.75", lw=0.5)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(labelsize=labelsize)


def summed_area() -> None:
    """Draw a summed-area table and the 4 entries that give one window sum."""
    rng = np.random.default_rng(_style.SEED)
    values = rng.integers(0, 10, size=(5, 6)).astype(np.float64)
    table = np.zeros((6, 7))
    table[1:, 1:] = values.cumsum(axis=0).cumsum(axis=1)
    y0, y1, x0, x1 = 1, 4, 2, 5  # Window rows 1-3 and columns 2-4 (half-open).
    corners = ((y1, x1, "+"), (y0, x1, "-"), (y1, x0, "-"), (y0, x0, "+"))
    window_sum = table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]
    sizes = np.full(values.shape, 3, dtype=np.int64)
    mean = rdf.variable_mean_filter(values, size=sizes)[2, 3]
    if window_sum != values[y0:y1, x0:x1].sum() or window_sum / 9 != mean:
        raise RuntimeError("corner arithmetic does not match variable_mean_filter")
    for y, x, _ in corners:
        if table[y, x] != values[:y, :x].sum():
            raise RuntimeError("table entry is not the sum below and left of it")
    logger.info(
        "window sum %g = %g - %g - %g + %g, mean %g",
        window_sum,
        *(table[y, x] for y, x, _ in corners),
        mean,
    )
    shade = {"+": _style.COLORS["blue"], "-": _style.COLORS["red"]}
    orange = _style.COLORS["orange"]

    fig = plt.figure(figsize=(_style.WIDTH, 3.4))
    grid = fig.add_gridspec(2, 4, height_ratios=(1.45, 1), hspace=0.55, wspace=0.3)
    ax = fig.add_subplot(grid[0, :2])
    ax.imshow(np.zeros_like(values), cmap="Greys", vmin=0, vmax=1)
    for (row, column), value in np.ndenumerate(values):
        ax.text(column, row, f"{value:g}", ha="center", va="center", fontsize=8)
    ax.add_patch(
        Rectangle(
            (x0 - 0.5, y0 - 0.5),
            x1 - x0,
            y1 - y0,
            fill=False,
            lw=2,
            edgecolor=orange,
            zorder=3,
        )
    )
    cell_grid(ax, values.shape)
    ax.set_title(f"input: orange window sums to {window_sum:g}", fontsize=8.5)
    ax.set_xlabel("x index", fontsize=8)
    ax.set_ylabel("y index", fontsize=8)

    ax = fig.add_subplot(grid[0, 2:])
    ax.imshow(np.zeros_like(table), cmap="Greys", vmin=0, vmax=1)
    for y, x, sign in corners:
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, color=shade[sign], alpha=0.3))
    for (row, column), entry in np.ndenumerate(table):
        ax.text(column, row, f"{entry:g}", ha="center", va="center", fontsize=6.5)
    cell_grid(ax, table.shape)
    ax.set_title(
        "table Q: each entry = sum of the inputs\nin all lower rows and left columns",
        fontsize=8.5,
    )
    ax.set_xlabel("x index", fontsize=8)

    for number, (y, x, sign) in enumerate(corners):
        ax = fig.add_subplot(grid[1, number])
        block = np.zeros(values.shape)
        block[:y, :x] = 1.0
        ax.imshow(block, cmap="Greys", vmin=0, vmax=8)
        ax.add_patch(Rectangle((-0.5, -0.5), x, y, color=shade[sign], alpha=0.3, lw=0))
        ax.add_patch(
            Rectangle(
                (x0 - 0.5, y0 - 0.5),
                x1 - x0,
                y1 - y0,
                fill=False,
                lw=1.5,
                edgecolor=orange,
                zorder=3,
            )
        )
        for (row, column), value in np.ndenumerate(values):
            ax.text(column, row, f"{value:g}", ha="center", va="center", fontsize=6)
        cell_grid(ax, values.shape, labelsize=6)
        symbol = "+" if sign == "+" else "−"
        ax.set_title(
            f"{symbol} Q[{y}, {x}] = {table[y, x]:g}",
            fontsize=8.5,
            color=shade[sign],
        )
    fig.text(
        0.5,
        -0.02,
        f"window sum = {table[y1, x1]:g} − {table[y0, x1]:g} − "
        f"{table[y1, x0]:g} + {table[y0, x0]:g} = {window_sum:g}"
        " (each shaded block is the sum that one Q entry holds)",
        ha="center",
        fontsize=8,
    )
    _style.save(fig, TOPIC, "summed_area")


def variable_mean() -> None:
    """Average the test image over a window whose size grows with radius."""
    image = _style.demo_image().data
    y, x = np.indices(image.shape)
    rho = np.hypot(x - 64.0, y - 64.0)
    radius = np.floor(0.08 * rho).astype(np.int64)  # Arbitrary scale law.
    smooth = rdf.nanvariable_mean_filter(image, radius=radius, mode="nearest")
    fig = plt.figure(figsize=(_style.WIDTH, 2.5))
    grid = fig.add_gridspec(1, 3, wspace=0.25)
    ax = fig.add_subplot(grid[0, 0])
    limits = _style.show(ax, image, "data (red: NaN)").get_clim()
    ax.title.set_fontsize(9)
    ax.annotate(
        "NaN column",
        xy=(70, 104),
        xytext=(44, 118),
        color="white",
        fontsize=7,
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "white", "shrinkB": 2},
    )
    ax = fig.add_subplot(grid[0, 1])
    levels = np.arange(radius.max() + 2) - 0.5
    drawn = ax.imshow(radius, cmap="viridis", vmin=levels[0], vmax=levels[-1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("radius r of each pixel's\nwindow (2r + 1 pixels wide)", fontsize=9)
    bar = fig.colorbar(drawn, ax=ax, fraction=0.046, pad=0.03, ticks=range(0, 8, 2))
    bar.set_label("r (pixel)", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(grid[0, 2])
    _style.show(ax, smooth, "nanvariable_mean_filter\n(red: NaN)", limits=limits)
    ax.title.set_fontsize(9)
    ax.annotate(
        "NaN where r = 0",
        xy=(70, 74),
        xytext=(84, 118),
        color="white",
        fontsize=7,
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "white", "shrinkB": 2},
    )
    _style.save(fig, TOPIC, "variable_mean")


def main() -> None:
    """Write every figure for the linear-filter page."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    overview()
    orientation()
    kernel_gallery()
    missing_image()
    gaussian_edges()
    savgol_fit()
    summed_area()
    variable_mean()


if __name__ == "__main__":
    main()
