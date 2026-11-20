"""Figures for the tutorial page "Repairing bad pixels".

Run from the worktree root: ``.venv/bin/python docs/figures/fixpix.py``.
The script writes PNG files to ``docs/quarto/images/fixpix/``. Every repaired value
in the figures comes from an ``reducers.fixpix`` call.
"""

from __future__ import annotations

import logging

import _style
import matplotlib.pyplot as plt
import numpy as np
import reducers.ndfilters as ndf
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from reducers.interpolate import fixpix

TOPIC = "fixpix"
logger = logging.getLogger(__name__)

# Crop of the test image that holds part of the bad column and four
# isolated defects (rows, columns).
CROP = (slice(26, 74), slice(46, 94))
COLUMN = 70  # x index of the test image's NaN bad column (rows 20-109).
GAUSS_SIGMA = 1.5  # Gaussian kernel width for mean repair (arbitrary).
# Column rows near the star at y = 52, excluded from the root-mean-square error
# (an arbitrary cut read from the noise-free profile).
NEAR_STAR = (44, 61)
FILL = {
    "bad": "#F6D7A7",  # Light orange: masked input pixel.
    "fixed": "#BFE1F5",  # Light sky blue: pixel written by fixpix.
    "good": "white",
}
NAN_COLOR = _style.COLORS["red"]  # NaN values print as bold red text.
# Legend wording shared by the cell diagrams.
LEGEND = {
    "good": "unmasked sample",
    "bad": "masked in the input",
    "fixed": "written by fixpix",
    "nan": "NaN value",
}


def legend_below(fig: plt.Figure, keys: list[str], extra: list, ncol: int) -> None:
    """Add a legend for the cell colors just below the lowest axes.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Target figure.
    keys : list of str
        Keys of `LEGEND` to show, in order.
    extra : list
        Further legend handles (with labels) appended after the cell colors.
    ncol : int
        Number of legend columns.
    """
    handles = []
    for key in keys:
        if key == "nan":
            handles.append(
                Line2D(
                    [],
                    [],
                    ls="none",
                    marker=r"$\mathbf{nan}$",
                    markersize=16,
                    markeredgewidth=0,
                    color=NAN_COLOR,
                    label=LEGEND[key],
                )
            )
        else:
            handles.append(
                Patch(facecolor=FILL[key], edgecolor="0.6", label=LEGEND[key])
            )
    fig.canvas.draw()
    to_figure = fig.transFigure.inverted()
    bottom = min(ax.get_tightbbox().transformed(to_figure).y0 for ax in fig.axes)
    fig.legend(
        handles=handles + extra,
        loc="upper center",
        bbox_to_anchor=(0.5, bottom - 0.01),
        ncol=ncol,
        fontsize=7.5,
        handlelength=1.6,
        columnspacing=1.4,
    )


def draw_cells(
    ax: plt.Axes,
    values: np.ndarray,
    fill: np.ndarray,
    bold: np.ndarray | None = None,
    fontsize: float = 8,
) -> None:
    """Draw a 2-D grid of numbered cells with row 0 at the bottom.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    values : numpy.ndarray
        2-D array of the numbers to print. NaN prints as a red ``nan``.
    fill : numpy.ndarray
        2-D array of cell face colors (strings), same shape as `values`.
    bold : numpy.ndarray or None
        Boolean array. `True` cells get a thick black outline.
    fontsize : float
        Font size of the numbers.
    """
    ny, nx = values.shape
    for y in range(ny):
        for x in range(nx):
            value = values[y, x]
            ax.add_patch(
                Rectangle(
                    (x - 0.5, y - 0.5), 1, 1, facecolor=fill[y, x], edgecolor="0.6"
                )
            )
            if np.isnan(value):
                text, color, weight = "nan", NAN_COLOR, "bold"
            else:
                text, color, weight = f"{value:.3g}", "black", "normal"
            ax.text(
                x,
                y,
                text,
                ha="center",
                va="center",
                fontsize=fontsize,
                color=color,
                weight=weight,
            )
            if bold is not None and bold[y, x]:
                ax.add_patch(
                    Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, lw=1.8, zorder=4)
                )
    ax.set_xlim(-0.6, nx - 0.4)
    ax.set_ylim(-0.6, ny - 0.4)
    ax.set_aspect("equal")
    ax.set_xticks(range(nx))
    ax.set_yticks(range(ny))
    ax.tick_params(length=0, labelsize=7)
    ax.spines[["left", "bottom"]].set_visible(False)


def overview() -> None:
    """Show the test image, its mask, three repairs, and their errors."""
    image = _style.demo_image()
    kernel = ndf.kernels.gaussian(GAUSS_SIGMA, ndim=2)
    logger.info("Gaussian kernel shape %s", kernel.shape)
    # (panel title, legend label, line color, repaired image)
    repairs = (
        (
            "linear repair",
            "linear",
            _style.COLORS["orange"],
            fixpix(image.data, image.mask),
        ),
        (
            "median repair",
            "median, size=3",
            _style.COLORS["blue"],
            fixpix(image.data, image.mask, method="median"),
        ),
        (
            "mean repair\n(Gaussian)",
            f"mean, kernel=gaussian(sigma={GAUSS_SIGMA:g})",
            _style.COLORS["green"],
            fixpix(image.data, image.mask, kernel=kernel),
        ),
    )
    column = np.zeros(image.mask.shape, dtype=bool)
    column[20:110, COLUMN] = True
    others = image.mask & ~column
    away = column.copy()
    away[NEAR_STAR[0] : NEAR_STAR[1], COLUMN] = False
    for _, label, _, repaired in repairs:
        error = repaired - image.noise_free
        logger.info(
            "%s: root-mean-square error %.2f on the column (%d px), %.2f on its"
            " %d px away from the star, %.2f on the other %d defects",
            label,
            np.sqrt(np.mean(error[column] ** 2)),
            column.sum(),
            np.sqrt(np.mean(error[away] ** 2)),
            away.sum(),
            np.sqrt(np.mean(error[others] ** 2)),
            others.sum(),
        )
    # The star whose light reaches the column: the brightest noise-free star
    # pixel within 8 pixels of the column, in the rows of the gray band.
    stars = image.noise_free - image.background
    box = stars[NEAR_STAR[0] : NEAR_STAR[1], COLUMN - 8 : COLUMN + 9]
    dy, dx = np.unravel_index(np.argmax(box), box.shape)
    star = (NEAR_STAR[0] + int(dy), COLUMN - 8 + int(dx))
    logger.info("star near the column at (y, x) = %s", star)

    fig = plt.figure(figsize=(_style.WIDTH, 3.9))
    grid = fig.add_gridspec(2, 5, height_ratios=(1.0, 1.0), hspace=0.45)
    image_axes = [fig.add_subplot(grid[0, index]) for index in range(5)]
    drawn = _style.show(image_axes[0], image.data[CROP], "input\n(red = NaN)")
    for ax, (title, _, _, repaired) in zip(image_axes[2:], repairs, strict=True):
        _style.show(ax, repaired[CROP], title, limits=drawn.get_clim())
    image_axes[1].imshow(image.mask[CROP], cmap=ListedColormap(["white", "black"]))
    image_axes[1].set_xticks([])
    image_axes[1].set_yticks([])
    image_axes[1].set_title("mask\n(black = bad)")
    for ax in image_axes:
        ax.title.set_fontsize(8.5)
    # Image coordinates on the input panel tie it to the error plot below.
    first = image_axes[0]
    rows = range(CROP[0].start, CROP[0].stop)
    marks = [y for y in rows if y % 20 == 10]
    first.set_yticks([y - CROP[0].start for y in marks], [str(y) for y in marks])
    first.set_xticks([COLUMN - CROP[1].start], [str(COLUMN)])
    first.tick_params(labelsize=7, length=2, pad=1)
    first.set_ylabel("y (pixel)", fontsize=7.5, labelpad=1)
    first.set_xlabel("x (pixel)", fontsize=7.5, labelpad=1)
    first.add_patch(
        Circle(
            (star[1] - CROP[1].start, star[0] - CROP[0].start),
            4.0,
            fill=False,
            edgecolor=_style.COLORS["sky"],
            lw=1.2,
        )
    )

    ax = fig.add_subplot(grid[1, :])
    rows = np.arange(20, 110)
    for _, label, color, repaired in repairs:
        error = repaired - image.noise_free
        rms = np.sqrt(
            np.mean(error[away] ** 2)
        )  # Rows away from the star, as in the text.
        ax.plot(rows, error[rows, COLUMN], color=color, label=f"{label}: {rms:.2f}")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axvspan(NEAR_STAR[0] - 0.5, NEAR_STAR[1] - 0.5, color="0.9", zorder=0)
    ax.text(
        NEAR_STAR[1] + 0.5,
        8.5,
        f"gray band: rows near the star at y = {star[0]}, x = {star[1]}\n"
        "(circled above), whose light reaches the column",
        va="top",
        fontsize=7.5,
    )
    ax.set_xlim(rows[0] - 0.5, rows[-1] + 0.5)
    ax.set_ylim(-10.0, 9.0)
    ax.set_xlabel(f"y (pixel) along the bad column x = {COLUMN}")
    ax.set_ylabel("repaired − noise-free")
    ax.legend(
        loc="lower center",
        ncol=3,
        framealpha=1,
        fontsize=7.5,
        title=f"Root-mean-square error over the {away.sum()} rows outside the gray band"
        " (lower is better)",
        title_fontsize=7.5,
    )
    ax.set_title(
        f"Error of each repair along the bad column (noise σ = {image.sigma:g}"
        " per pixel)",
        fontsize=9,
    )
    _style.save(fig, TOPIC, "overview")


def linear_runs() -> None:
    """Draw 1-D linear repair of four runs of masked samples."""
    cases = (
        (
            "run in the middle\n(unmasked sample at each end)",
            [0, 2, 99, 99, 99, 10, 12, 14],
            [2, 3, 4],
        ),
        (
            "run at the edge\n(unmasked sample at one end)",
            [99, 99, 5, 6, 7, 8, 9, 10],
            [0, 1],
        ),
        (
            "whole row masked\n(no unmasked sample)",
            [3, 1, 4, 1, 5, 9, 2, 6],
            list(range(8)),
        ),
        ("unmasked NaN\nat one end", [0, 2, 99, 99, np.nan, 10, 12, 14], [2, 3]),
    )
    size = len(cases[0][1])
    gap = 2.4  # Horizontal space between the input and output rows (cells).
    pitch = 1.45  # Vertical distance between rows, with room for labels below.
    label_y = -0.62  # Offset of the labels below a row of cells.
    fig, ax = plt.subplots(figsize=(_style.WIDTH, 3.5))
    for line, (label, row, masked) in enumerate(cases):
        values = np.asarray(row, dtype=np.float64)
        mask = np.zeros(size, dtype=bool)
        mask[masked] = True
        repaired = fixpix(values, mask)
        # Run ends: unmasked samples right next to a masked sample.
        near = np.zeros(size, dtype=bool)
        near[:-1] |= mask[1:]
        near[1:] |= mask[:-1]
        ends = near & ~mask
        y = -line * pitch
        for shift, data in ((0.0, values), (size + gap, repaired)):
            for x, value in enumerate(data):
                written = shift > 0 and not value == values[x]
                if not mask[x]:
                    face = FILL["good"]
                else:
                    face = FILL["fixed"] if written else FILL["bad"]
                ax.add_patch(
                    Rectangle(
                        (x + shift - 0.5, y - 0.38),
                        1,
                        0.76,
                        facecolor=face,
                        edgecolor="0.6",
                    )
                )
                if np.isnan(value):
                    text, color, weight, points = "nan", NAN_COLOR, "bold", 8
                else:
                    text, color, weight, points = f"{value:g}", "black", "normal", 9
                ax.text(
                    x + shift,
                    y,
                    text,
                    ha="center",
                    va="center",
                    color=color,
                    weight=weight,
                    fontsize=points,
                )
                if shift == 0.0 and ends[x]:
                    ax.add_patch(
                        Rectangle(
                            (x - 0.5, y - 0.38), 1, 0.76, fill=False, lw=1.8, zorder=4
                        )
                    )
        ax.annotate(
            "",
            xy=(size + gap - 0.7, y),
            xytext=(size - 0.3, y),
            arrowprops={"arrowstyle": "->", "color": "0.3"},
        )
        ax.text(-0.9, y, label, ha="right", va="center")
        run = np.flatnonzero(mask)
        if line == 0:
            # Worked example: label a, k, and b under the input row, and the
            # step under the output row, from the values reducers used.
            low, high = run[0] - 1, run[-1] + 1
            a, b = values[low], values[high]
            step = (b - a) / (run.size + 1)
            k = np.arange(1, run.size + 1)
            assert np.array_equal(repaired[run], a + step * k)
            small = {"ha": "center", "va": "center", "fontsize": 7.5}
            ax.text(low, y + label_y, "a", style="italic", **small)
            ax.text(high, y + label_y, "b", style="italic", **small)
            for x, number in zip(run, k, strict=True):
                ax.text(x, y + label_y, f"k={number}", **small)
            ax.text(
                size + gap + run.mean(),
                y + label_y,
                f"step = ({b:g} − {a:g}) / ({run.size} + 1) = {step:g}",
                **small,
            )
        if line == 1:
            end = int(np.flatnonzero(ends)[0])
            assert np.all(repaired[run] == values[end])
            ax.text(
                end,
                y + label_y,
                "a = b",
                style="italic",
                ha="center",
                va="center",
                fontsize=7.5,
            )
    for shift, title in ((0.0, "input"), (size + gap, "fixpix(input, mask=mask)")):
        for x in range(size):
            ax.text(x + shift, 0.6, str(x), ha="center", fontsize=7, color="0.4")
        ax.text(shift + (size - 1) / 2, 1.05, title, ha="center")
    ax.text(-0.9, 0.6, "sample index", ha="right", fontsize=7, color="0.4")
    ax.set_xlim(-0.6, 2 * size + gap - 0.4)
    ax.set_ylim(-(len(cases) - 1) * pitch - 0.5, 1.4)
    ax.axis("off")
    end_handle = Patch(
        facecolor="white",
        edgecolor="black",
        lw=1.8,
        label="unmasked sample at an end of a run",
    )
    legend_below(fig, ["good", "bad", "fixed", "nan"], [end_handle], ncol=3)
    _style.save(fig, TOPIC, "linear_runs")


def linear_priority() -> None:
    """Draw 2-D shortest-run selection and the effect of ``priority``."""
    rng = np.random.default_rng(_style.SEED)
    values = rng.integers(0, 10, size=(6, 7)).astype(np.float64)
    mask = np.zeros(values.shape, dtype=bool)
    mask[4, 1:4] = True  # Horizontal streak: its shortest run is vertical.
    mask[1:4, 5] = True  # Vertical streak: its shortest run is horizontal.
    mask[1, 2] = True  # Isolated pixel: a tie between the axes.
    mask[2, 0] = True  # Isolated pixel at the left edge: a tie.
    values[mask] = 99.0
    worked = (4, 3)  # Pixel of the worked example in the text.
    cases = (
        ("input", values, None),
        (
            "priority=(1, 0), the default:\nties use x (axis 1)",
            fixpix(values, mask),
            (1, 0),
        ),
        (
            "priority=(0, 1):\nties use y (axis 0)",
            fixpix(values, mask, priority=(0, 1)),
            (0, 1),
        ),
    )
    outline = np.zeros(values.shape, dtype=bool)
    outline[worked] = True
    fig, axes = plt.subplots(1, 3, figsize=(_style.WIDTH, 2.9))
    # Narrow side margins and gaps give larger cells, so the run lines below
    # have room between the printed numbers and the cell edges.
    fig.subplots_adjust(left=0.05, right=0.995, wspace=0.12)
    shift = 0.38  # Distance of a run line from the cell center (cells).
    for ax, (title, data, priority) in zip(axes, cases, strict=True):
        fill = np.full(values.shape, FILL["good"], dtype=object)
        fill[mask] = FILL["bad"] if priority is None else FILL["fixed"]
        draw_cells(ax, data, fill, bold=outline, fontsize=7.5)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("x (pixel)", fontsize=8)
        if priority is None:
            continue
        # Draw the run each masked pixel selects, between the unmasked pixels at
        # its ends. This
        # drawing aid repeats the selection rule: the shorter run wins, and a
        # tie goes to the first axis in `priority`. No run here crosses another.
        for y, x in np.argwhere(mask):
            spans = []
            for axis in (0, 1):
                line = mask[:, x] if axis == 0 else mask[y, :]
                here = y if axis == 0 else x
                low, high = here, here
                while low > 0 and line[low - 1]:
                    low -= 1
                while high < line.size - 1 and line[high + 1]:
                    high += 1
                spans.append((high - low + 1, priority.index(axis), axis, low, high))
            tie = spans[0][0] == spans[1][0]
            _, _, axis, low, high = min(spans)
            length = values.shape[axis]
            ends = [end for end in (low - 1, high + 1) if 0 <= end < length]
            # Check the drawn run against the reducers result at this pixel. An
            # edge run has one unmasked end pixel, used twice, so the step is 0.
            end_values = [values[(end, x) if axis == 0 else (y, end)] for end in ends]
            step = (end_values[-1] - end_values[0]) / (high - low + 2)
            expected = end_values[0] + step * ((y if axis == 0 else x) - low + 1)
            assert np.isclose(data[y, x], expected), (y, x, data[y, x], expected)
            if (y, x) == worked:
                logger.info(
                    "%s: pixel %s runs (length, axis) %s, end values %s -> %g",
                    title.replace("\n", " "),
                    worked,
                    [(span[0], span[2]) for span in spans],
                    end_values,
                    data[y, x],
                )
            # The line runs near the cell edge, clear of the printed numbers.
            path = np.array([min(ends + [low]), max(ends + [high])], dtype=float)
            if axis == 0:
                line_x, line_y = np.array([x, x]) + shift, path
                dots_x, dots_y = np.full(len(ends), x + shift), np.array(ends)
            else:
                line_x, line_y = path, np.array([y, y]) + shift
                dots_x, dots_y = np.array(ends), np.full(len(ends), y + shift)
            color = _style.COLORS["purple"] if tie else "0.15"
            ax.plot(line_x, line_y, color=color, lw=1.4, zorder=3)
            ax.plot(dots_x, dots_y, "o", color=color, ms=3.5, zorder=3)
    axes[0].set_ylabel("y (pixel)", fontsize=8)
    extra = [
        Line2D(
            [],
            [],
            color="0.15",
            lw=1.4,
            marker="o",
            ms=3.5,
            label="shorter run, used (dots: its unmasked ends)",
        ),
        Line2D(
            [],
            [],
            color=_style.COLORS["purple"],
            lw=1.4,
            marker="o",
            ms=3.5,
            label="tie (both runs 1 pixel): priority picks",
        ),
        Patch(
            facecolor="white",
            edgecolor="black",
            lw=1.8,
            label=f"(y, x) = {worked}: example in the text",
        ),
    ]
    legend_below(fig, ["bad", "fixed"], extra, ncol=3)
    _style.save(fig, TOPIC, "linear_priority")


def neighbors() -> None:
    """Show which neighbors median and mean repair use, on a small grid."""
    values = np.array(
        [
            [10, 11, 9, 10, 12, 10],
            [9, 10, 11, 12, 10, 9],
            [11, 12, np.nan, 10, 11, 10],
            [10, 9, 13, 95, 80, 11],
            [12, 10, 11, 10, 40, 10],
            [10, 60, 10, 11, 9, 11],
        ],
        dtype=np.float64,
    )
    mask = np.zeros(values.shape, dtype=bool)
    mask[3, 3:5] = True  # Two-pixel cosmic ray.
    mask[5, 1] = True  # One hot pixel.
    # The value 40 at y=4, x=4 is an unmasked outlier: it stays a valid sample.
    target = (3, 3)
    window = np.zeros(values.shape, dtype=bool)
    window[target[0] - 1 : target[0] + 2, target[1] - 1 : target[1] + 2] = True
    kept = window & ~mask & ~np.isnan(values)
    median = fixpix(values, mask, method="median", size=3)
    mean = fixpix(values, mask, method="mean", size=3)
    # The bold "retained" cells must be exactly the samples reducers used.
    assert np.median(values[kept]) == median[target]
    assert np.isclose(values[kept].mean(), mean[target])
    retained = " ".join(f"{value:g}" for value in np.sort(values[kept]))
    logger.info("target window keeps %d of 9 samples: %s", kept.sum(), retained)
    cases = (
        (f"input: window of (y, x) = {target}\nretained: {retained}", values),
        (
            f"method='median', size=3\n{target} → median {median[target]:.3g}",
            median,
        ),
        (f"method='mean', size=3\n{target} → mean {mean[target]:.3g}", mean),
    )
    fig, axes = plt.subplots(1, 3, figsize=(_style.WIDTH, 2.95))
    for ax, (title, data) in zip(axes, cases, strict=True):
        fill = np.full(values.shape, FILL["good"], dtype=object)
        fill[mask] = FILL["bad"] if data is values else FILL["fixed"]
        draw_cells(ax, data, fill, bold=kept if data is values else None, fontsize=7)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("x (pixel)", fontsize=8)
    axes[0].add_patch(
        Rectangle(
            (target[1] - 1.5, target[0] - 1.5),
            3,
            3,
            fill=False,
            lw=1.5,
            ls="--",
            edgecolor=_style.COLORS["blue"],
            zorder=5,
        )
    )
    axes[0].set_ylabel("y (pixel)", fontsize=8)
    extra = [
        Patch(
            facecolor="white",
            edgecolor=_style.COLORS["blue"],
            lw=1.5,
            ls="--",
            label=f"3 x 3 window of pixel (y, x) = {target}",
        ),
        Patch(
            facecolor="white",
            edgecolor="black",
            lw=1.8,
            label="retained sample: unmasked, not NaN",
        ),
    ]
    legend_below(fig, ["good", "bad", "fixed", "nan"], extra, ncol=3)
    _style.save(fig, TOPIC, "neighbors")


def holes() -> None:
    """Repair a 9 x 9 masked hole: linear fills it, a median window may not."""
    image = _style.demo_image()
    data = image.data.copy()
    mask = image.mask.copy()
    hole = (slice(86, 95), slice(46, 55))  # Synthetic hole on smooth background.
    data[hole] = np.nan
    mask[hole] = True
    crop = (slice(76, 105), slice(36, 65))
    strict = 10  # min_count for the strict median (arbitrary).
    panels = (
        ("input:\n9 x 9 masked hole", data),
        ("method='linear'", fixpix(data, mask)),
        ("method='median',\nsize=5", fixpix(data, mask, method="median", size=5)),
        (
            f"method='median',\nsize=5, min_count={strict}",
            fixpix(data, mask, method="median", size=5, min_count=strict),
        ),
    )
    fig, axes = plt.subplots(1, 4, figsize=(_style.WIDTH, 2.6))
    limits = None
    for ax, (title, values) in zip(axes, panels, strict=True):
        count = int(np.isnan(values[hole]).sum())
        drawn = _style.show(
            ax, values[crop], f"{title}\n{count} NaN pixels", limits=limits
        )
        limits = drawn.get_clim()
        ax.title.set_fontsize(8.5)
        ax.add_patch(
            Rectangle(
                (
                    hole[1].start - crop[1].start - 0.5,
                    hole[0].start - crop[0].start - 0.5,
                ),
                hole[1].stop - hole[1].start,
                hole[0].stop - hole[0].start,
                fill=False,
                ls="--",
                lw=1.2,
                edgecolor=_style.COLORS["orange"],
            )
        )
        logger.info("%s: %d NaN pixels in the hole", title.replace("\n", " "), count)
    extra = [
        Patch(facecolor=_style.COLORS["red"], label="NaN (not repaired)"),
        Line2D(
            [],
            [],
            ls="--",
            color=_style.COLORS["orange"],
            label="edge of the 9 x 9 masked hole",
        ),
    ]
    legend_below(fig, [], extra, ncol=2)
    _style.save(fig, TOPIC, "holes")


def main() -> None:
    """Write every figure for the fixpix page."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    overview()
    linear_runs()
    linear_priority()
    neighbors()
    holes()


if __name__ == "__main__":
    main()
