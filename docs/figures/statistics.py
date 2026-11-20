"""Figures for the tutorial page "Rank and robust statistics".

Run from the worktree root: ``.venv/bin/python docs/figures/statistics.py``.
The script writes PNG files to ``docs/quarto/images/statistics/``. Every filtered
value in the figures comes from an reducers call. Algorithm diagrams draw the
intermediate steps of the native code, and the script asserts that their end
results equal the reducers output. The timing chart copies two tables from
``docs/quarto/performance/filters.qmd``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import _style
import matplotlib.pyplot as plt
import numpy as np
import reducers.ndfilters as ndf
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle

TOPIC = "statistics"
SIZE_1D = 15  # Window length for the 1-D signal, as on the windows page.
NORMAL_QUARTILE = 0.6744897501960817  # Standard normal 75th percentile.
MAD_TO_SIGMA = 1.482602218505602  # Gaussian-consistent MAD scale (1 / quartile).
KEPT_SUM = "#CDE8F8"  # Pale sky blue: boxcar samples that stay in the running sum.


def window_value(
    samples: np.ndarray, function: Callable[..., np.ndarray], **kwargs: object
) -> float:
    """Return a window statistic of exactly `samples`.

    The filter runs with an odd window: ``n`` for odd ``n`` and ``n + 1`` for
    even ``n``. At output index ``n // 2`` the window reads samples
    ``0 .. n - 1`` and, for even ``n``, one sample beyond the end. That sample
    is the NaN `cval` of ``mode="constant"``, so an even `n` needs a filter
    that omits NaN.

    Parameters
    ----------
    samples : numpy.ndarray
        1-D window samples.
    function : callable
        reducers filter that takes ``(array, size=..., mode=..., cval=...)``.
    **kwargs
        Extra filter arguments.

    Returns
    -------
    float
        The filter output at index ``n // 2``.
    """
    size = samples.size + 1 - samples.size % 2
    values = function(samples, size=size, mode="constant", cval=np.nan, **kwargs)
    return float(values[samples.size // 2])


def cell(
    ax: plt.Axes, x: float, y: float, color: str, text: str = "", **kw: object
) -> None:
    """Draw one unit square centered on ``(x, y)`` with optional text.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x, y : float
        Cell center.
    color : str
        Face color.
    text : str
        Label drawn at the center.
    **kw
        Extra `Rectangle` arguments.
    """
    kw.setdefault("edgecolor", "0.6")
    kw.setdefault("lw", 0.6)
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, **kw))
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=8)


def overview() -> None:
    """Filter the test signal with a mean, a median, and a sigma-clipped mean."""
    signal = _style.demo_signal()
    index = np.arange(signal.data.size)
    spikes = (30, 75, 76, 160)
    results = (
        ("nanmean_filter", ndf.nanmean_filter(signal.data, SIZE_1D), "orange"),
        ("nanmedian_filter", ndf.nanmedian_filter(signal.data, SIZE_1D), "blue"),
        (
            "sigma_clipped_filter",
            ndf.sigma_clipped_filter(signal.data, SIZE_1D),
            "green",
        ),
    )
    fig, (ax, low) = plt.subplots(
        2,
        1,
        figsize=(_style.WIDTH, 3.4),
        sharex=True,
        gridspec_kw={"height_ratios": (2.4, 1.3)},
    )
    half = SIZE_1D // 2
    gap = np.flatnonzero(np.isnan(signal.data))
    for axes in (ax, low):
        for spike in (30, 75.5, 160):
            axes.axvspan(
                spike - half - 0.5,
                spike + half + 0.5,
                color="0.9",
                zorder=0,
                label="window holds a spike" if spike == 30 else None,
            )
        axes.axvspan(
            gap[0] - 0.5,
            gap[-1] + 0.5,
            facecolor="none",
            edgecolor="0.7",
            hatch="////",
            lw=0,
            zorder=0,
            label="NaN gap",
        )
    ax.plot(index, signal.data, ".", color=_style.COLORS["data"], ms=3, label="data")
    for label, values, color in results:
        ax.plot(index, values, color=_style.COLORS[color], label=label)
        low.plot(index, values - signal.noise_free, color=_style.COLORS[color])
    ax.plot(spikes, signal.data[list(spikes)], "v", color="black", ms=4, label="spike")
    ax.set_ylim(-1.0, 4.4)
    ax.set_ylabel("value")
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 6, 3, 4, 5, 0, 1]  # data, spike, three filters, band, gap.
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
    )
    ax.set_title(f"Three statistics of the same {SIZE_1D}-sample windows", pad=36)
    low.axhline(0.0, color="black", lw=0.6)
    low.set_ylim(-0.45, 0.6)
    low.set_ylabel("output −\nnoise-free signal")
    low.set_xlabel("sample index")
    low.set_xlim(-1, index[-1] + 1)
    _style.save(fig, TOPIC, "overview")


def means() -> None:
    """Draw the samples read per output by the three mean methods."""
    grid = 7
    center = grid // 2
    window = 5
    half = window // 2
    # One image row for the boxcar step; the sums come from reducers.
    row_values = np.array([3.0, 4.0, 1.0, 3.0, 5.0, 2.0, 6.0])
    boxcar = ndf.mean_filter(row_values, window, method="boxcar")
    old_sum, new_sum = window * boxcar[center], window * boxcar[center + 1]
    leaving, entering = row_values[center - half], row_values[center + half + 1]
    if old_sum - leaving + entering != new_sum:
        raise AssertionError("running sum differs from mean_filter(method='boxcar')")
    fig, axes = plt.subplots(1, 3, figsize=(_style.WIDTH, 2.7))
    titles = (
        'method="direct"\n25 reads per output',
        'method="separable"\n5 + 5 reads per output',
        'method="boxcar"\n2 updates per step',
    )
    for ax, title in zip(axes, titles, strict=True):
        for y in range(grid):
            for x in range(grid):
                cell(ax, x, y, "white")
        ax.set_title(title, fontsize=9)
    for y in range(center - half, center + half + 1):
        for x in range(center - half, center + half + 1):
            cell(axes[0], x, y, _style.COLORS["sky"])
    # The separable mean passes the axes in order: axis 0 (y) first. Pass 1
    # reads input samples (blue column), pass 2 reads pass-1 results (orange
    # row). The center cell is read by both passes.
    for y in range(center - half, center + half + 1):
        cell(axes[1], center, y, _style.COLORS["sky"])
    for x in range(center - half, center + half + 1):
        cell(axes[1], x, center, _style.COLORS["orange"])
    corners = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5]]) + center
    axes[1].add_patch(Polygon(corners, facecolor=_style.COLORS["sky"], lw=0))
    axes[1].text(center + 0.6, center + 1.0, "pass 1:\nmean of 5\nalong y", fontsize=7)
    axes[1].text(
        center - half - 1.45,
        center - half - 0.45,
        "pass 2: mean\nof 5 pass-1\nresults\nalong x",
        fontsize=7,
    )
    row = center
    for x in range(grid):
        color = KEPT_SUM if abs(x - (center + 0.5)) < half else "white"
        if x == center - half:
            color = _style.COLORS["red"]
        if x == center + half + 1:
            color = _style.COLORS["green"]
        cell(axes[2], x, row, color, f"{row_values[x]:g}")
    for left, style in ((center - half, "--"), (center - half + 1, "-")):
        axes[2].add_patch(
            Rectangle((left - 0.5, row - 0.5), window, 1, fill=False, ls=style, lw=1.4)
        )
    axes[2].text(center - half - 0.5, row + 0.7, "old window (dashed)", fontsize=7)
    axes[2].text(center + 0.5, row - 1.1, "new window (solid)", fontsize=7)
    axes[2].text(
        center,
        0.6,
        f"new sum = old sum − leaving + entering\n"
        f"{new_sum:g} = {old_sum:g} − {leaving:g} + {entering:g}",
        ha="center",
        va="center",
        fontsize=7,
    )
    axes[2].text(
        center,
        grid - 1.2,
        "one step along x\n(same along y)",
        ha="center",
        va="center",
        fontsize=7,
    )
    cell(axes[2], center + 1, row, "none", edgecolor="black", lw=1.8)
    for ax in axes[:2]:
        cell(ax, center, center, "none", edgecolor="black", lw=1.8)
    for ax in axes:
        ax.set_xlim(-0.6, grid - 0.4)
        ax.set_ylim(-0.6, grid - 0.4)
        ax.set_aspect("equal")
        ax.axis("off")
    legend = (
        Patch(facecolor="white", edgecolor="black", lw=1.8, label="output pixel"),
        Patch(facecolor=_style.COLORS["sky"], label="input samples read"),
        Patch(facecolor=_style.COLORS["orange"], label="pass-1 results read"),
        Patch(facecolor=_style.COLORS["red"], label="sample leaving"),
        Patch(facecolor=_style.COLORS["green"], label="sample entering"),
        Patch(facecolor=KEPT_SUM, label="already in the running sum"),
    )
    fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=7)
    fig.subplots_adjust(bottom=0.12, top=0.86)
    _style.save(fig, TOPIC, "means")


def padded_line(row: np.ndarray, half: int) -> np.ndarray:
    """Return `row` with `half` reflect-padded samples per side, read from reducers.

    A footprint with one nonzero entry at offset ``d`` makes ``max_filter``
    return the sample at index ``i + d`` after boundary mapping.

    Parameters
    ----------
    row : numpy.ndarray
        1-D input row.
    half : int
        Number of padded samples per side.

    Returns
    -------
    numpy.ndarray
        Array of length ``row.size + 2 * half``.
    """
    out = np.empty(row.size + 2 * half)
    out[half:-half] = row
    for offset in range(1, half + 1):
        footprint = np.zeros(2 * half + 1, dtype=bool)
        footprint[half - offset] = True
        out[half - offset] = ndf.max_filter(row, footprint=footprint)[0]
        footprint = np.zeros(2 * half + 1, dtype=bool)
        footprint[half + offset] = True
        out[-half - 1 + offset] = ndf.max_filter(row, footprint=footprint)[-1]
    return out


def minmax() -> None:
    """Draw the van Herk / Gil-Werman blocks of a running maximum."""
    row = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0])
    window = 5
    half = window // 2
    padded = padded_line(row, half)
    length = padded.size
    prefix = np.empty(length)
    suffix = np.empty(length)
    for position in range(length):
        start = position % window == 0
        prefix[position] = (
            padded[position] if start else max(prefix[position - 1], padded[position])
        )
    for position in range(length - 1, -1, -1):
        end = position == length - 1 or position % window == window - 1
        suffix[position] = (
            padded[position] if end else max(suffix[position + 1], padded[position])
        )
    combined = np.maximum(suffix[: row.size], prefix[window - 1 :])
    output = ndf.max_filter(row, window)
    if not np.array_equal(combined, output):
        raise AssertionError("block maxima differ from ndf.max_filter")

    chosen = 3  # Output index of the highlighted window (padded samples 3-7).
    last = chosen + window - 1
    lines = (
        ("input, padded", padded, 0),
        ("g: max from the block\nstart to this sample", prefix, 0),
        ("h: max from this sample\nto the block end", suffix, 0),
        ("max_filter output,\nunder the window center", output, half),
    )
    fig, ax = plt.subplots(figsize=(_style.WIDTH, 3.4))
    for line, (label, values, shift) in enumerate(lines):
        y = -1.25 * line
        for position, value in enumerate(values):
            x = position + shift
            padding = line == 0 and not half <= position < length - half
            color = "0.85" if padding else "white"
            if line == 0 and chosen <= position <= last:
                color = _style.COLORS["sky"]
            if (line == 1 and position == last) or (line == 2 and position == chosen):
                color = _style.COLORS["orange"]
            if line == 3 and position == chosen:
                color = _style.COLORS["green"]
            cell(ax, x, y, color, f"{value:g}")
        ax.text(-0.9, y, label, ha="right", va="center", fontsize=8)
    index_style = {"ha": "center", "va": "center", "fontsize": 7, "color": "0.35"}
    for position in range(length):
        ax.text(position, 0.8, str(position), **index_style)
    for position in range(row.size):
        ax.text(position + half, -4.55, str(position), **index_style)
    ax.text(-0.9, 0.8, "padded index", ha="right", va="center", fontsize=7)
    ax.text(-0.9, -4.55, "output index", ha="right", va="center", fontsize=7)
    for block, start in enumerate(range(0, length, window), start=1):
        ax.text(start + half, 1.5, f"block {block}", ha="center", fontsize=8)
    for boundary in range(0, length + 1, window):
        ax.plot([boundary - 0.5] * 2, [1.15, -3.1], color="black", lw=1.4)
    for x, y in ((last, -1.25), (chosen, -2.5)):
        ax.add_patch(
            FancyArrowPatch(
                (x, y - 0.45),
                (chosen + half, -3.75 + 0.45),
                arrowstyle="->",
                mutation_scale=9,
                color="0.3",
            )
        )
    ax.text(
        length + 0.2,
        -3.75,
        f"output {chosen} = max(h[{chosen}], g[{last}])\n"
        f"= max({suffix[chosen]:g}, {prefix[last]:g}) = {output[chosen]:g}",
        va="center",
        fontsize=8,
    )
    legend = (
        ("0.85", "padded samples (reflect)"),
        (_style.COLORS["sky"], f"window of output {chosen}"),
        (_style.COLORS["orange"], f"h[{chosen}] and g[{last}], compared"),
        (_style.COLORS["green"], f"output {chosen}"),
    )
    handles = [Patch(facecolor=c, edgecolor="0.6", label=t) for c, t in legend]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    ax.set_xlim(-4.6, length + 4.6)
    ax.set_ylim(-4.9, 2.0)
    ax.axis("off")
    ax.set_title(f"Maximum over each window of m = {window} samples")
    fig.subplots_adjust(bottom=0.1)
    _style.save(fig, TOPIC, "minmax")


def median_histogram() -> None:
    """Draw one step of the histogram median on a 5 x 5 output block."""
    image = _style.demo_image()
    data = image.data[60:65, 30:35].copy()
    window = 5
    half = window // 2
    support_side = data.shape[0] + window - 1
    # Support values through the default reflect mode, read with one-tap footprints.
    support = np.empty((support_side, support_side))
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            footprint = np.zeros((window, window), dtype=bool)
            footprint[half + dy, half + dx] = True
            shifted = ndf.max_filter(data, footprint=footprint)
            support[
                half + dy : half + dy + data.shape[0],
                half + dx : half + dx + data.shape[1],
            ] = shifted
    order = np.lexsort((np.arange(support.size), support.ravel()))
    ranks = np.empty(support.size, dtype=int)
    ranks[order] = np.arange(support.size)
    ranks = ranks.reshape(support.shape)
    histogram_median = ndf.median_filter(data, window, method="histogram")
    if not np.array_equal(histogram_median, ndf.median_filter(data, window)):
        raise AssertionError("histogram and direct medians differ")
    # Output (y, x) inside the block; its window has this top-left support corner.
    before, after = (2, 1), (2, 2)

    fig = plt.figure(figsize=(_style.WIDTH, 3.4))
    grid_ax = fig.add_axes((0.0, 0.15, 0.42, 0.8))
    strip_axes = (
        fig.add_axes((0.47, 0.62, 0.53, 0.2)),
        fig.add_axes((0.47, 0.27, 0.53, 0.2)),
    )
    removed = {(y, before[1]) for y in range(before[0], before[0] + window)}
    added = {(y, after[1] + window - 1) for y in range(after[0], after[0] + window)}
    for y in range(support_side):
        for x in range(support_side):
            inside = half <= y < support_side - half and half <= x < support_side - half
            color = "white"
            if (y, x) in removed:
                color = _style.COLORS["red"]
            if (y, x) in added:
                color = _style.COLORS["green"]
            hatch = None if inside else "////"
            cell(grid_ax, x, y, color, str(ranks[y, x]), hatch=hatch)
    for (top, left), style in ((before, "--"), (after, "-")):
        grid_ax.add_patch(
            Rectangle(
                (left - 0.5, top - 0.5), window, window, fill=False, lw=2.0, ls=style
            )
        )
        cell(
            grid_ax,
            left + half,
            top + half,
            "none",
            edgecolor="black",
            lw=1.4,
            ls=style,
        )
    index_style = {"ha": "center", "va": "center", "fontsize": 7, "color": "0.35"}
    for k in range(data.shape[0]):
        grid_ax.text(k + half, -0.95, str(k), **index_style)
        grid_ax.text(-0.95, k + half, str(k), **index_style)
    grid_ax.text(half - 1.0, -0.95, "x", **index_style)
    grid_ax.text(-0.95, half - 1.0, "y", **index_style)
    path = []
    for y in range(data.shape[0]):
        xs = range(data.shape[1]) if y % 2 == 0 else range(data.shape[1] - 1, -1, -1)
        path.extend((x + half, y + half) for x in xs)
    path = np.array(path, dtype=float)
    path_style = {"color": _style.COLORS["blue"], "lw": 1.0, "alpha": 0.6}
    grid_ax.plot(path[:, 0], path[:, 1] + 0.3, **path_style)
    grid_ax.set_xlim(-1.4, support_side - 0.4)
    grid_ax.set_ylim(support_side - 0.4, -1.4)
    grid_ax.set_aspect("equal")
    grid_ax.axis("off")
    grid_ax.set_title("rank of each of the 81 values (0 = smallest)", fontsize=9)

    def window_ranks(top: int, left: int) -> set[int]:
        """Return the block ranks inside the window whose corner is `(top, left)`."""
        return {int(r) for r in ranks[top : top + window, left : left + window].ravel()}

    sorted_values = support.ravel()[order]
    cleared = {int(ranks[y, x]) for y, x in removed}
    entered = {int(ranks[y, x]) for y, x in added}
    for ax, (top, left), title in zip(
        strip_axes,
        (before, after),
        (
            f"old window, output (y, x) = {before}: 25 bits set",
            f"new window, output {after}: 5 bits cleared, 5 bits set",
        ),
        strict=True,
    ):
        current = window_ranks(top, left)
        for rank in range(support.size):
            color = _style.COLORS["blue"] if rank in current else "white"
            if (top, left) == after and rank in entered:
                color = _style.COLORS["green"]
            ax.add_patch(
                Rectangle((rank, 0), 1, 1, facecolor=color, edgecolor="0.7", lw=0.3)
            )
            if (top, left) == after and rank in cleared:
                ax.plot(rank + 0.5, 0.5, "x", color=_style.COLORS["red"], ms=4, mew=1.2)
        median_rank = sorted(current)[len(current) // 2]
        value = sorted_values[median_rank]
        expected = histogram_median[top, left]
        if value != expected:
            raise AssertionError("bit-histogram median differs from reducers")
        ax.annotate(
            f"13th set bit = median: rank {median_rank}, value {value:.2f}",
            xy=(median_rank + 0.5, 1.0),
            xytext=(median_rank + 0.5, 1.9),
            ha="center",
            fontsize=8,
            arrowprops={"arrowstyle": "->", "lw": 1.0},
        )
        ax.set_xlim(0, support.size)
        ax.set_ylim(0, 2.6)
        ax.set_yticks([])
        ax.set_xticks(range(0, support.size + 1, 10))
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=8, loc="left", pad=2)
    strip_axes[1].set_xlabel("rank (one bit per rank)")
    fig.text(
        0.47,
        0.93,
        "one bit per rank, set while that sample is in the window",
        fontsize=9,
    )
    legend = (
        Patch(
            facecolor="white",
            edgecolor="0.6",
            hatch="////",
            label="border: padded samples (reflect)",
        ),
        Line2D(
            [], [], color="black", lw=2, ls="--", label=f"old window, output {before}"
        ),
        Line2D([], [], color="black", lw=2, label=f"new window, output {after}"),
        Line2D([], [], label="order of the 25 outputs", **path_style),
        Patch(facecolor=_style.COLORS["red"], label="sample leaves the window"),
        Line2D(
            [], [], color=_style.COLORS["red"], marker="x", ls="", label="bit cleared"
        ),
        Patch(facecolor=_style.COLORS["green"], label="sample enters, bit set"),
        Patch(facecolor=_style.COLORS["blue"], label="bit set (sample in window)"),
    )
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=7)
    _style.save(fig, TOPIC, "median_histogram")


def cost() -> None:
    """Plot call time against window side, from the filter benchmark page.

    The page is ``docs/quarto/performance/filters.qmd``.
    """
    # Table "1024×1024, one worker" (float32 columns) of that page.
    # None marks "—": the benchmark skipped the method.
    median_windows = [3, 7, 11, 31, 51, 101, 201]
    medians = {
        'method="histogram"': ([49, 59, 73, 180, 240, 360, 560], "blue"),
        'method="sortnet"': ([7.1, 60, 200, 3000, 12000, None, None], "orange"),
        'method="direct"': ([65, 190, 340, 1900, 5000, 21000, None], "red"),
        "SciPy median_filter": ([81, 500, 1100, 7600, 22000, None, None], "data"),
    }
    # Table "Boxcar means" (float64) of that page. The benchmark script runs
    # these windows on 256 x 256 arrays.
    mean_windows = [15, 31, 63]
    means_ms = {
        'method="direct"': ([16, 91, 540], "red"),
        'method="separable"': ([6.9, 14, 29], "orange"),
        'method="boxcar"': ([3.2, 3.5, 3.6], "blue"),
        "SciPy uniform_filter": ([0.33, 0.39, 0.37], "data"),
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(_style.WIDTH, 2.9))
    for ax, windows, table in (
        (left, median_windows, medians),
        (right, mean_windows, means_ms),
    ):
        for label, (times, color) in table.items():
            pairs = [
                (w, t) for w, t in zip(windows, times, strict=True) if t is not None
            ]
            xs, ys = zip(*pairs, strict=True)
            ax.plot(xs, ys, "o-", color=_style.COLORS[color], ms=4, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(windows, [str(w) for w in windows])
        ax.minorticks_off()
        ax.set_ylabel("time per call (ms, log scale)")
    fig.supxlabel("window length m of an m x m window (log scale)", fontsize=9, y=0.0)
    fig.subplots_adjust(bottom=0.17, wspace=0.35)
    # Each legend sits in a corner without data.
    left.legend(loc="lower right", fontsize=7)
    right.legend(loc="upper left", fontsize=7)
    left.set_ylim(1, 2e5)
    right.set_ylim(0.1, 3e4)
    left.set_title("median, 1024 x 1024 float32, 1 thread", fontsize=9)
    right.set_title("mean, 256 x 256 float64", fontsize=9)
    _style.save(fig, TOPIC, "cost")


def clip_passes(samples: np.ndarray, spread: str) -> list[dict]:
    """Return center, bounds, and rejected samples for every clipping pass.

    Centers come from ``sigma_clipped_filter(..., statistic="median")`` with
    one pass fewer, spreads from ``std_filter`` or ``mad_filter`` on the
    retained samples. The function checks each pass against
    ``sigma_clipped_filter(..., maxiters=k)``.

    Parameters
    ----------
    samples : numpy.ndarray
        Finite window samples.
    spread : str
        ``"std"`` or ``"mad"``.

    Returns
    -------
    list of dict
        One dict per pass with keys ``center``, ``lower``, ``upper``,
        ``kept`` and ``rejected`` (indices into `samples`), and ``mean``.
    """
    kept = np.arange(samples.size)
    passes = []
    while True:
        k = len(passes) + 1
        center = window_value(
            samples,
            ndf.sigma_clipped_filter,
            maxiters=k - 1,
            spread=spread,
            statistic="median",
        )
        if spread == "std":
            scale = window_value(samples[kept], ndf.nanstd_filter)
        else:
            scale = window_value(samples[kept], ndf.nanmad_filter) / NORMAL_QUARTILE
        lower, upper = center - 3.0 * scale, center + 3.0 * scale
        inside = (samples[kept] >= lower) & (samples[kept] <= upper)
        mean = window_value(
            samples, ndf.sigma_clipped_filter, maxiters=k, spread=spread
        )
        retained_mean = window_value(samples[kept[inside]], ndf.nanmean_filter)
        if not np.isclose(mean, retained_mean, rtol=1e-12):
            raise AssertionError("clipping pass differs from sigma_clipped_filter")
        passes.append(
            {
                "center": center,
                "lower": lower,
                "upper": upper,
                "kept": kept[inside],
                "rejected": kept[~inside],
                "mean": mean,
            }
        )
        if inside.all():
            return passes
        kept = kept[inside]


def sigma_clip() -> None:
    """Draw every clipping pass on the samples of one 15 x 15 image window."""
    image = _style.demo_image()
    cy, cx, half = 87, 33, 7  # Window that holds part of a bright star.
    samples = image.data[cy - half : cy + half + 1, cx - half : cx + half + 1].ravel()
    rng = np.random.default_rng(_style.SEED)
    jitter = rng.uniform(-0.28, 0.28, samples.size)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(_style.WIDTH, 3.1),
        sharey=True,
        gridspec_kw={"width_ratios": (7, 3.4)},
    )
    for ax, spread in zip(axes, ("std", "mad"), strict=True):
        passes = clip_passes(samples, spread)
        for k, step in enumerate(passes, start=1):
            kept, rejected = step["kept"], step["rejected"]
            ax.plot(
                k + jitter[kept], samples[kept], ".", color=_style.COLORS["data"], ms=2
            )
            ax.plot(
                k + jitter[rejected],
                samples[rejected],
                "x",
                color=_style.COLORS["red"],
                ms=4,
            )
            ax.plot([k - 0.4, k + 0.4], [step["center"]] * 2, color="black", lw=1.6)
            for bound in (step["lower"], step["upper"]):
                if bound > 4:
                    ax.plot(
                        [k - 0.4, k + 0.4],
                        [bound] * 2,
                        color=_style.COLORS["blue"],
                        ls="--",
                    )
            ax.text(
                k,
                230,
                f"−{step['rejected'].size}" if step["rejected"].size else "0",
                ha="center",
                fontsize=8,
                color=_style.COLORS["red"],
            )
        if spread == "std":
            ax.axvline(5.5, color="0.4", ls=":", lw=1)
            ax.text(5.6, 4.3, "← default\nmaxiters=5", fontsize=7)
            ax.text(
                2.0,
                4.3,
                "lower bounds of passes 1-3 lie below the axis",
                fontsize=7,
                ha="center",
            )
        ax.text(
            0.5,
            420,
            "rejected in each pass:" if spread == "std" else "rejected:",
            fontsize=7,
            color=_style.COLORS["red"],
        )
        ax.set_xticks(range(1, len(passes) + 1))
        ax.set_xlim(0.4, len(passes) + 0.6)
        ax.set_xlabel("pass")
        ax.set_title(
            f'spread="{spread}": {len(passes)} passes, final mean '
            f"{passes[-1]['mean']:.2f}",
            fontsize=9,
        )
    axes[0].set_yscale("log")
    axes[0].set_ylim(4, 700)
    axes[0].set_ylabel("sample value (log scale)")
    axes[0].plot(
        [], [], ".", color=_style.COLORS["data"], label="kept (random sideways offset)"
    )
    axes[0].plot([], [], "x", color=_style.COLORS["red"], label="rejected in this pass")
    axes[0].plot([], [], color="black", label="center: median")
    axes[0].plot(
        [], [], color=_style.COLORS["blue"], ls="--", label="center ± 3 × spread"
    )
    fig.legend(loc="lower center", ncol=4, fontsize=7)
    fig.subplots_adjust(bottom=0.24)
    _style.save(fig, TOPIC, "sigma_clip")


def estimators() -> None:
    """Draw the percentile rule and compare robust estimators on one window."""
    image = _style.demo_image()
    sorted_samples = np.array([1.0, 3.0, 9.0, 11.0])
    cy, cx, half = 75, 40, 15  # A 31 x 31 window: part of a star, one cosmic ray.
    box = (slice(cy - half, cy + half + 1), slice(cx - half, cx + half + 1))
    samples = image.data[box].ravel()
    defects = image.mask[box].ravel()
    if not np.isfinite(samples).all():
        raise AssertionError("estimator window holds NaN")

    # Tall enough that the two-line row labels of the lower right panel do not touch.
    fig = plt.figure(figsize=(_style.WIDTH, 4.0))
    rule = fig.add_axes((0.0, 0.12, 0.27, 0.76))
    hist = fig.add_axes((0.41, 0.69, 0.59, 0.24))
    dots = fig.add_axes((0.41, 0.12, 0.59, 0.51), sharex=hist)

    ranks = np.arange(sorted_samples.size)
    rule.plot(ranks, sorted_samples, "o-", color=_style.COLORS["blue"])
    for q in (25.0, 50.0):
        rank = (sorted_samples.size - 1) * q / 100.0
        value = window_value(sorted_samples, ndf.nanpercentile_filter, percentile=q)
        rule.plot([rank, rank, -0.3], [0, value, value], ls=":", color="black", lw=1)
        rule.plot(rank, value, "x", color="black", ms=6)
        rule.text(
            -0.2,
            11.5 - q / 25.0,
            f"q={q:g}: rank {rank:g} → {value:g}",
            fontsize=7,
            va="center",
        )
    rule.set_xlim(-0.3, 3.3)
    rule.set_ylim(0, 12)
    rule.set_xticks(ranks)
    rule.set_xlabel("rank in sorted window")
    rule.set_ylabel("sample value")
    rule.set_title(
        "percentile q of n = 4 sorted samples:\nrank (n − 1) q / 100", fontsize=9
    )

    low, high = 6.0, 19.0
    bins = np.arange(low, high + 0.25, 0.25)
    hist.hist(samples, bins=bins, color=_style.COLORS["data"])
    above = samples > high
    cosmic = int((above & defects).sum())
    hist.text(
        high,
        hist.get_ylim()[1] * 0.85,
        f"{above.sum()} samples > {high:g} off the axis:\n"
        f"{above.sum() - cosmic} star, {cosmic} cosmic ray (max {samples.max():.0f})",
        ha="right",
        va="top",
        fontsize=7,
    )
    hist.set_yticks([])
    hist.spines["left"].set_visible(False)
    hist.tick_params(labelbottom=False)
    hist.set_title(
        f"one {2 * half + 1} x {2 * half + 1} window of the test image", fontsize=9
    )

    rows = (
        ("mean_filter", window_value(samples, ndf.mean_filter), "red"),
        (
            'mode_filter,\nmode_estimator="sex"',
            window_value(samples, ndf.mode_filter),
            "red",
        ),
        (
            'mode_filter,\nmode_estimator="mmm"',
            window_value(samples, ndf.mode_filter, mode_estimator="mmm"),
            "red",
        ),
        ("median_filter", window_value(samples, ndf.median_filter), "blue"),
        (
            "biweight_location_filter",
            window_value(samples, ndf.biweight_location_filter),
            "blue",
        ),
        (
            "sigma_clipped_filter",
            window_value(samples, ndf.sigma_clipped_filter),
            "green",
        ),
        (
            'sigma_clipped_filter,\nstatistic="mode"',
            window_value(samples, ndf.sigma_clipped_filter, statistic="mode"),
            "green",
        ),
    )
    background_level = image.background[cy, cx]
    for axes in (hist, dots):
        axes.axvline(background_level, color="black", ls="--", lw=1)
    for line, (_, value, color) in enumerate(rows):
        dots.plot(value, line, "o", color=_style.COLORS[color], ms=5)
        dots.text(value + 0.15, line, f"{value:.2f}", va="center", fontsize=7)
    dots.set_yticks(range(len(rows)), [label for label, _, _ in rows], fontsize=7)
    dots.set_ylim(len(rows) - 0.5, -0.5)
    dots.set_xlim(low, high)
    dots.set_xlabel("value (dashed: noise-free background at the window center)")
    groups = (
        ("red", "moved by the bright samples"),
        ("blue", "median-based"),
        ("green", "sigma-clipped (defaults)"),
    )
    dots.legend(
        handles=[
            Line2D([], [], color=_style.COLORS[c], marker="o", ls="", label=t)
            for c, t in groups
        ],
        loc="upper right",
        bbox_to_anchor=(1.0, 0.87),
        fontsize=7,
    )
    spreads = (
        "spread estimates:\n"
        f"std_filter: {window_value(samples, ndf.std_filter):.2f}\n"
        f"mad_filter, scale={MAD_TO_SIGMA:.4f}: "
        f"{window_value(samples, ndf.mad_filter, scale=MAD_TO_SIGMA):.2f}\n"
        "biweight_scale_filter: "
        f"{window_value(samples, ndf.biweight_scale_filter):.2f}\n"
        f"(noise standard deviation {image.sigma:g})"
    )
    dots.text(high, len(rows) - 0.6, spreads, ha="right", va="bottom", fontsize=7)
    _style.save(fig, TOPIC, "estimators")


def morphology() -> None:
    """Show erosion, opening, and white top-hat on a crop of the test image."""
    image = _style.demo_image()
    footprint = ndf.kernels.tophat(radius=5, ndim=2) != 0  # Arbitrary radius, 5 px.
    crop_size = 48
    crop = (slice(76, 76 + crop_size), slice(4, 4 + crop_size))
    panels = (
        ("data, with the disk\n(orange, r = 5 px)", image.data),
        (
            "erosion:\nmin_filter over the disk",
            ndf.min_filter(image.data, footprint=footprint),
        ),
        (
            "grey_opening:\nmax_filter of erosion",
            ndf.grey_opening(image.data, footprint=footprint),
        ),
        (
            "white_tophat:\ndata − opening",
            ndf.white_tophat(image.data, footprint=footprint),
        ),
    )
    fig, axes = plt.subplots(1, 4, figsize=(_style.WIDTH, 2.5))
    level = float(np.median(image.data[crop]))
    for ax, (title, values) in zip(axes, panels, strict=True):
        if np.isnan(values[crop]).any():
            raise AssertionError("morphology crop holds NaN")
        # Same display width on every panel; the top-hat is centered on zero.
        offset = 0.0 if title.startswith("white_tophat") else level
        limits = (offset - 5.0 * image.sigma, offset + 8.0 * image.sigma)
        _style.show(ax, values[crop], title, limits=limits)
        ax.title.set_fontsize(8)
        ax.set_xlabel(f"{limits[0]:.0f} = black, {limits[1]:.0f} = white", fontsize=7)
    # Outline of the disk footprint, to scale, in the empty upper right corner.
    data_ax = axes[0]
    half = footprint.shape[0] // 2
    cy, cx = 40, 39
    for y, x in np.argwhere(footprint):
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            inside = 0 <= ny < footprint.shape[0] and 0 <= nx < footprint.shape[1]
            if inside and footprint[ny, nx]:
                continue
            py, px = cy + y - half, cx + x - half
            if dy:
                ys, xs = [py + dy / 2] * 2, [px - 0.5, px + 0.5]
            else:
                ys, xs = [py - 0.5, py + 0.5], [px + dx / 2] * 2
            data_ax.plot(xs, ys, color=_style.COLORS["orange"], lw=1.3)
    # Labels sit left of the image, so they cover no pixels; arrows point in.
    arrow = {"arrowstyle": "->", "color": _style.COLORS["orange"], "lw": 0.8}
    for text, (x, y) in (("star", (26, 11)), ("cosmic ray", (22, 24))):
        data_ax.annotate(
            text,
            xy=(x, y),
            xytext=(-0.04, (y + 0.5) / crop_size),
            textcoords="axes fraction",
            ha="right",
            va="center",
            fontsize=7,
            arrowprops=arrow,
        )
    _style.save(fig, TOPIC, "morphology")


def main() -> None:
    """Write every figure for the statistics page."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    overview()
    means()
    minmax()
    median_histogram()
    cost()
    sigma_clip()
    estimators()
    morphology()


if __name__ == "__main__":
    main()
