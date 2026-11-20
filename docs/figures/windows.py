"""Figures for the tutorial page "Windows, edges, and missing data".

Run from the worktree root: ``.venv/bin/python docs/figures/windows.py``.
The script writes PNG files to ``docs/quarto/images/windows/``. Every filtered value,
padded sample, and window tap in the figures comes from an reducers call.
"""

from __future__ import annotations

import logging

import _style
import matplotlib.pyplot as plt
import numpy as np
import reducers.ndfilters as ndf
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

TOPIC = "windows"
MODES = ("reflect", "mirror", "nearest", "wrap", "constant")
SIZE_1D = 15  # Window length for the 1-D signal figures (arbitrary choice).


def padded_row(row: np.ndarray, mode: str, pad: int, cval: float = 0.0) -> np.ndarray:
    """Return `row` with `pad` samples added per side, as reducers reads them.

    A footprint with one nonzero entry at offset ``d`` makes ``min_filter``
    return the sample at index ``i + d`` after boundary mapping.

    Parameters
    ----------
    row : numpy.ndarray
        1-D input row.
    mode : str
        Boundary mode name.
    pad : int
        Number of padded samples per side.
    cval : float
        Value for ``mode="constant"``.

    Returns
    -------
    numpy.ndarray
        Array of length ``row.size + 2 * pad``.
    """
    out = np.empty(row.size + 2 * pad)
    out[pad : pad + row.size] = row
    for offset in range(1, pad + 1):
        for sign, index, target in ((-1, 0, pad - offset), (1, -1, -pad - 1 + offset)):
            footprint = np.zeros(2 * pad + 1, dtype=bool)
            footprint[pad + sign * offset] = True
            mapped = ndf.min_filter(row, footprint=footprint, mode=mode, cval=cval)
            out[target] = mapped[index]
    return out


def window_elements(
    shape: tuple[int, int],
    size: int | None = None,
    footprint: np.ndarray | None = None,
    origin: int | tuple[int, int] = 0,
) -> np.ndarray:
    """Return a mask of the input pixels read by the center output pixel.

    The input holds each pixel's flat index, so ``rank_filter`` at every rank
    lists the flat indices of the window elements.

    Parameters
    ----------
    shape : tuple of int
        Grid shape ``(ny, nx)``. Both entries are odd.
    size : int or None
        Rectangular window size.
    footprint : numpy.ndarray or None
        Boolean footprint.
    origin : int or tuple of int
        Window shift per axis.

    Returns
    -------
    numpy.ndarray
        Boolean mask with `shape`.
    """
    index = np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape)
    count = size**2 if footprint is None else int(np.count_nonzero(footprint))
    center = (shape[0] // 2, shape[1] // 2)
    mask = np.zeros(shape, dtype=bool)
    for rank in range(count):
        ranked = ndf.rank_filter(
            index, rank, size, footprint=footprint, origin=origin, mode="nearest"
        )
        mask.flat[int(ranked[center])] = True
    return mask


def overview() -> None:
    """Draw three windows on the shared signal: interior, edge, and NaN gap."""
    signal = _style.demo_signal()
    index = np.arange(signal.data.size)
    half = SIZE_1D // 2
    plain = ndf.median_filter(signal.data, SIZE_1D)
    omit = ndf.nanmedian_filter(signal.data, SIZE_1D)
    pad = padded_row(signal.data, "reflect", half)[:half]

    fig, ax = plt.subplots(figsize=(_style.WIDTH, 3.4))
    ax.plot(index, signal.data, ".", color=_style.COLORS["data"], ms=3, label="data")
    ax.plot(
        np.arange(-half, 0),
        pad,
        "o",
        mfc="none",
        color=_style.COLORS["data"],
        ms=3,
        label="padded (reflect)",
    )
    ax.plot(
        index,
        plain,
        color=_style.COLORS["orange"],
        lw=3.5,
        alpha=0.6,
        label="median_filter",
    )
    ax.plot(index, omit, color=_style.COLORS["blue"], label="nanmedian_filter")
    windows = ((0, "window at\nthe edge"), (60, "interior\nwindow"))
    windows += ((122, "window over\nthe NaN gap"),)
    for center, label in windows:
        ax.axvspan(center - half - 0.5, center + half + 0.5, color="0.88", zorder=0)
        ax.plot(center, omit[center], "o", color="black", ms=5, zorder=5)
        ax.text(center, 4.65, label, ha="center", va="top", fontsize=8)
    ax.vlines(-0.5, -1.3, 3.8, color="black", lw=0.8)  # Stops below the labels.
    ax.set_xlim(-half - 1, index[-1] + 1)
    ax.set_ylim(-1.3, 4.7)  # Shows every sample, including the spikes.
    ax.set_xlabel("sample index")
    ax.set_ylabel("value")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    ax.set_title(f"Each output is a statistic of the {SIZE_1D} samples around it")
    _style.save(fig, TOPIC, "overview")


def window_shape() -> None:
    """Draw the window elements of one output pixel for four window definitions."""
    shape = (9, 9)
    ring = ndf.kernels.ring(radius_in=2, radius_out=3, ndim=2) != 0
    cases = (
        ("size=3", window_elements(shape, size=3)),
        ("size=4", window_elements(shape, size=4)),
        ("size=3,\norigin=(0, 1)", window_elements(shape, size=3, origin=(0, 1))),
        (
            "footprint=ring\n(radius_in=2, radius_out=3)",
            window_elements(shape, footprint=ring),
        ),
    )
    offsets = np.arange(shape[1]) - shape[1] // 2
    extent = (offsets[0] - 0.5, offsets[-1] + 0.5) * 2
    cmap = ListedColormap(["white", _style.COLORS["sky"]])
    fig, axes = plt.subplots(1, 4, figsize=(_style.WIDTH, 2.3), sharey=True)
    for ax, (title, mask) in zip(axes, cases, strict=True):
        ax.imshow(mask, cmap=cmap, extent=extent)
        ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, lw=1.6))
        ax.plot(0, 0, "o", color="black", ms=4)
        ax.set_xticks(offsets[::2])
        ax.set_yticks(offsets[::2])
        ax.set_xticks(offsets[:-1] + 0.5, minor=True)
        ax.set_yticks(offsets[:-1] + 0.5, minor=True)
        ax.grid(which="minor", color="0.75", lw=0.5)
        ax.tick_params(which="minor", length=0)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x offset (pixel)")
    axes[0].set_ylabel("y offset (pixel)")
    _style.save(fig, TOPIC, "window_shape")


def boundary_modes() -> None:
    """Draw one 7-sample row padded by 4 samples per side in every mode."""
    row = np.arange(1.0, 8.0)
    pad = 4
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(_style.WIDTH, 2.6))
    for line, mode in enumerate(MODES):
        y = len(MODES) - 1 - line
        values = padded_row(row, mode, pad, cval=0.0)
        for column, value in enumerate(values):
            position = column - pad
            inside = 0 <= position < row.size
            if mode == "constant" and not inside:
                color, text_color = "0.85", "black"
            else:
                color = cmap((value - 1.0) / 6.0 * 0.85)
                text_color = "white" if value < 5 else "black"
            ax.add_patch(
                Rectangle(
                    (position - 0.5, y - 0.4),
                    1,
                    0.8,
                    facecolor=color,
                    alpha=1.0 if inside else 0.55,
                    edgecolor="white",
                )
            )
            ax.text(
                position, y, f"{value:g}", ha="center", va="center", color=text_color
            )
        label = "constant\n(cval=0)" if mode == "constant" else mode
        ax.text(-pad - 0.8, y, label, ha="right", va="center")
    for edge in (-0.5, row.size - 0.5):
        ax.axvline(edge, color="black", lw=1.2)
    ax.set_xlim(-pad - 0.6, row.size + pad - 0.4)
    ax.set_ylim(-0.6, len(MODES) - 0.4)
    ax.set_yticks([])
    ax.set_xticks(np.arange(-pad, row.size + pad))
    ax.set_xlabel("sample index (input occupies 0-6)")
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_title("Padded samples for the array [1, 2, 3, 4, 5, 6, 7]")
    _style.save(fig, TOPIC, "boundary_modes")


def boundary_edge() -> None:
    """Show the mean filter of one image row in every boundary mode."""
    image = _style.demo_image()
    line = 120  # A row with no stars, defects, or NaN pixels.
    row = image.data[line]
    index = np.arange(row.size)
    half = SIZE_1D // 2
    fig, ax = plt.subplots(figsize=(_style.WIDTH, 2.7))
    for low, high in ((-0.5, half - 0.5), (row.size - half - 0.5, row.size - 0.5)):
        ax.axvspan(low, high, color="0.9", zorder=0)
    ax.plot(index, row, ".", color=_style.COLORS["data"], ms=3, label="data")
    styles = ("-", "--", ":", "-.", "-")
    for mode, style in zip(MODES, styles, strict=True):
        smooth = ndf.mean_filter(row, SIZE_1D, mode=mode, cval=0.0)
        label = "constant (cval=0)" if mode == "constant" else mode
        ax.plot(index, smooth, linestyle=style, label=label)
    for x in (half / 2 - 0.5, row.size - half / 2 - 0.5):
        ax.text(x, 17.3, f"{half} outputs", rotation=90, ha="center", va="top")
    ax.set_xlim(-1, row.size)
    ax.set_ylim(4.8, 17.5)
    ax.set_xlabel("x (pixel)")
    ax.set_ylabel("value")
    ax.legend(ncol=3, loc="upper center")
    ax.set_title(f"Image row {line}, mean_filter with size={SIZE_1D}")
    _style.save(fig, TOPIC, "boundary_edge")


def missing_signal() -> None:
    """Compare plain and NaN-omitting medians across the signal's NaN gap."""
    signal = _style.demo_signal()
    start, stop = 95, 152
    index = np.arange(start, stop)
    gap = np.flatnonzero(np.isnan(signal.data))
    strict = 10  # min_count for the strict result (arbitrary).
    plain = ndf.median_filter(signal.data, SIZE_1D)
    omit = ndf.nanmedian_filter(signal.data, SIZE_1D)
    results = (
        ("median_filter", plain, _style.COLORS["orange"]),
        ("nanmedian_filter", omit, _style.COLORS["blue"]),
        (
            f"nanmedian_filter,\nmin_count={strict}",
            ndf.nanmedian_filter(signal.data, SIZE_1D, min_count=strict),
            _style.COLORS["green"],
        ),
    )
    fig, (ax, rug) = plt.subplots(
        2,
        1,
        figsize=(_style.WIDTH, 3.4),
        sharex=True,
        gridspec_kw={"height_ratios": (2.6, 1.4)},
    )
    ax.axvspan(gap[0] - 0.5, gap[-1] + 0.5, color=_style.COLORS["red"], alpha=0.15)
    ax.text(
        gap.mean(),
        1.75,
        "NaN\ninput",
        ha="center",
        va="top",
        color=_style.COLORS["red"],
    )
    ax.plot(
        index, signal.data[start:stop], ".", color=_style.COLORS["data"], label="data"
    )
    ax.plot(
        index,
        plain[start:stop],
        color=_style.COLORS["orange"],
        lw=3.5,
        alpha=0.6,
        label="median_filter",
    )
    ax.plot(
        index, omit[start:stop], color=_style.COLORS["blue"], label="nanmedian_filter"
    )
    ax.legend(loc="lower right")
    ax.set_ylabel("value")
    ax.set_title(f"Window size {SIZE_1D} across a 6-sample NaN gap")
    labels = []
    for line, (label, values, color) in enumerate(results):
        bad = index[np.isnan(values[start:stop])]
        rug.plot(bad, np.full(bad.size, line), "s", color=color, ms=4)
        labels.append(f"{label}  ({bad.size} NaN)")
    rug.set_yticks(range(len(results)), labels, fontsize=8)
    rug.set_ylim(len(results) - 0.4, -0.6)
    rug.set_title("positions where the output is NaN", fontsize=9)
    rug.set_xlabel("sample index")
    rug.set_xlim(start - 0.5, stop - 0.5)
    _style.save(fig, TOPIC, "missing_signal")


def missing_image() -> None:
    """Compare plain and NaN-omitting medians around the image's bad column."""
    image = _style.demo_image()
    crop = (slice(4, 52), slice(46, 94))
    size = 5
    panels = (
        ("data (NaN in red)", image.data),
        (f"median_filter, size={size}", ndf.median_filter(image.data, size)),
        (f"nanmedian_filter, size={size}", ndf.nanmedian_filter(image.data, size)),
    )
    fig, axes = plt.subplots(1, 3, figsize=(_style.WIDTH, 2.6))
    limits = None
    for ax, (title, values) in zip(axes, panels, strict=True):
        drawn = _style.show(ax, values[crop], title, limits=limits)
        limits = drawn.get_clim()
    _style.save(fig, TOPIC, "missing_image")


def main() -> None:
    """Write every figure for the windows page."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    overview()
    window_shape()
    boundary_modes()
    boundary_edge()
    missing_signal()
    missing_image()


if __name__ == "__main__":
    main()
