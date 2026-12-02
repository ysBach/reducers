"""Figures for the tutorial page "Background, noise, and detection".

Run from the worktree root: ``.venv/bin/python docs/figures/background.py``.
The script writes PNG files to ``docs/quarto/images/background/``. Every background
map, mesh value, variance, and S/N value in the figures comes from an reducers
call. Curves marked "reference" are NumPy or closed-form values.
"""

from __future__ import annotations

import logging

import _style
import matplotlib.pyplot as plt
import numpy as np
import reducers.ndfilters as rdf
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from reducers.background import mesh_background

logger = logging.getLogger(__name__)

TOPIC = "background"
BOX = 16  # Mesh size in pixels for the 128 x 128 demo image (arbitrary choice).
LEVELS = (9.8, 13.8)  # Display range of background levels.
PSF_SIGMA = 1.5  # Standard deviation of the demo stars, in pixels.
REALIZATIONS = 4000  # Noise realizations for the variance check (arbitrary).
MASKED = "#F6D7A7"  # Light orange for masked pixels, as on the fixpix page.


def mesh_grid(ax: Axes, shape: tuple[int, int], color: str = "white") -> None:
    """Draw mesh boundaries on an image axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes that shows an image with pixel centers at integer coordinates.
    shape : tuple of int
        Image shape ``(ny, nx)``.
    color : str
        Line color.
    """
    for edge in range(BOX, shape[1], BOX):
        ax.axvline(edge - 0.5, color=color, lw=0.6, alpha=0.8)
    for edge in range(BOX, shape[0], BOX):
        ax.axhline(edge - 0.5, color=color, lw=0.6, alpha=0.8)


def mesh_box(ax: Axes, row: int, column: int, **style: object) -> None:
    """Outline one mesh on an image or mesh-grid axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes in image pixel coordinates.
    row, column : int
        Mesh indices (row 0 is the bottom row of the display).
    **style
        Keyword arguments for `matplotlib.patches.Rectangle`.
    """
    corner = (column * BOX - 0.5, row * BOX - 0.5)
    ax.add_patch(Rectangle(corner, BOX, BOX, fill=False, **style))


def show_grid(
    ax: Axes,
    grid: np.ndarray,
    shape: tuple[int, int],
    title: str,
    cmap: str = "viridis",
    limits: tuple[float, float] = LEVELS,
) -> plt.cm.ScalarMappable:
    """Show a mesh grid stretched over the image it came from.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    grid : numpy.ndarray
        Mesh grid, one value per mesh.
    shape : tuple of int
        Shape ``(ny, nx)`` of the full-resolution image.
    title : str
        Axes title.
    cmap : str
        Colormap name.
    limits : tuple of float
        Display range.

    Returns
    -------
    matplotlib.cm.ScalarMappable
        The drawn image, for a colorbar.
    """
    extent = (-0.5, shape[1] - 0.5, -0.5, shape[0] - 0.5)
    drawn = ax.imshow(grid, cmap=cmap, vmin=limits[0], vmax=limits[1], extent=extent)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    return drawn


def colorbar_below(ax: Axes, drawn: plt.cm.ScalarMappable, label: str) -> None:
    """Attach a thin horizontal colorbar under an image axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Image axes.
    drawn : matplotlib.cm.ScalarMappable
        Image to describe.
    label : str
        Colorbar label.
    """
    cax = ax.inset_axes((0.0, -0.13, 1.0, 0.06))
    bar = ax.figure.colorbar(drawn, cax=cax, orientation="horizontal")
    bar.set_label(label, fontsize=8, labelpad=1)
    bar.ax.tick_params(labelsize=7, length=2, pad=1)


def overview() -> None:
    """Draw every pipeline stage on the shared image and check the map."""
    image = _style.demo_image()
    shape = image.data.shape
    raw = mesh_background(image.data, BOX, filter_size=1)
    result = mesh_background(image.data, BOX)
    error = result.background - image.background
    y, x = np.indices(shape)
    near_bump = np.hypot(x - 90.0, y - 40.0) <= 20.0  # Bump center of demo_image.
    logger.info(
        "overview: error RMS %.3f, max |error| %.2f, mean within 20 px of bump %.2f",
        np.sqrt(np.mean(error**2)),
        np.abs(error).max(),
        error[near_bump].mean(),
    )
    fig, axes = plt.subplots(2, 4, figsize=(_style.WIDTH, 4.0))
    _style.show(axes[0, 0], image.data, f"input, {BOX} x {BOX}\npixel meshes")
    mesh_grid(axes[0, 0], shape)
    show_grid(axes[0, 1], raw.mesh_background, shape, "1. one clipped\nvalue per mesh")
    show_grid(axes[0, 2], result.mesh_background, shape, "2. median of\n3 x 3 meshes")
    level = axes[0, 3].imshow(
        result.background, cmap="viridis", vmin=LEVELS[0], vmax=LEVELS[1]
    )
    axes[0, 3].set_title("3. smooth spline\nthrough centers")
    _style.show(axes[1, 0], image.data - result.background, "4. input - map")
    drawn = axes[1, 1].imshow(result.rms, cmap="magma", vmin=0.85, vmax=1.15)
    axes[1, 1].set_title("RMS map: noise\nstd, steps 1-3")
    colorbar_below(axes[1, 1], drawn, "RMS (true: 1)")
    drawn = axes[1, 2].imshow(
        image.background, cmap="viridis", vmin=LEVELS[0], vmax=LEVELS[1]
    )
    axes[1, 2].set_title("true background\n(used to make input)")
    colorbar_below(axes[1, 2], drawn, "background level")
    drawn = axes[1, 3].imshow(error, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    axes[1, 3].set_title("error: map -\ntrue background")
    colorbar_below(axes[1, 3], drawn, "red: map too high")
    axes[1, 3].images[0].colorbar.set_ticks([-0.4, 0.0, 0.4])
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.subplots_adjust(wspace=0.25, hspace=0.75)
    for ax in axes.flat:
        ax.apply_aspect()
    for left, right in zip(axes[0, :-1], axes[0, 1:], strict=True):
        start, end = left.get_position(), right.get_position()
        middle = 0.5 * (start.y0 + start.y1)
        fig.add_artist(
            FancyArrowPatch(
                (start.x1 + 0.004, middle),
                (end.x0 - 0.004, middle),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=9,
                color="0.3",
            )
        )
    first, last = axes[0, 1].get_position(), axes[0, 3].get_position()
    cax = fig.add_axes((first.x0, first.y0 - 0.05, last.x1 - first.x0, 0.022))
    bar = fig.colorbar(level, cax=cax, orientation="horizontal")
    bar.set_label("background level (data units), steps 1-3", fontsize=8, labelpad=1)
    bar.ax.tick_params(labelsize=7, length=2, pad=1)
    _style.save(fig, TOPIC, "overview")


def mesh_statistic() -> None:
    """Compare mesh estimators on one mesh with a star and on every mesh."""
    image = _style.demo_image()
    ny, nx = image.data.shape
    grid = (ny // BOX, nx // BOX)

    def per_mesh(values: np.ndarray) -> np.ndarray:
        blocks = values.reshape(grid[0], BOX, grid[1], BOX).transpose(0, 2, 1, 3)
        return blocks.reshape(*grid, BOX * BOX)

    true_mean = per_mesh(image.background).mean(axis=2)
    samples = per_mesh(image.data)
    plain = np.nanmean(samples, axis=2)  # NumPy reference: no clipping.
    estimators = (  # Color roles of the statistics page.
        ("clipped mean", {"estimator": "sigma_clip", "statistic": "mean"}, "orange"),
        ("clipped median", {"estimator": "sigma_clip", "statistic": "median"}, "blue"),
        ("SExtractor mode\n(default)", {}, "green"),
    )
    grids = {
        label: mesh_background(image.data, BOX, filter_size=1, **options)
        for label, options, _ in estimators
    }
    star = (2, 3)  # The mesh with the most star light.
    values = samples[star][np.isfinite(samples[star])]
    default = grids["SExtractor mode\n(default)"]
    kept = default.mesh_retained_count[star]
    logger.info(
        "mesh %s: %d finite, %d retained, default %.2f, plain %.2f, true %.2f",
        star,
        values.size,
        kept,
        default.mesh_background[star],
        plain[star],
        true_mean[star],
    )

    fig, (hist, strip) = plt.subplots(
        1, 2, figsize=(_style.WIDTH, 3.0), gridspec_kw={"width_ratios": (1.3, 1)}
    )
    fig.subplots_adjust(wspace=0.3)
    bins = np.arange(8.0, 16.51, 0.25)
    hist.hist(values, bins=bins, color="0.8")
    above = int((values > bins[-1]).sum())
    hist.text(
        16.4,
        30.0,
        f"{above} star pixels > {bins[-1]:g}\n(off scale, up to {values.max():.0f})\n"
        f"mean of all: {plain[star]:.1f}\nclipping keeps {kept}",
        ha="right",
        va="top",
        fontsize=7,
    )
    hist.axvline(
        true_mean[star],
        color="black",
        lw=2.2,
        ls=":",
        zorder=10,
        label="true background",
    )
    for label, _, color in estimators:
        value = grids[label].mesh_background[star]
        hist.axvline(value, color=_style.COLORS[color], lw=1.3, label=label)
    hist.set_title(
        f"one mesh with a star: {values.size} finite pixels (1 NaN)", fontsize=9
    )
    hist.set_xlim(bins[0], bins[-1])
    hist.set_ylim(0, 46)  # Empty space above the bars for the legend and text.
    hist.set_xlabel("pixel value")
    hist.set_ylabel("pixels per bin")
    hist.legend(loc="upper right", fontsize=7, handlelength=1.2)
    where = hist.inset_axes((0.06, 0.5, 0.3, 0.48))
    _style.show(where, image.data)
    mesh_box(where, *star, edgecolor=_style.COLORS["sky"], lw=1.3)
    where.set_xlabel(f"mesh row {star[0]}, column {star[1]}", fontsize=6.5, labelpad=1)

    rng = np.random.default_rng(_style.SEED)
    names = (
        "mean,\nno clipping",
        "clipped\nmean",
        "clipped\nmedian",
        "SExtractor\nmode",
    )
    errors = [plain - true_mean] + [
        grids[label].mesh_background - true_mean for label, *_ in estimators
    ]
    colors = [_style.COLORS["red"]] + [_style.COLORS[color] for *_, color in estimators]
    top = 0.5  # Errors above this value are drawn as triangles at the top.
    for position, (error, color) in enumerate(zip(errors, colors, strict=True)):
        flat = error.ravel()
        jitter = position + rng.uniform(-0.18, 0.18, flat.size)
        inside = flat <= top
        strip.plot(jitter[inside], flat[inside], ".", color=color, ms=4)
        if not inside.all():
            strip.plot(
                jitter[~inside], np.full((~inside).sum(), top + 0.04), "^", color=color
            )
            strip.text(
                position,
                top + 0.1,
                f"{(~inside).sum()} above {top:g},\nup to {flat.max():.1f}",
                ha="center",
                fontsize=6.5,
            )
        strip.text(position, -0.55, f"std {flat.std():.2f}", ha="center", fontsize=7)
    strip.axhline(0.0, color="0.6", lw=0.8)
    strip.set_ylim(-0.6, 0.8)
    strip.set_xlim(-0.6, len(names) - 0.4)
    strip.set_yticks((-0.4, -0.2, 0.0, 0.2, 0.4))
    strip.set_xticks(range(len(names)), names, fontsize=7)
    strip.set_ylabel("mesh value - true background")
    strip.set_title(f"error of all {grid[0] * grid[1]} meshes", fontsize=9)
    _style.save(fig, TOPIC, "mesh_statistic")


def validity_fill() -> None:
    """Mask a region, mark invalid meshes, and compare the two fill rules."""
    image = _style.demo_image()
    shape = image.data.shape
    mask = np.zeros(shape, dtype=bool)
    mask[60:108, 20:84] = True  # Arbitrary region, more than half of 12 meshes.
    nearest = mesh_background(image.data, BOX, mask=mask, filter_size=1)
    idw = mesh_background(image.data, BOX, mask=mask, filter_size=1, fill="idw")
    fraction = nearest.mesh_finite_count / BOX**2
    invalid = np.argwhere(~nearest.mesh_valid)
    ny, nx = shape
    covered = mask.reshape(ny // BOX, BOX, nx // BOX, BOX).any(axis=(1, 3))
    example = (6, 1)  # Top-left invalid mesh in the display.
    neighbors = ((6, 0), (7, 1))  # Its valid meshes at distance 1.
    logger.info(
        "fill example %s: neighbors %s, nearest %.2f, idw %.2f",
        example,
        [round(float(nearest.mesh_background[n]), 2) for n in neighbors],
        nearest.mesh_background[example],
        idw.mesh_background[example],
    )

    fig, axes = plt.subplots(1, 3, figsize=(_style.WIDTH, 3.2))
    _style.show(axes[0], image.data, "usable fraction per mesh")
    overlay = np.zeros((*shape, 4))
    overlay[mask] = to_rgba(MASKED)
    axes[0].imshow(overlay)
    mesh_grid(axes[0], shape)
    for row, column in np.argwhere(covered):
        valid = nearest.mesh_valid[row, column]
        axes[0].text(
            (column + 0.5) * BOX - 0.5,
            (row + 0.5) * BOX - 0.5,
            f"{fraction[row, column]:.2f}",
            ha="center",
            va="center",
            fontsize=6,
            color="black" if valid else "white",
            bbox={
                "facecolor": "white" if valid else "black",
                "edgecolor": "none",
                "pad": 0.6,
            },
        )
    axes[0].legend(
        handles=[
            Patch(facecolor=MASKED, label="masked pixels"),
            Patch(facecolor="white", edgecolor="black", lw=0.6, label="valid (≥ 0.5)"),
            Patch(facecolor="black", label="invalid (< 0.5)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        fontsize=7,
        handlelength=1.2,
    )
    panels = (
        (axes[1], nearest, 'fill="nearest" (default):\nmean of closest valid'),
        (axes[2], idw, 'fill="idw": mean of 10\nnearest, weight 1/distance'),
    )
    for ax, result, title in panels:
        level = show_grid(ax, result.mesh_background, shape, title)
        ax.title.set_fontsize(8.5)
        for row, column in invalid:
            mesh_box(ax, row, column, edgecolor="white", lw=0.8)
            ax.text(
                (column + 0.5) * BOX - 0.5,
                (row + 0.5) * BOX - 0.5,
                f"{result.mesh_background[row, column]:.1f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white",
            )
    for row, column in neighbors:
        mesh_box(axes[1], row, column, edgecolor="white", lw=0.8, ls=(0, (2, 2)))
        axes[1].text(
            (column + 0.5) * BOX - 0.5,
            (row + 0.5) * BOX - 0.5,
            f"{nearest.mesh_background[row, column]:.1f}",
            ha="center",
            va="center",
            fontsize=6,
            color="white",
        )
    fig.subplots_adjust(wspace=0.06)
    for ax in axes:
        ax.apply_aspect()
    first, last = axes[1].get_position(), axes[2].get_position()
    cax = fig.add_axes((first.x0, first.y0 - 0.06, last.x1 - first.x0, 0.03))
    bar = fig.colorbar(level, cax=cax, orientation="horizontal")
    bar.set_label(
        "mesh value. Solid outline: the 12 filled meshes.\n"
        "Dashed: valid meshes at distance 1 from the top-left one.",
        fontsize=7,
        labelpad=2,
    )
    bar.ax.tick_params(labelsize=7, length=2, pad=1)
    _style.save(fig, TOPIC, "validity_fill")


def filter_interpolation() -> None:
    """Show the mesh values, the median filter, and the spline on one strip."""
    image = _style.demo_image()
    rows = slice(BOX, 2 * BOX)  # Mesh row 1: one outlying mesh at x = 96-111.
    strip = image.data[rows]
    nx = strip.shape[1]
    raw = mesh_background(strip, BOX, filter_size=1)
    shrink = mesh_background(strip, BOX, filter_size=(1, 3))
    truncate = mesh_background(strip, BOX, filter_size=(1, 3), filter_edge="truncate")
    outlier = 6  # Mesh column with x = 96-111.
    starless = mesh_background(
        strip - (image.noise_free - image.background)[rows], BOX, filter_size=1
    )
    logger.info(
        "outlying mesh: %.2f, %.2f without stars, %.2f after the median",
        raw.mesh_background[0, outlier],
        starless.mesh_background[0, outlier],
        shrink.mesh_background[0, outlier],
    )
    nodes = (np.arange(raw.mesh_background.shape[1]) + 0.5) * BOX - 0.5
    x = np.arange(nx)

    fig, (top, ax) = plt.subplots(
        2,
        1,
        figsize=(_style.WIDTH, 3.4),
        sharex=True,
        gridspec_kw={"height_ratios": (0.55, 2.45)},
    )
    _style.show(top, strip)
    top.set_aspect("auto")
    for edge in range(BOX, nx, BOX):
        top.axvline(edge - 0.5, color="white", lw=0.8)
    top.set_title(
        f"image rows {rows.start}-{rows.stop - 1}: one row of {BOX} x {BOX} meshes"
        " (red: NaN column)",
        fontsize=9,
    )
    for low in (-0.5, nodes[-1]):
        ax.axvspan(low, low + nodes[0] + 0.5, color="0.92", zorder=0)
    ax.plot(
        x,
        image.background[rows].mean(axis=0),
        color="black",
        lw=2.5,
        alpha=0.4,
        label="true background (mean of the 16 rows)",
    )
    for k, value in enumerate(raw.mesh_background[0]):
        ax.plot(
            (k * BOX - 0.5, (k + 1) * BOX - 0.5),
            (value, value),
            color=_style.COLORS["orange"],
            lw=2,
            label="1. mesh value (one per mesh)" if k == 0 else None,
        )
    ax.plot(
        nodes,
        shrink.mesh_background[0],
        "o",
        color=_style.COLORS["blue"],
        ms=5,
        label='2. median of 3 meshes, filter_edge="shrink"',
    )
    ax.plot(
        nodes,
        truncate.mesh_background[0],
        "s",
        mfc="none",
        color=_style.COLORS["red"],
        ms=8,
        label='2. same, filter_edge="truncate"',
    )
    ax.plot(
        x,
        shrink.background[0],
        color=_style.COLORS["blue"],
        label="3. spline map (through the dots)",
    )
    ax.fill_between([], [], color="0.92", label="beyond the end centers: extrapolated")
    ax.annotate(
        "outlying mesh (faint\nstar near x = 98):\nthe median replaces it",
        xy=(nodes[outlier] - 4, raw.mesh_background[0, outlier]),
        xytext=(60, 13.75),
        ha="right",
        va="center",
        fontsize=7,
        arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 0.8},
    )
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(9.7, 14.1)
    ax.set_xticks(np.arange(0, nx + 1, BOX) - 0.5, np.arange(0, nx + 1, BOX))
    ax.set_xlabel("x (pixel)")
    ax.set_ylabel("background level")
    ax.legend(loc="lower right", fontsize=7)
    _style.save(fig, TOPIC, "filter_interpolation")


def variance_check() -> None:
    """Compare propagated variance with the scatter over many noise draws."""
    signal = _style.demo_signal()
    n = signal.data.size
    variance = np.where(np.arange(n) < 100, 1.0, 4.0)  # Arbitrary step in the noise.
    kernel = rdf.kernels.gaussian(3.0, ndim=1)  # Arbitrary width (3 samples).
    rng = np.random.default_rng(_style.SEED)
    draws = np.sqrt(variance) * rng.standard_normal((REALIZATIONS, n))
    noise = np.broadcast_to(variance, draws.shape)
    stack_kernel = kernel[np.newaxis, :]  # Filter each draw along its own row.
    raw, raw_var = rdf.convolve_variance(draws, noise, stack_kernel)
    gap = np.isnan(signal.data)  # The shared 6-sample NaN gap.
    draws[:, gap] = np.nan
    smooth, smooth_var = rdf.nanconvolve_variance(draws, noise, stack_kernel)
    # Reference without grouping: sum_j w_j**2 v_p(j) on the reflect-padded row.
    padded = np.pad(variance, kernel.size // 2, mode="symmetric")
    naive = np.convolve(padded, kernel**2, mode="valid")
    band = 2.0 * np.sqrt(2.0 / (REALIZATIONS - 1))  # 2 standard errors of s**2.
    measured = np.var(raw, axis=0, ddof=1)
    relative = np.abs(measured / raw_var[0] - 1.0)
    logger.info(
        "variance: sum w**2 %.3f, edges %.3f / %.3f, max deviation %.3f, "
        "%d of %d inside +-%.3f",
        np.sum(kernel**2),
        raw_var[0, 0],
        raw_var[0, -1],
        relative.max(),
        np.sum(relative <= band),
        n,
        band,
    )

    index = np.arange(n)
    fig, axes = plt.subplots(1, 2, figsize=(_style.WIDTH, 2.9), sharey=True)
    panels = (
        (axes[0], raw, raw_var[0], "convolve_variance"),
        (axes[1], smooth, smooth_var[0], "nanconvolve_variance, 6 NaN samples"),
    )
    for ax, values, predicted, title in panels:
        ax.fill_between(
            index,
            predicted * (1 - band),
            predicted * (1 + band),
            color=_style.COLORS["sky"],
            alpha=0.4,
            lw=0,
            label="prediction ± 2 standard errors\nof the measured variance",
        )
        ax.plot(
            index,
            np.var(values, axis=0, ddof=1),
            ".",
            color=_style.COLORS["data"],
            ms=3,
            label=f"measured over {REALIZATIONS} noise rows",
        )
        ax.plot(index, predicted, color=_style.COLORS["blue"], label="predicted")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("sample index")
    axes[0].plot(
        index,
        naive,
        "--",
        color=_style.COLORS["red"],
        lw=1.0,
        label="reference: weights squared one by one",
    )
    first, last = np.flatnonzero(gap)[[0, -1]]
    axes[1].axvspan(first - 0.5, last + 0.5, color=_style.COLORS["red"], alpha=0.15)
    axes[1].annotate(
        "NaN gap: fewer\nsamples remain",
        xy=(first - 2, 0.66),
        xytext=(first - 12, 0.7),
        ha="right",
        va="center",
        fontsize=7,
        arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 0.8},
    )
    axes[0].annotate(
        "edge: reflect reads\nsamples twice",
        xy=(1.5, 0.18),
        xytext=(14, 0.27),
        fontsize=7,
        arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 0.8},
    )
    axes[0].annotate(
        "edge",
        xy=(197.6, 0.555),
        xytext=(180, 0.52),
        ha="right",
        va="center",
        fontsize=7,
        arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 0.8},
    )
    for position, height in ((55, 0.115), (150, 0.41)):
        axes[0].text(
            position,
            height,
            f"input variance {variance[position]:g}:\n"
            f"output {raw_var[0, position]:.3f}",
            ha="center",
            fontsize=7,
        )
    axes[0].text(198, 0.14, "Gaussian kernel,\nstd 3 samples", ha="right", fontsize=7)
    axes[0].set_ylabel("variance of each output")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(  # Below both panels, so it hides no data.
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=2,
        fontsize=7,
    )
    _style.save(fig, TOPIC, "variance_check")


def matched_filter() -> None:
    """Map the matched-filter S/N of the background-subtracted shared image."""
    image = _style.demo_image()
    result = mesh_background(image.data, BOX, mask=image.mask)
    psf = rdf.kernels.gaussian(PSF_SIGMA, ndim=2)
    subtracted = np.where(image.mask, np.nan, image.data - result.background)
    detect = rdf.matched_filter(subtracted, result.rms**2, psf)
    exact = rdf.matched_filter(
        np.where(image.mask, np.nan, image.data - image.background),
        np.full(image.data.shape, image.sigma**2),
        psf,
    )
    stars = image.noise_free - image.background
    far = rdf.max_filter(stars, 9) < 0.01  # No star light within 4 pixels.
    threshold = 5.0  # Detection threshold in S/N units (arbitrary).
    logger.info(
        "matched filter: max S/N away from stars %.2f, template sum/sqrt(sum sq) %.2f",
        np.nanmax(np.where(far, detect.snr, np.nan)),
        psf.sum() / np.sqrt(np.sum(psf**2)),
    )

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(_style.WIDTH, 2.7),
        gridspec_kw={"width_ratios": (0.55, 1, 1, 1.2)},
    )
    axes[0].imshow(psf, cmap="gray")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].set_title("template:\nstar image", fontsize=9)
    axes[0].set_xlabel(
        f"Gaussian,\nstd {PSF_SIGMA:g} pixels,\n{psf.shape[0]} x {psf.shape[1]} pixels",
        fontsize=7,
    )
    _style.show(axes[1], subtracted, "data - background\n(red: NaN)")
    _style.show(axes[2], detect.snr, f"S/N map (orange:\nS/N = {threshold:g})")
    axes[2].images[0].set_clim(-3, 12)
    axes[2].contour(
        detect.snr, levels=[threshold], colors=_style.COLORS["orange"], linewidths=0.8
    )
    for ax in axes[1:3]:
        ax.title.set_fontsize(9)
    bins = np.linspace(-5, 5, 41)
    centers = 0.5 * (bins[1:] + bins[:-1])
    hist = axes[3]
    for values, label, color in (
        (detect.snr, "estimated background", _style.COLORS["blue"]),
        (exact.snr, "true background", _style.COLORS["green"]),
    ):
        finite = values[far & np.isfinite(values)]
        counts, _ = np.histogram(finite, bins=bins, density=True)
        hist.step(
            centers,
            counts,
            where="mid",
            color=color,
            label=f"{label}:\nmean {finite.mean():.2f}, std {finite.std():.2f}",
        )
    reference = np.exp(-0.5 * centers**2) / np.sqrt(2 * np.pi)
    hist.plot(
        centers,
        reference,
        "--",
        color="black",
        lw=0.9,
        label="pure noise (reference):\nmean 0, std 1",
    )
    hist.set_ylim(0, 0.8)
    hist.set_xlim(-5, 5)
    hist.set_xticks((-4, -2, 0, 2, 4))
    hist.set_title("S/N of pixels\naway from stars", fontsize=9)
    hist.set_xlabel("S/N")
    hist.set_ylabel("fraction per unit S/N")
    hist.yaxis.set_label_position("right")
    hist.yaxis.tick_right()
    hist.spines[["left"]].set_visible(False)
    hist.spines[["right"]].set_visible(True)
    hist.legend(loc="upper left", fontsize=6, handlelength=1.2)
    fig.subplots_adjust(wspace=0.1)
    _style.save(fig, TOPIC, "matched_filter")


def main() -> None:
    """Write every figure for the background page."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    overview()
    mesh_statistic()
    validity_fill()
    filter_interpolation()
    variance_check()
    matched_filter()


if __name__ == "__main__":
    main()
