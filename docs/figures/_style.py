"""Shared style and example data for the tutorial figures.

Each ``docs/figures/<topic>.py`` script imports this module, so every page
uses the same colors, sizes, and example arrays. Importing it selects the
non-interactive Agg backend and applies the shared Matplotlib settings.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

logger = logging.getLogger(__name__)

IMAGES = Path(__file__).resolve().parents[1] / "quarto" / "images"
SEED = 20261112  # Arbitrary fixed seed; any value gives valid figures.
DPI = 150
WIDTH = 7.0  # Figure width in inches (full page content width).
MAX_BYTES = 250_000  # Size budget per PNG.

# Okabe-Ito palette (color-blind safe), by role. "red" is Paul Tol's color-blind
# safe red, because Okabe-Ito vermillion looks orange next to "orange".
COLORS = {
    "data": "#999999",
    "noise_free": "#000000",
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#CC3311",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
}

plt.rcParams.update(
    {
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.facecolor": "white",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(
            color=[COLORS[key] for key in ("blue", "red", "green", "orange", "purple")]
        ),
        "lines.linewidth": 1.4,
        "legend.fontsize": 8,
        "image.origin": "lower",
        "image.interpolation": "nearest",
    }
)


class Signal(NamedTuple):
    """One-dimensional example signal.

    Attributes
    ----------
    x : numpy.ndarray
        Sample coordinate (arbitrary units), 201 evenly spaced values in 0-10.
    noise_free : numpy.ndarray
        Noise-free signal.
    data : numpy.ndarray
        ``noise_free`` plus Gaussian noise, 4 positive spikes, and a 6-sample NaN gap.
    sigma : float
        Standard deviation of the added Gaussian noise.
    """

    x: np.ndarray
    noise_free: np.ndarray
    data: np.ndarray
    sigma: float


class Image(NamedTuple):
    """Two-dimensional example image (128 x 128 pixels, axis order ``(y, x)``).

    Attributes
    ----------
    background : numpy.ndarray
        Smooth background: a constant level, a linear gradient, and a broad bump.
    noise_free : numpy.ndarray
        ``background`` plus 15 Gaussian stars (standard deviation 1.5 pixels).
    data : numpy.ndarray
        ``noise_free`` plus Gaussian noise and defects: cosmic-ray hits, a NaN bad
        column, and isolated NaN pixels.
    mask : numpy.ndarray
        `True` at every defect pixel (cosmic rays and NaN pixels).
    sigma : float
        Standard deviation of the added Gaussian noise.
    """

    background: np.ndarray
    noise_free: np.ndarray
    data: np.ndarray
    mask: np.ndarray
    sigma: float


def demo_signal() -> Signal:
    """Return the shared 1-D example signal.

    Returns
    -------
    Signal
        The same arrays on every call (fixed seed).
    """
    rng = np.random.default_rng(SEED)
    x = np.linspace(0.0, 10.0, 201)
    noise_free = np.sin(x) + 0.3 * np.sin(3.1 * x) + 0.1 * x
    sigma = 0.15
    data = noise_free + rng.normal(0.0, sigma, x.size)
    data[[30, 75, 76, 160]] += 2.5
    data[120:126] = np.nan
    return Signal(x, noise_free, data, sigma)


def demo_image() -> Image:
    """Return the shared 2-D example image.

    Returns
    -------
    Image
        The same arrays on every call (fixed seed).
    """
    rng = np.random.default_rng(SEED)
    ny, nx = 128, 128
    y, x = np.mgrid[0:ny, 0:nx].astype(float)
    background = (
        10.0
        + 0.02 * x
        + 2.0 * np.exp(-((x - 90.0) ** 2 + (y - 40.0) ** 2) / (2.0 * 30.0**2))
    )
    noise_free = background.copy()
    for _ in range(15):
        cy, cx = rng.uniform(8.0, ny - 8.0), rng.uniform(8.0, nx - 8.0)
        flux = 10.0 ** rng.uniform(1.7, 3.3)
        peak = flux / (2.0 * np.pi * 1.5**2)
        noise_free += peak * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * 1.5**2))
    sigma = 1.0
    data = noise_free + rng.normal(0.0, sigma, noise_free.shape)
    mask = np.zeros(noise_free.shape, dtype=bool)
    hits = rng.integers(0, [ny, nx], size=(10, 2))
    mask[hits[:, 0], hits[:, 1]] = True
    mask[100, 20:24] = True  # Short horizontal cosmic-ray streak.
    mask[30:33, 110] = True  # Short vertical cosmic-ray streak.
    data[mask] += rng.uniform(50.0, 200.0, mask.sum())
    data[20:110, 70] = np.nan  # Bad column.
    nan_pixels = rng.integers(0, [ny, nx], size=(5, 2))
    data[nan_pixels[:, 0], nan_pixels[:, 1]] = np.nan
    mask |= np.isnan(data)
    return Image(background, noise_free, data, mask, sigma)


def show(
    ax: plt.Axes,
    image: np.ndarray,
    title: str | None = None,
    cmap: str = "gray",
    limits: tuple[float, float] | None = None,
) -> matplotlib.image.AxesImage:
    """Display an image with the shared stretch and no axis ticks.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    image : numpy.ndarray
        2-D array. NaN pixels are drawn in the colormap's "bad" color (red).
    title : str or None
        Axes title.
    cmap : str
        Matplotlib colormap name.
    limits : tuple of float or None
        Display range ``(vmin, vmax)``. `None` uses ``(m - 3 s, m + 15 s)``,
        where ``m`` is the median of the finite pixels and ``s`` is their
        median absolute deviation times 1.4826. This shows faint structure
        and saturates bright stars.

    Returns
    -------
    matplotlib.image.AxesImage
        The drawn image, for a colorbar.
    """
    if limits is None:
        finite = image[np.isfinite(image)]
        center = np.median(finite)
        scale = 1.4826 * np.median(np.abs(finite - center))
        limits = (center - 3.0 * scale, center + 15.0 * scale)
    colormap = plt.get_cmap(cmap).with_extremes(bad=COLORS["red"])
    drawn = ax.imshow(image, cmap=colormap, vmin=limits[0], vmax=limits[1])
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)
    return drawn


def save(fig: plt.Figure, topic: str, name: str) -> Path:
    """Write a figure to ``docs/quarto/images/<topic>/<name>.png`` and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to write.
    topic : str
        Tutorial page name, which is also the image subdirectory.
    name : str
        File stem.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    path = IMAGES / topic / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Software": None}, pil_kwargs={"optimize": True})
    plt.close(fig)
    size = path.stat().st_size
    if size > MAX_BYTES:
        logger.warning("%s is %d bytes (budget %d)", path, size, MAX_BYTES)
    else:
        logger.info("wrote %s (%d bytes)", path, size)
    return path
