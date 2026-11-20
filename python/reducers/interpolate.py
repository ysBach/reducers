"""Fill masked samples from nearby valid samples."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._core import ndfilters as _core
from .ndfilters._api import BoundaryMode
from .ndfilters._linear import KernelArguments, _kernel_arguments
from .ndfilters._validation import (
    _integer_index,
    _normalize_window,
    validate_array,
    validate_filter_arguments,
)

__all__ = ["fixpix"]


def fixpix(
    array: ArrayLike,
    mask: ArrayLike | None = None,
    *,
    method: Literal["linear", "median", "mean"] | None = None,
    priority: Sequence[SupportsIndex] | None = None,
    size: int | tuple[int, ...] | None = None,
    footprint: ArrayLike | None = None,
    kernel: ArrayLike | None = None,
    origin: int | tuple[int, ...] | None = None,
    mode: BoundaryMode | tuple[BoundaryMode, ...] | None = None,
    cval: float | None = None,
    ignore_inf: bool | None = None,
    min_count: int | None = None,
    copy: bool = True,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Repair masked pixels by linear interpolation or a local median or mean.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`. Input data are never modified.
    mask : array-like or None, optional
        Boolean or numeric array with exactly the same shape as `array`.
        Nonzero entries identify bad pixels. `None` means no bad pixels.
        NaNs and infinities in `array` are not automatically masked.
    method : str or None, optional
        Repair method: `'linear'`, `'median'`, or `'mean'`. `None` (default)
        selects `'mean'` when `kernel` is given and `'linear'` otherwise.
        `size` and `footprint` do not select a method: pass them with
        ``method='median'`` or ``method='mean'``.

        `'linear'` interpolates along the shortest run of masked pixels (see
        Notes). `'median'` uses the median of unmasked neighbors and computes
        it only at masked pixels.

        `'mean'` uses the mean of unmasked neighbors, like Astropy's
        ``interpolate_replace_nans``. A supplied `kernel` provides the weights.
    priority : sequence of int or None, optional
        Linear only: permutation of all axes, preferred axis first. A run
        is a group of consecutive masked pixels along one axis. `priority`
        breaks ties between equally short runs. Default is reversed axis
        order. The function rejects booleans, duplicate axes, and negative axes.
    size : int or tuple of int or None, optional
        Median and mean: positive window size, scalar or one entry per axis.
        `None` selects `3` unless `footprint` or `kernel` is given.
    footprint : array-like or None, optional
        Median and mean: window with as many dimensions as `array`. Nonzero
        entries select samples. Pass at most one of `size`, `footprint`, and
        `kernel`.
    kernel : array-like or None, optional
        Mean only: finite nonnegative weights with as many dimensions as
        `array`, for example ``kernels.gaussian(sigma=1.5, ndim=2)``. Element
        ``k`` weights the neighbor at offset ``k - c`` from the pixel, where
        ``c = kernel.shape[axis] // 2 + origin[axis]`` is the kernel center
        index, as in `nancorrelate`. `None` gives equal weights.
    origin : int or tuple of int or None, optional
        Median and mean: window shift per axis, as in `median_filter`.
        `None` selects `0`.
    mode : str or tuple of str or None, optional
        Median and mean: `'reflect'`, `'constant'`, `'nearest'`, `'mirror'`, or
        `'wrap'`, scalar or one per axis, as in `median_filter`. `None` selects
        `'reflect'`.
    cval : float or None, optional
        Median and mean: value of the padded samples when ``mode='constant'``, cast to
        the input dtype. `None` selects NaN, so padded samples are omitted.
    ignore_inf : bool or None, optional
        Median and mean: omit infinities when `True`. `None` selects `False`.
        NaNs and originally masked samples are always omitted.
    min_count : int or None, optional
        Median and mean: minimum number of retained samples in the window.
        A sample is retained when it is unmasked in the original mask and is
        not NaN (and not infinite with ``ignore_inf=True``). `None` selects
        `1`. A pixel with fewer than `min_count` retained samples becomes
        NaN. Padded samples count toward `min_count` like other samples.
    copy : bool, optional
        Default `True` always returns an independent copy. `False` permits
        returning ``np.asarray(array)`` when the mask is absent or empty.
        This can alias input storage and retain its layout and read-only flag.

        With bad pixels present, repair still returns a new array. This option
        never enables in-place repair.

    Returns
    -------
    numpy.ndarray
        Same shape and dtype as `array`. Unmasked pixels are unchanged.
        The output owns its data and is writable and C-contiguous, except
        when ``copy=False`` returns the input without repair.

    Notes
    -----
    The function validates all options even when no pixels need repair. An option that
    does not apply to the chosen method raises `ValueError` unless it is `None`.

    Linear repair follows ``astroimred.fixpix``. It selects the shortest run
    of the original mask through each masked pixel. It draws a straight line
    between the unmasked pixels at the two ends of that run and writes the
    whole run. Where two selected runs cross, the run written last in C
    (row-major) order sets the shared pixel. A run at the array edge has an
    unmasked pixel at one end only. It uses that pixel as both ends, so the
    run copies its value (``-0.0`` becomes ``+0.0``). A selected run that
    fills the whole axis has no unmasked end. It stays unchanged, and the
    function does not try a run along another axis.

    Position ``k`` (1 to ``L``) of a run of ``L`` pixels with end values
    ``a`` and ``b`` gets ``(b - a) / (L + 1) * k + a``, computed in `float64`
    in this order and cast once to the input dtype. A nonfinite end value or
    an overflow of ``b - a`` can give NaN or infinity in the run.

    Median repair uses only original unmasked samples: repaired values never
    feed another repair. When the number of retained samples is even, the
    median uses the same overflow-safe midpoint and signed-zero ordering as
    ``nanmedian_filter()``.

    Mean repair also uses only original unmasked samples. It divides each
    weighted sum by the sum of the weights of the retained samples. At each
    masked pixel, the result equals ``nancorrelate()`` of the data with masked
    pixels set to NaN, when both functions get the same option values. The
    defaults differ: `cval` is NaN in `fixpix` and `0.0` in `nancorrelate`.
    For a symmetric kernel this is Astropy's ``interpolate_replace_nans``
    with an explicit mask.

    Mean repair evaluates only masked pixels. Its cost scales with the number
    of bad pixels rather than the image size. The averages omit unmasked NaNs,
    but those pixels stay NaN in the output.
    Include them in `mask` (for example ``mask | np.isnan(array)``) to repair them.

    Before it releases the GIL, native repair copies the input data and
    records the positions of the masked pixels. Changes to the inputs from
    other threads during input conversion or this copy are not supported.
    """
    value = validate_array(array)
    if method is None:
        method = "linear" if kernel is None else "mean"
    if not isinstance(method, str) or method not in ("linear", "median", "mean"):
        raise ValueError("method must be 'linear', 'median', or 'mean'")
    if not isinstance(copy, (bool, np.bool_)):
        raise TypeError("copy must be a boolean")
    options = {
        "priority": (priority, ("linear",)),
        "size": (size, ("median", "mean")),
        "footprint": (footprint, ("median", "mean")),
        "kernel": (kernel, ("mean",)),
        "origin": (origin, ("median", "mean")),
        "mode": (mode, ("median", "mean")),
        "cval": (cval, ("median", "mean")),
        "ignore_inf": (ignore_inf, ("median", "mean")),
        "min_count": (min_count, ("median", "mean")),
    }
    for name, (option, methods) in options.items():
        if option is not None and method not in methods:
            allowed = " or ".join(repr(entry) for entry in methods)
            raise ValueError(f"{name} requires method={allowed}")
    if ignore_inf is not None and not isinstance(ignore_inf, (bool, np.bool_)):
        raise TypeError("ignore_inf must be a boolean")
    arguments = None
    kernel_arguments: KernelArguments | None = None
    axes = tuple(range(value.ndim - 1, -1, -1))
    if method == "linear":
        if priority is not None:
            if isinstance(priority, (str, bytes)):
                raise TypeError("priority must be a sequence of integer axes")
            try:
                axes = tuple(
                    _integer_index(
                        axis, "priority entries must be integers, not booleans"
                    )
                    for axis in priority
                )
            except TypeError:
                raise TypeError("priority must be a sequence of integer axes") from None
            if len(axes) != value.ndim or set(axes) != set(range(value.ndim)):
                raise ValueError("priority must contain every array axis exactly once")
    elif method == "median":
        arguments = validate_filter_arguments(
            value,
            size,
            "reflect" if mode is None else mode,
            np.nan if cval is None else cval,
            footprint=footprint,
            origin=0 if origin is None else origin,
            min_count=1 if min_count is None else min_count,
            normalize_array=False,
        )
    else:
        if kernel is None:
            shape, selected, _, _ = _normalize_window(size, footprint, 0, value.ndim)
            weights = (
                np.ones(shape)
                if selected is None
                else np.reshape(np.asarray(selected, dtype=np.float64), shape)
            )
        elif size is not None or footprint is not None:
            raise ValueError("pass at most one of size, footprint, and kernel")
        else:
            weights = kernel
        # Validate kernel and options exactly as ``nancorrelate()`` does, even
        # when nothing needs repair. Only the number of dimensions and the dtype
        # of the probe matter.
        kernel_arguments = _kernel_arguments(
            value[tuple(slice(0, 1) for _ in range(value.ndim))],
            weights,
            "reflect" if mode is None else mode,
            np.nan if cval is None else cval,
            0 if origin is None else origin,
            normalized=True,
            ignore_inf=bool(ignore_inf),
            min_count=1 if min_count is None else min_count,
        )
    bad = None
    if mask is not None:
        if np.ma.isMaskedArray(mask):
            raise TypeError("masked arrays are not supported as masks")
        bad = np.asarray(mask)
        if bad.shape != value.shape:
            raise ValueError("mask must have the same shape as array")
        if bad.dtype.kind not in "buifc":
            raise TypeError("mask must have a boolean or numeric dtype")
    if bad is None or not np.any(bad):
        return value.copy(order="C") if copy else value
    # Read bytes in Rust: noncanonical true bytes in bool views are not valid
    # Rust bool representations. Normalize only after the no-repair return.
    bad = np.ascontiguousarray(bad, dtype=np.bool_).view(np.uint8)
    if kernel_arguments is not None:
        return _core.fixpix_mean(
            value,
            bad,
            kernel_arguments.weights,
            kernel_arguments.filtering.mode,
            kernel_arguments.filtering.cval,
            kernel_arguments.origin,
            bool(ignore_inf),
            kernel_arguments.min_count,
        )
    if arguments is not None:
        return _core.fixpix_median(
            value,
            bad,
            arguments.size,
            arguments.footprint,
            arguments.origin,
            arguments.mode,
            arguments.cval,
            bool(ignore_inf),
            arguments.min_count,
        )
    return _core.fixpix(value, bad, axes)
