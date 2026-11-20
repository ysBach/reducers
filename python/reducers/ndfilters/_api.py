"""Public Python filtering API."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._core import ndfilters as _core
from ._validation import FilterArguments, _integer_index, validate_filter_arguments

BoundaryMode = Literal["reflect", "constant", "nearest", "mirror", "wrap"]


def _window_filter(
    kind: str,
    arguments: FilterArguments,
    *,
    ignore_inf: bool | None = None,
    parameter: int = 0,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Run one native window reduction; `ignore_inf=None` propagates NaN."""
    return _core.window_filter(
        arguments.array,
        kind,
        arguments.size,
        arguments.footprint,
        arguments.origin,
        arguments.mode,
        arguments.cval,
        ignore_inf is not None,
        bool(ignore_inf),
        arguments.min_count,
        parameter,
    )


def _separable(method: object) -> bool:
    """Return whether `method` selects the separable mean."""
    if not isinstance(method, str) or method not in ("direct", "separable"):
        raise ValueError("method must be 'direct' or 'separable'")
    return method == "separable"


def _validate_method(method: object, allowed: tuple[str, ...]) -> None:
    """Reject non-string or unsupported algorithm choices before native dispatch."""
    if not isinstance(method, str) or method not in allowed:
        raise ValueError(f"method must be one of {allowed}")


def _median_kind(method: object, arguments: FilterArguments) -> str:
    """Return the native median kind for `method`, rejecting unsupported windows."""
    _validate_method(method, ("direct", "sortnet", "histogram"))
    if method == "histogram" and arguments.footprint is not None:
        raise ValueError("method='histogram' requires size, not footprint")
    return {
        "direct": "median",
        "sortnet": "median_network",
        "histogram": "median_histogram",
    }[str(method)]


def _separable_mean(
    arguments: FilterArguments, *, ignore_inf: bool | None
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Average rectangular windows one axis at a time with equal weights."""
    if (
        arguments.footprint is not None
        or any(arguments.origin)
        or any(length % 2 == 0 for length in arguments.size)
    ):
        raise ValueError("method='separable' needs an odd size, no footprint, origin 0")
    return _core.separable_smooth(
        arguments.array,
        tuple(range(arguments.array.ndim)),
        [[1.0] * length for length in arguments.size],
        arguments.mode,
        arguments.cval,
        ignore_inf is not None,
        bool(ignore_inf),
        arguments.min_count,
    )


def median_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    method: Literal["direct", "sortnet", "histogram"] = "direct",
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional median filter.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, in array indices. A positive value moves the
        window toward lower indices, as in SciPy. `0` centers odd windows and
        puts the extra window element of even windows on the lower-index side.
        Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges. A scalar broadcasts to every axis. Default is `'reflect'`. The
        names and rules match ``scipy.ndimage``. For the input ``a b c d``, with
        ``|`` at the array edges:

        - `'reflect'` mirrors about the edge: ``d c b a | a b c d | d c b a``.
        - `'mirror'` mirrors about the edge sample: ``d c b | a b c d | c b a``.
        - `'nearest'` repeats the edge sample: ``a a a | a b c d | d d d``.
        - `'wrap'` repeats the array: ``a b c d | a b c d | a b c d``.
        - `'constant'` uses ``k`` = `cval`: ``k k k | a b c d | k k k``.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    method : {'direct', 'sortnet', 'histogram'}, optional
        `'direct'` (default) selects each window's median independently.
        `'sortnet'` uses an exact comparator network (a fixed sequence of
        compare-and-swap steps that does not depend on the data) with the same
        results, including even windows, footprints, and shifted origins.
        `'histogram'` slides a histogram of sample ranks with the same
        results. It requires `size` and rejects `footprint`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype.

    Notes
    -----
    NaNs propagate. Infinities participate in the median. An even number of
    samples gives the midpoint of the two middle values. SciPy's
    `median_filter` returns the upper one instead.

    `'sortnet'` preserves the direct method's numerical semantics. Along the
    last axis, it processes each run of consecutive outputs whose windows lie
    fully inside the array together, and stores the samples of all windows in
    that run. This can need more memory than `'direct'`.

    `'histogram'` also preserves these semantics. It splits the output into
    rectangular blocks. Once for each block, it sorts the input samples that
    the block's windows read. Then it updates a histogram of their ranks as the
    window moves. Its cost per output is proportional to the number of window
    elements divided by the largest window length, for example `2 * k`
    updates for a `k x k` window. No method is fastest for every window.
    """
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=1
    )
    return _window_filter(_median_kind(method, arguments), arguments)


def nanmedian_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    ignore_inf: bool = False,
    min_count: int = 1,
    method: Literal["direct", "sortnet", "histogram"] = "direct",
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional median filter while omitting NaN values.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype. A
        NaN `cval` is omitted. An infinite `cval` is omitted when `ignore_inf` is
        `True`. Default is `0.0`.
    ignore_inf : bool, optional
        Omit positive and negative infinity when `True`. Default is `False`.
    min_count : int, optional
        Minimum number of retained samples required for a result. Retained
        samples are the samples in the window that are not omitted. Default is
        `1`.
    method : {'direct', 'sortnet', 'histogram'}, optional
        `'direct'` (default) selects each window's median independently.
        `'sortnet'` uses an exact comparator network (a fixed sequence of
        compare-and-swap steps that does not depend on the data) with the same
        omission rules and results, including footprints and shifted origins.
        `'histogram'` slides a histogram of sample ranks with the same
        omission rules and results. It requires `size` and rejects
        `footprint`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype. Positions with fewer than `min_count` retained
        samples contain canonical NaN (bit pattern ``0x7fc00000`` for
        `float32`, ``0x7ff8000000000000`` for `float64`).

    Notes
    -----
    This function always omits NaNs. Padded samples count toward `min_count`
    like other samples. It is not a drop-in SciPy replacement.
    SciPy's median filter does not expose these omission semantics.
    All methods apply the same `min_count`, midpoint, and signed-zero rules.
    `'sortnet'` needs extra working memory where consecutive windows along the
    last axis lie fully inside the array. `'histogram'` cost per output is
    proportional to the number of window elements divided by the largest
    window length. No method is fastest for every window.
    """
    if not isinstance(ignore_inf, (bool, np.bool_)):
        raise TypeError("ignore_inf must be a boolean")
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=min_count
    )
    return _window_filter(
        _median_kind(method, arguments), arguments, ignore_inf=bool(ignore_inf)
    )


def mean_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    method: Literal["direct", "separable", "boxcar"] = "direct",
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional mean filter.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.

    method : {'direct', 'separable', 'boxcar'}, optional
        `'direct'` (default) averages each window in one pass with compensated
        summation (Neumaier's method, which keeps a running correction for
        rounding error).
        `'separable'` averages one axis at a time, costing about the sum of the
        window lengths per pixel instead of their product. It needs an odd
        `size`, no `footprint`, and `origin=0`, and can differ from `'direct'` in
        the last bits.
        `'boxcar'` uses exact rolling sums and rounds the finite mean once to
        the input dtype. It accepts even `size` and shifted `origin`, but no
        `footprint`. Results can differ from `'direct'` in the last bits.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype.

    Notes
    -----
    NaNs propagate only to windows containing them. Infinities of one sign
    produce that infinity. Opposite signs produce canonical NaN (bit pattern
    ``0x7fc00000`` for `float32`, ``0x7ff8000000000000`` for `float64`). With
    `method='direct'`, finite values are summed in `float64` with compensated
    summation, with one final cast to the input dtype. If the `float64` sum
    overflows, the filter sums again with every value divided by a power of
    two. Values that become subnormal after this division can lose precision.
    Exact rounding is not guaranteed. Zero sums are `+0.0`.

    For finite input with `size`, every `method` matches
    ``scipy.ndimage.uniform_filter`` up to rounding. `'direct'` evaluates each
    window independently in C order. `'boxcar'` stores two exact sums and two
    count records per input element. A count record holds the numbers of
    finite, NaN, positive-infinite, and negative-infinite samples. Each exact
    sum uses more 64-bit words when the input spans a wider range of binary
    exponents or the window has more elements. Neither method is universally
    faster. Results for each method are independent of thread count.
    """
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=1
    )
    _validate_method(method, ("direct", "separable", "boxcar"))
    if method == "separable":
        return _separable_mean(arguments, ignore_inf=None)
    if method == "boxcar" and arguments.footprint is not None:
        raise ValueError("method='boxcar' requires size, not footprint")
    return _window_filter("mean_rolling" if method == "boxcar" else "mean", arguments)


def nanmean_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    ignore_inf: bool = False,
    min_count: int = 1,
    method: Literal["direct", "separable", "boxcar"] = "direct",
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional mean filter while omitting NaN values.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype. A
        NaN `cval` is omitted. An infinite `cval` is omitted when `ignore_inf` is
        `True`. Default is `0.0`.
    ignore_inf : bool, optional
        Omit positive and negative infinity when `True`. Default is `False`.
    min_count : int, optional
        Minimum number of retained samples required for a result. Retained
        samples are the samples in the window that are not omitted. Default is
        `1`.

    method : {'direct', 'separable', 'boxcar'}, optional
        `'direct'` (default) averages each window in one pass with compensated
        summation (Neumaier's method, which keeps a running correction for
        rounding error).
        `'separable'` averages one axis at a time, costing about the sum of the
        window lengths per pixel instead of their product. It needs an odd
        `size`, no `footprint`, and `origin=0`, and can differ from `'direct'` in
        the last bits.
        `'boxcar'` uses exact rolling sums and rounds the retained finite mean
        once to the input dtype. It accepts even `size` and shifted `origin`,
        but no `footprint`. Results can differ from `'direct'` in the last bits.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype. Positions with fewer than `min_count` retained
        samples contain canonical NaN (bit pattern ``0x7fc00000`` for
        `float32`, ``0x7ff8000000000000`` for `float64`).

    Notes
    -----
    NaNs are always omitted. A window with fewer than `min_count` retained
    samples gives NaN without a warning. Retained infinities of one sign
    produce that infinity. Opposite signs produce canonical NaN. Padded samples
    count toward `min_count` like other samples. Accumulation, rounding,
    memory, and computational cost follow `mean_filter`. Finite bad pixels,
    such as hot pixels (always bright) and dead pixels (no response), are
    retained. Set them to NaN to omit them.
    """
    if not isinstance(ignore_inf, (bool, np.bool_)):
        raise TypeError("ignore_inf must be a boolean")
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=min_count
    )
    _validate_method(method, ("direct", "separable", "boxcar"))
    if method == "separable":
        return _separable_mean(arguments, ignore_inf=bool(ignore_inf))
    if method == "boxcar" and arguments.footprint is not None:
        raise ValueError("method='boxcar' requires size, not footprint")
    return _window_filter(
        "mean_rolling" if method == "boxcar" else "mean",
        arguments,
        ignore_inf=bool(ignore_inf),
    )


def min_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional minimum filter.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype.

    Notes
    -----
    NaNs propagate as canonical NaN (bit pattern ``0x7fc00000`` for `float32`,
    ``0x7ff8000000000000`` for `float64`) only to windows containing them.
    Infinities participate. Extrema use total ordering, with `-0.0` below
    `+0.0`, so a minimum over both signed zeros is `-0.0`.
    """
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=1
    )
    return _window_filter("min", arguments)


def max_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional maximum filter.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype.

    Notes
    -----
    NaNs propagate as canonical NaN (bit pattern ``0x7fc00000`` for `float32`,
    ``0x7ff8000000000000`` for `float64`) only to windows containing them.
    Infinities participate. Extrema use total ordering, with `-0.0` below
    `+0.0`, so a maximum over both signed zeros is `+0.0`.
    """
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=1
    )
    return _window_filter("max", arguments)


def nanmin_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    ignore_inf: bool = False,
    min_count: int = 1,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional minimum filter while omitting NaN values.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype. A
        NaN `cval` is omitted. An infinite `cval` is omitted when `ignore_inf` is
        `True`. Default is `0.0`.
    ignore_inf : bool, optional
        Omit positive and negative infinity when `True`. Default is `False`.
    min_count : int, optional
        Minimum number of retained samples required for a result, between `1`
        and the number of window elements. Retained samples are the samples in
        the window that are not omitted. Default is `1`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype. Positions with fewer than `min_count` retained
        samples contain canonical NaN (bit pattern ``0x7fc00000`` for
        `float32`, ``0x7ff8000000000000`` for `float64`).

    Notes
    -----
    NaNs are always omitted. Retained infinities participate. Extrema use total
    ordering, with `-0.0` below `+0.0`, so a minimum over both signed zeros is
    `-0.0`. Padded samples count toward `min_count` like other samples.
    """
    if not isinstance(ignore_inf, (bool, np.bool_)):
        raise TypeError("ignore_inf must be a boolean")
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=min_count
    )
    return _window_filter("min", arguments, ignore_inf=bool(ignore_inf))


def nanmax_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    ignore_inf: bool = False,
    min_count: int = 1,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional maximum filter while omitting NaN values.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype. A
        NaN `cval` is omitted. An infinite `cval` is omitted when `ignore_inf` is
        `True`. Default is `0.0`.
    ignore_inf : bool, optional
        Omit positive and negative infinity when `True`. Default is `False`.
    min_count : int, optional
        Minimum number of retained samples required for a result, between `1`
        and the number of window elements. Retained samples are the samples in
        the window that are not omitted. Default is `1`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype. Positions with fewer than `min_count` retained
        samples contain canonical NaN (bit pattern ``0x7fc00000`` for
        `float32`, ``0x7ff8000000000000`` for `float64`).

    Notes
    -----
    NaNs are always omitted. Retained infinities participate. Extrema use total
    ordering, with `-0.0` below `+0.0`, so a maximum over both signed zeros is
    `+0.0`. Padded samples count toward `min_count` like other samples.
    """
    if not isinstance(ignore_inf, (bool, np.bool_)):
        raise TypeError("ignore_inf must be a boolean")
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=min_count
    )
    return _window_filter("max", arguments, ignore_inf=bool(ignore_inf))


def var_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    ddof: int = 0,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional variance filter.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    ddof : int, optional
        Degrees of freedom. The variance divisor is ``n - ddof``, where ``n`` is
        the number of samples in the window. A nonnegative integer, not `bool`.
        Default is `0`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype. Windows containing NaN or infinity, or with
        sample count less than or equal to `ddof`, contain canonical NaN (bit
        pattern ``0x7fc00000`` for `float32`, ``0x7ff8000000000000`` for
        `float64`).

    Raises
    ------
    TypeError
        If `ddof` is a boolean or ``operator.index(ddof)`` raises `TypeError`.
    ValueError
        If `ddof` is negative.
    OverflowError
        If `ddof` exceeds ``np.iinfo(np.uintp).max``.

    Notes
    -----
    Finite values use stable `float64` accumulation with one final cast to the
    input dtype. Padded samples count toward ``n`` like other samples. NaNs and
    infinities affect only windows containing them. The result measures local
    scatter, including spatial structure. It is not a measurement-noise
    estimate. A variance
    outside the output dtype's range can overflow.
    """
    arguments = validate_filter_arguments(
        array,
        size,
        mode,
        cval,
        footprint=footprint,
        origin=origin,
        min_count=1,
        ddof=ddof,
    )
    return _window_filter("var", arguments, parameter=arguments.ddof)


def std_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    ddof: int = 0,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional standard deviation filter.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    ddof : int, optional
        Degrees of freedom. The variance divisor is ``n - ddof`` before the
        square root, where ``n`` is the number of samples in the window. A
        nonnegative integer, not `bool`. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype. Windows containing NaN or infinity, or with
        sample count less than or equal to `ddof`, contain canonical NaN (bit
        pattern ``0x7fc00000`` for `float32`, ``0x7ff8000000000000`` for
        `float64`).

    Raises
    ------
    TypeError
        If `ddof` is a boolean or ``operator.index(ddof)`` raises `TypeError`.
    ValueError
        If `ddof` is negative.
    OverflowError
        If `ddof` exceeds ``np.iinfo(np.uintp).max``.

    Notes
    -----
    Finite values use stable `float64` accumulation with one final cast to the
    input dtype. Padded samples count toward ``n`` like other samples. NaNs and
    infinities affect only windows containing them. The result measures local
    scatter, including spatial structure. It is not a measurement-noise
    estimate. A standard
    deviation outside the output dtype's range can overflow.
    """
    arguments = validate_filter_arguments(
        array,
        size,
        mode,
        cval,
        footprint=footprint,
        origin=origin,
        min_count=1,
        ddof=ddof,
    )
    return _window_filter("std", arguments, parameter=arguments.ddof)


def nanvar_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    ddof: int = 0,
    ignore_inf: bool = False,
    min_count: int = 1,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional variance filter while omitting NaN values.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype. A
        NaN `cval` is omitted. An infinite `cval` is omitted when `ignore_inf` is
        `True`. Default is `0.0`.
    ddof : int, optional
        Degrees of freedom. The variance divisor is ``n - ddof``, where ``n`` is
        the number of retained samples (samples in the window that are not
        omitted). A nonnegative integer, not `bool`. Default is `0`.
    ignore_inf : bool, optional
        Omit positive and negative infinity when `True`. Default is `False`.
    min_count : int, optional
        Minimum number of retained samples required for a result, between `1`
        and the number of window elements. Default is `1`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype. Windows retaining infinity, fewer than
        `min_count` samples, or a sample count less than or equal to `ddof`,
        contain canonical NaN (bit pattern ``0x7fc00000`` for `float32`,
        ``0x7ff8000000000000`` for `float64`).

    Raises
    ------
    TypeError
        If `ddof` is a boolean or ``operator.index(ddof)`` raises `TypeError`.
    ValueError
        If `ddof` is negative.
    OverflowError
        If `ddof` exceeds ``np.iinfo(np.uintp).max``.

    Notes
    -----
    NaNs are always omitted. Finite values use stable `float64` accumulation
    with one final cast to the input dtype. Padded samples count toward
    `min_count` and ``n`` like other samples. The result measures local
    scatter, including spatial structure. It is not a measurement-noise
    estimate.
    A variance outside the output dtype's range can overflow.
    """
    if not isinstance(ignore_inf, (bool, np.bool_)):
        raise TypeError("ignore_inf must be a boolean")
    arguments = validate_filter_arguments(
        array,
        size,
        mode,
        cval,
        footprint=footprint,
        origin=origin,
        min_count=min_count,
        ddof=ddof,
    )
    return _window_filter(
        "var", arguments, ignore_inf=bool(ignore_inf), parameter=arguments.ddof
    )


def nanstd_filter(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    ddof: int = 0,
    ignore_inf: bool = False,
    min_count: int = 1,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Apply an N-dimensional standard deviation filter while omitting NaNs.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Use it for
        disks, rings, or other non-rectangular windows, for example
        ``kernels.tophat(radius=2, ndim=2)``. Pass `size` or `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. A scalar broadcasts to every axis. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype. A
        NaN `cval` is omitted. An infinite `cval` is omitted when `ignore_inf` is
        `True`. Default is `0.0`.
    ddof : int, optional
        Degrees of freedom. The variance divisor is ``n - ddof`` before the
        square root, where ``n`` is the number of retained samples (samples in
        the window that are not omitted). A nonnegative integer, not `bool`.
        Default is `0`.
    ignore_inf : bool, optional
        Omit positive and negative infinity when `True`. Default is `False`.
    min_count : int, optional
        Minimum number of retained samples required for a result, between `1`
        and the number of window elements. Default is `1`.

    Returns
    -------
    numpy.ndarray
        New writable, aligned, C-contiguous array that owns its data, with the
        input shape and dtype. Windows retaining infinity, fewer than
        `min_count` samples, or a sample count less than or equal to `ddof`,
        contain canonical NaN (bit pattern ``0x7fc00000`` for `float32`,
        ``0x7ff8000000000000`` for `float64`).

    Raises
    ------
    TypeError
        If `ddof` is a boolean or ``operator.index(ddof)`` raises `TypeError`.
    ValueError
        If `ddof` is negative.
    OverflowError
        If `ddof` exceeds ``np.iinfo(np.uintp).max``.

    Notes
    -----
    NaNs are always omitted. Finite values use stable `float64` accumulation
    with one final cast to the input dtype. Padded samples count toward
    `min_count` and ``n`` like other samples. The result measures local
    scatter, including spatial structure. It is not a measurement-noise
    estimate.
    A standard deviation outside the output dtype's range can overflow.
    """
    if not isinstance(ignore_inf, (bool, np.bool_)):
        raise TypeError("ignore_inf must be a boolean")
    arguments = validate_filter_arguments(
        array,
        size,
        mode,
        cval,
        footprint=footprint,
        origin=origin,
        min_count=min_count,
        ddof=ddof,
    )
    return _window_filter(
        "std", arguments, ignore_inf=bool(ignore_inf), parameter=arguments.ddof
    )


def rank_filter(
    array: ArrayLike,
    rank: int,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    origin: int | tuple[int, ...] = 0,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    method: Literal["direct", "histogram"] = "direct",
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Return the value of a given rank in each sorted window.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    rank : int
        Zero-based position in ascending order. `0` is the minimum. Negative
        values count from the maximum (`-1`), as in SciPy. It must satisfy
        ``-n <= rank < n``, where `n` is the number of window elements.
    size : int or tuple of int, optional
        Rectangular window size. A scalar broadcasts to every axis. A tuple
        has one entry per axis. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Window with as many dimensions as `array`. The function uses positions where
        `footprint` is nonzero. Pass `size` or
        `footprint`, not both.
    origin : int or tuple of int, optional
        Window shift per axis, as in `median_filter`. Default is `0`.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis. It sets the padded samples beyond the array
        edges, as in `median_filter`. Default is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input
        dtype. Default is `0.0`.
    method : {'direct', 'histogram'}, optional
        `'direct'` (default) selects each window's value independently.
        `'histogram'` slides a histogram of sample ranks with the same
        results, as in `median_filter`. It requires `size` and rejects
        `footprint`.

    Returns
    -------
    numpy.ndarray
        New C-contiguous array that owns its data, with the input shape and dtype.

    Notes
    -----
    NaNs propagate. Ordering is total: `-0.0` sorts before `+0.0`, matching
    `min_filter` and `max_filter`. There is no NaN-omitting rank filter: after
    omission the sample count varies, so a fixed rank has no stable meaning.
    `nanmin_filter`, `nanmax_filter`, `nanmedian_filter`, and
    `nanpercentile_filter` cover the rank-like statistics.
    """
    position = _integer_index(rank, "rank must be an integer, not a boolean")
    arguments = validate_filter_arguments(
        array, size, mode, cval, footprint=footprint, origin=origin, min_count=1
    )
    if not -arguments.count <= position < arguments.count:
        raise ValueError("rank must satisfy -n <= rank < n for n window elements")
    _validate_method(method, ("direct", "histogram"))
    if method == "histogram" and arguments.footprint is not None:
        raise ValueError("method='histogram' requires size, not footprint")
    return _window_filter(
        "rank_histogram" if method == "histogram" else "rank",
        arguments,
        parameter=position % arguments.count,
    )
