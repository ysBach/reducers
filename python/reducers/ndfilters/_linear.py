"""Weighted convolution and normalized missing-data smoothing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._core import ndfilters as _core
from ._api import BoundaryMode
from ._validation import FilterArguments, _integer_index, validate_filter_arguments

FloatArray = NDArray[np.float32] | NDArray[np.float64]


@dataclass(frozen=True)
class KernelArguments:
    """Validated geometry and coefficients for one native convolution."""

    filtering: FilterArguments
    weights: NDArray[np.float64]
    origin: tuple[int, ...]
    min_count: int


def _kernel_arguments(
    array: ArrayLike,
    weights: ArrayLike,
    mode: BoundaryMode | tuple[BoundaryMode, ...],
    cval: float,
    origin: int | tuple[int, ...],
    *,
    normalized: bool = False,
    ignore_inf: bool = False,
    min_count: int = 1,
) -> KernelArguments:
    """Validate inputs before allocating native copies or returning empty arrays."""
    filtering = validate_filter_arguments(array, 1, mode, cval, min_count=1)
    if np.ma.isMaskedArray(weights):
        raise TypeError("masked kernel weights are not supported")
    kernel = np.asarray(weights)
    if kernel.dtype.kind not in "iuf":
        raise TypeError("weights must contain non-boolean real numbers")
    if kernel.ndim != filtering.array.ndim:
        raise ValueError("weights must have the same number of dimensions as array")
    if any(length == 0 for length in kernel.shape):
        raise ValueError("weights must have nonempty dimensions")
    with np.errstate(over="ignore", invalid="ignore"):
        kernel = np.require(kernel, dtype=np.float64, requirements=("C", "A"))
    if not np.isfinite(kernel).all():
        raise ValueError("weights must be finite and representable in float64")

    if isinstance(origin, Sequence) and not isinstance(origin, (str, bytes)):
        origins = tuple(origin)
        if len(origins) != kernel.ndim:
            raise ValueError("origin must have one entry per array dimension")
    else:
        origins = (origin,) * kernel.ndim
    origins = tuple(
        _integer_index(value, "origin entries must be integers, not booleans")
        for value in origins
    )
    if any(
        not 0 <= length // 2 + offset < length
        for length, offset in zip(kernel.shape, origins, strict=True)
    ):
        raise ValueError("origin must place the kernel center inside the kernel")

    if not isinstance(ignore_inf, (bool, np.bool_)):
        raise TypeError("ignore_inf must be a boolean")
    count = _integer_index(min_count, "min_count must be an integer, not a boolean")
    if normalized:
        if np.any(kernel < 0) or not np.any(kernel > 0):
            raise ValueError(
                "normalized weights must be nonnegative with at least one "
                "positive entry"
            )
        if not 1 <= count <= np.count_nonzero(kernel):
            raise ValueError(
                "min_count must be between 1 and the number of positive weights"
            )
    return KernelArguments(filtering, kernel, origins, count)


def convolve(
    array: ArrayLike,
    weights: ArrayLike,
    *,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Convolve an array with a finite, real N-D kernel.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    weights : array-like
        Finite real coefficients with as many dimensions as the input, each of
        nonzero length. The function supports odd, even, signed, and zero-sum
        kernels without normalization. Use singleton dimensions to leave axes
        unfiltered.
    mode : str or tuple of str, optional
        Boundary mode per input axis: `'reflect'`, `'constant'`,
        `'nearest'`, `'mirror'`, or `'wrap'`, as in `median_filter`. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Shift of the kernel center per axis. A scalar applies to every axis.
        The kernel center is the kernel element aligned with the output
        sample. Its index on each axis, the kernel center index, is
        ``c = weights.shape[axis] // 2 + origin[axis]``. It must lie inside
        the kernel. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New writable, C-contiguous array that owns its data, with the input
        shape and dtype.

    Notes
    -----
    Output ``i`` is the sum of ``weights[j] * array[i + c - j]`` over the
    kernel indices ``j``, with kernel center index ``c``. The boundary mode
    gives the padded samples beyond the array edges. Zero coefficients skip their
    samples, including NaN and infinity. A NaN under a nonzero coefficient
    makes that output NaN. Opposite weighted infinities produce NaN. An
    all-zero kernel returns positive zero.

    The sum uses compensated `float64` summation, which tracks the rounding
    error of each addition and adds the total error back. The result is cast
    once to the input dtype. If a product or the sum overflows, or a product
    underflows, the function computes the sum again with power-of-two
    scaling. This scaled sum can lose very small terms. Exact rounding is not
    guaranteed.
    """
    arguments = _kernel_arguments(array, weights, mode, cval, origin)
    filtering = arguments.filtering
    return _core.convolve(
        filtering.array,
        arguments.weights,
        filtering.mode,
        filtering.cval,
        arguments.origin,
        False,
        False,
        False,
        1,
    )


def correlate(
    array: ArrayLike,
    weights: ArrayLike,
    *,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Correlate an array with a finite, real N-D kernel.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    weights : array-like
        Finite real coefficients with as many dimensions as the input. The
        function supports signed, zero-sum, odd, and even kernels without
        normalization.
    mode : str or tuple of str, optional
        Boundary mode per input axis: `'reflect'`, `'constant'`,
        `'nearest'`, `'mirror'`, or `'wrap'`, as in `median_filter`. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Shift of the kernel center per axis, as in `convolve`. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New array that owns its data, with the input shape and dtype.

    Notes
    -----
    Output ``i`` is the sum of ``weights[j] * array[i + j - c]`` over the
    kernel indices ``j``. The kernel center is the kernel element aligned
    with the output sample. Its index on each axis, the kernel center index,
    is ``c = weights.shape[axis] // 2 + origin[axis]``. Numerical,
    zero-coefficient, and invalid-value rules follow `convolve`.
    """
    arguments = _kernel_arguments(array, weights, mode, cval, origin)
    filtering = arguments.filtering
    return _core.convolve(
        filtering.array,
        arguments.weights,
        filtering.mode,
        filtering.cval,
        arguments.origin,
        True,
        False,
        False,
        1,
    )


def nanconvolve(
    array: ArrayLike,
    weights: ArrayLike,
    *,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
    ignore_inf: bool = False,
    min_count: int = 1,
) -> FloatArray:
    """Smooth with a nonnegative kernel, omitting NaNs and normalizing weights.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    weights : array-like
        Finite nonnegative coefficients with as many dimensions as the input
        and at least one positive entry. The function rejects signed
        derivative kernels.
    mode : str or tuple of str, optional
        Boundary mode per input axis: `'reflect'`, `'constant'`,
        `'nearest'`, `'mirror'`, or `'wrap'`, as in `median_filter`. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype. A
        NaN `cval` is omitted. An infinite `cval` is omitted when `ignore_inf` is
        `True`. Default is `0.0`.
    origin : int or tuple of int, optional
        Shift of the kernel center per axis, as in `convolve`. Default is `0`.
    ignore_inf : bool, optional
        Also omit infinities when `True`. Default is `False`.
    min_count : int, optional
        Minimum number of retained samples with positive weight. Padded
        samples count toward `min_count` like other samples. Must lie between
        `1` and the number of positive weights. Default is `1`.

    Returns
    -------
    numpy.ndarray
        New array that owns its data, with the input shape and dtype. An
        output with fewer than `min_count` retained samples is the canonical
        quiet NaN (one fixed NaN bit pattern per dtype), with no warning.

    Notes
    -----
    Each output is the weighted sum of the retained samples divided by the
    sum of their weights. For example, weights ``[1, 1, 1]`` produce a mean,
    even on entirely finite input. Retained infinities of one sign produce
    that infinity. Opposing signs produce NaN. Window elements with zero
    weight never participate in values or counts.
    """
    arguments = _kernel_arguments(
        array,
        weights,
        mode,
        cval,
        origin,
        normalized=True,
        ignore_inf=ignore_inf,
        min_count=min_count,
    )
    filtering = arguments.filtering
    return _core.convolve(
        filtering.array,
        arguments.weights,
        filtering.mode,
        filtering.cval,
        arguments.origin,
        False,
        True,
        bool(ignore_inf),
        arguments.min_count,
    )


def nancorrelate(
    array: ArrayLike,
    weights: ArrayLike,
    *,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
    ignore_inf: bool = False,
    min_count: int = 1,
) -> FloatArray:
    """Apply normalized nonnegative correlation while omitting NaNs.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    weights : array-like
        Finite nonnegative coefficients with as many dimensions as the input
        and at least one positive entry.
    mode : str or tuple of str, optional
        Boundary mode per input axis: `'reflect'`, `'constant'`,
        `'nearest'`, `'mirror'`, or `'wrap'`, as in `median_filter`. Default
        is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype. A
        NaN `cval` is omitted. An infinite `cval` is omitted when `ignore_inf` is
        `True`. Default is `0.0`.
    origin : int or tuple of int, optional
        Shift of the kernel center per axis, as in `convolve`. Default is `0`.
    ignore_inf : bool, optional
        Omit infinities as well as NaNs when `True`. Default is `False`.
    min_count : int, optional
        Minimum number of retained samples with positive weight. Default is
        `1`.

    Returns
    -------
    numpy.ndarray
        New array that owns its data, with the input shape and dtype. An
        output with fewer than `min_count` retained samples is the canonical
        quiet NaN (one fixed NaN bit pattern per dtype).

    Notes
    -----
    Uses the orientation of `correlate` and the normalization, NaN omission,
    and `min_count` rules of `nanconvolve`. The function rejects signed
    kernels.
    """
    arguments = _kernel_arguments(
        array,
        weights,
        mode,
        cval,
        origin,
        normalized=True,
        ignore_inf=ignore_inf,
        min_count=min_count,
    )
    filtering = arguments.filtering
    return _core.convolve(
        filtering.array,
        arguments.weights,
        filtering.mode,
        filtering.cval,
        arguments.origin,
        True,
        True,
        bool(ignore_inf),
        arguments.min_count,
    )
