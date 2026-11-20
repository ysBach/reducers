"""Grey-scale morphology with flat structuring elements (window shapes with no weights).

Erosion is `min_filter`. The functions here use it and `max_filter`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._api import BoundaryMode, max_filter, min_filter
from ._validation import _normalize_window, validate_array

FloatArray = NDArray[np.float32] | NDArray[np.float64]


def grey_dilation(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Dilate: take the maximum over the window reversed along every axis.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Flat structuring element (a window shape with no weights) with as
        many dimensions as `array`. Nonzero entries select samples. Pass
        `size` or `footprint`, not both.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis, as in `median_filter`. Default is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Window shift per axis. A positive value moves the window toward higher
        indices, the reverse of `min_filter`, as in SciPy. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New array with the input shape and dtype.

    Notes
    -----
    Erosion needs no separate function: it is `min_filter`. This function
    matches `scipy.ndimage.grey_dilation` for flat structuring elements.
    To mirror the window, the function reverses the footprint along every axis
    and passes ``-origin`` to `max_filter`, or ``-origin - 1`` on an axis with
    an even window length, so that each mirrored offset is exactly the negated
    original offset. This is why a positive `origin` moves this window toward
    higher indices. NaNs propagate.
    """
    value = validate_array(array)
    shape, _, origins, _ = _normalize_window(size, footprint, origin, value.ndim)
    if footprint is not None:
        footprint = np.asarray(footprint)[(slice(None, None, -1),) * value.ndim]
    reflected = tuple(
        -shift - (1 - length % 2) for length, shift in zip(shape, origins, strict=True)
    )
    return max_filter(
        value, size, footprint=footprint, mode=mode, cval=cval, origin=reflected
    )


def grey_opening(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Open: erode (`min_filter`), then dilate (`grey_dilation`).

    Opening removes bright features smaller than the window.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Flat structuring element (a window shape with no weights) with as
        many dimensions as `array`. Nonzero entries select samples. Pass
        `size` or `footprint`, not both.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis, as in `median_filter`. Default is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Window shift per axis, used by the erosion and the dilation. A positive
        value moves the erosion window toward lower indices and the dilation
        window toward higher indices, as in SciPy. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New array with the input shape and dtype.

    Notes
    -----
    NaNs propagate. The boundary mode also applies to the intermediate erosion.
    """
    return grey_dilation(
        min_filter(
            array, size, footprint=footprint, mode=mode, cval=cval, origin=origin
        ),
        size,
        footprint=footprint,
        mode=mode,
        cval=cval,
        origin=origin,
    )


def grey_closing(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Close: dilate (`grey_dilation`), then erode (`min_filter`).

    Closing removes dark features smaller than the window.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Flat structuring element (a window shape with no weights) with as
        many dimensions as `array`. Nonzero entries select samples. Pass
        `size` or `footprint`, not both.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis, as in `median_filter`. Default is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Window shift per axis, used by the erosion and the dilation. A positive
        value moves the erosion window toward lower indices and the dilation
        window toward higher indices, as in SciPy. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New array with the input shape and dtype.

    Notes
    -----
    NaNs propagate. The boundary mode also applies to the intermediate dilation.
    """
    return min_filter(
        grey_dilation(
            array, size, footprint=footprint, mode=mode, cval=cval, origin=origin
        ),
        size,
        footprint=footprint,
        mode=mode,
        cval=cval,
        origin=origin,
    )


def white_tophat(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Return the input minus its grey opening: bright features smaller than the window.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Flat structuring element (a window shape with no weights) with as
        many dimensions as `array`. Nonzero entries select samples. Pass
        `size` or `footprint`, not both.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis, as in `median_filter`. Default is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Window shift per axis, used by the erosion and the dilation. A positive
        value moves the erosion window toward lower indices and the dilation
        window toward higher indices, as in SciPy. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New array with the input shape and dtype.

    Notes
    -----
    Useful for removing a smooth background under compact bright sources.
    Infinities can give NaN, for example ``inf - inf``. This top-hat is the
    morphological transform. For the disk-shaped smoothing kernel that Astropy
    calls a top-hat, use `kernels.tophat`.
    """
    value = validate_array(array)
    return value - grey_opening(
        value, size, footprint=footprint, mode=mode, cval=cval, origin=origin
    )


def black_tophat(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Return the grey closing minus the input: dark features smaller than the window.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Flat structuring element (a window shape with no weights) with as
        many dimensions as `array`. Nonzero entries select samples. Pass
        `size` or `footprint`, not both.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis, as in `median_filter`. Default is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Window shift per axis, used by the erosion and the dilation. A positive
        value moves the erosion window toward lower indices and the dilation
        window toward higher indices, as in SciPy. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New array with the input shape and dtype.

    Notes
    -----
    Infinities can give NaN, for example ``inf - inf``.
    """
    value = validate_array(array)
    return (
        grey_closing(
            value, size, footprint=footprint, mode=mode, cval=cval, origin=origin
        )
        - value
    )


def morphological_gradient(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Return dilation minus erosion (`grey_dilation` minus `min_filter`).

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Flat structuring element (a window shape with no weights) with as
        many dimensions as `array`. Nonzero entries select samples. Pass
        `size` or `footprint`, not both.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis, as in `median_filter`. Default is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Window shift per axis, used by the erosion and the dilation. A positive
        value moves the erosion window toward lower indices and the dilation
        window toward higher indices, as in SciPy. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New array with the input shape and dtype.

    Notes
    -----
    For a window with odd lengths that is symmetric through its center, and
    ``origin=0``, this is the range (maximum minus minimum) of each window.
    Otherwise the dilation reads the window mirrored through its center, so
    the two terms can read different samples. Infinities can give NaN, for
    example ``inf - inf``.
    """
    value = validate_array(array)
    return grey_dilation(
        value, size, footprint=footprint, mode=mode, cval=cval, origin=origin
    ) - min_filter(
        value, size, footprint=footprint, mode=mode, cval=cval, origin=origin
    )


def morphological_laplace(
    array: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    *,
    footprint: ArrayLike | None = None,
    mode: BoundaryMode | tuple[BoundaryMode, ...] = "reflect",
    cval: float = 0.0,
    origin: int | tuple[int, ...] = 0,
) -> FloatArray:
    """Return dilation plus erosion minus twice the input.

    Parameters
    ----------
    array : array-like
        Array with native-endian `float32` or `float64` dtype and at least one
        dimension. Views that are not C-contiguous, such as ``x[::2]``, are copied
        first. Other dtypes and byte orders raise `TypeError`, and unaligned arrays
        raise `ValueError`.
    size : int or tuple of int, optional
        Rectangular window size. Default is `3` when `footprint` is `None`.
    footprint : array-like, optional
        Flat structuring element (a window shape with no weights) with as
        many dimensions as `array`. Nonzero entries select samples. Pass
        `size` or `footprint`, not both.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'} or tuple, optional
        Boundary mode per axis, as in `median_filter`. Default is `'reflect'`.
    cval : float, optional
        Value of the padded samples when ``mode='constant'``, cast to the input dtype.
        Default is `0.0`.
    origin : int or tuple of int, optional
        Window shift per axis, used by the erosion and the dilation. A positive
        value moves the erosion window toward lower indices and the dilation
        window toward higher indices, as in SciPy. Default is `0`.

    Returns
    -------
    numpy.ndarray
        New array with the input shape and dtype.

    Notes
    -----
    Arithmetic uses the input dtype, as in SciPy. Results can differ from
    `scipy.ndimage.morphological_laplace` by rounding. Infinities can give NaN.
    """
    value = validate_array(array)
    return (
        grey_dilation(
            value, size, footprint=footprint, mode=mode, cval=cval, origin=origin
        )
        + min_filter(
            value, size, footprint=footprint, mode=mode, cval=cval, origin=origin
        )
        - 2 * value
    )
