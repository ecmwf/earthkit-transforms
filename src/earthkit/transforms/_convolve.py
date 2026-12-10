# Copyright 2026-, European Centre for Medium Range Weather Forecasts.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
from typing import Any, Literal, TypeVar

import xarray as xr
from earthkit.utils.array import array_namespace
from numpy.typing import ArrayLike

from earthkit.transforms import _tools, fourier
from earthkit.transforms._aggregate import how_label_rename

T = TypeVar("T", xr.DataArray, xr.Dataset)
BoundaryT = Literal["zeropad", "periodic"]
MethodT = Literal["auto", "direct", "fft"]

#: The combinations of method and boundary that are implemented.
_METHODS: tuple[tuple[str, str], ...] = (
    ("direct", "zeropad"),
    ("fft", "zeropad"),
    ("fft", "periodic"),
)


def convolve(dataarray: T, *_args, **kwargs) -> T:
    r"""Convolve an xarray.dataarray or xarray.dataset with a 1-D window along a dimension.

    Parameters
    ----------
    dataarray : xarray.DataArray | xarray.Dataset
        First input to the convolution.
    window : array_like
        Second input to the convolution, a 1-D kernel.
    dim : str
        Dimension along which to convolve the inputs.
    how_boundary : {"zeropad", "periodic"}, default: "zeropad"
        How the signal is extended where the window overhangs:

        - ``"zeropad"``: the signal is extended with zeros.
        - ``"periodic"``: the signal wraps around. A window longer than the signal wraps
          around too.
    how_method : {"auto", "direct", "fft"}, default: "auto"
        How the convolution is evaluated:

        - ``"auto"``: ``"fft"``, unless both inputs are non-float or ``dim`` is split
          over several dask chunks, in which case ``"direct"``.
        - ``"direct"``: implementation as a windowed dot product. Only available with
          ``how_boundary="zeropad"``. The output dtype follows the type promotion of the
          inputs, and ``NaN`` values propagate locally.
        - ``"fft"``: evaluated in the frequency domain via the convolution theorem, using
          :func:`earthkit.transforms.fourier.rfft` and
          :func:`earthkit.transforms.fourier.irfft`. Fastest for longer windows. Casts all
          inputs to float, spreads ``NaN`` values across the entire convolution axis, and
          needs ``dim`` to lie within a single dask chunk.
    how_label : str | None, default: None
        Label to append to the name of the variable in the convoluted object,
        default is nothing.

    Returns
    -------
    xarray.DataArray or xarray.Dataset (as provided)

    Notes
    -----
    For a signal :math:`f` of length :math:`n` and a window :math:`g` of length
    :math:`k`, the output along ``dim`` is the centered discrete convolution

    .. math::

        (f * g)_i = \sum_{j=0}^{k-1} g_j \, f_{i + s - j},
        \qquad s = \left\lfloor \frac{k - 1}{2} \right\rfloor,

    for :math:`i = 0, \dots, n - 1`. Note that signal and window indices run in
    opposite directions to obtain true convolution instead of cross-correlation.
    """
    return _tools.map_dataarrays(_convolve_dataarray, dataarray, *_args, **kwargs)


def _window_centre(size: int) -> int:
    """Return the index of the window element aligned with each output point, ``s`` in the docs."""
    return (size - 1) // 2


def _convolve_dataarray(
    dataarray: xr.DataArray,
    window: ArrayLike,
    dim: str,
    *,
    how_boundary: BoundaryT = "zeropad",
    how_method: MethodT = "auto",
    how_label: str | None = None,
) -> xr.DataArray:
    """Convolve a data array with a 1-D window along a single dimension, see :func:`convolve`."""
    if dim not in dataarray.dims:
        raise ValueError(f"dim={dim!r} not found in dataarray dimensions {dataarray.dims}")

    kernel = array_namespace(dataarray.data).asarray(window)
    if kernel.ndim != 1:
        raise ValueError(f"window must be 1-dimensional, got window.ndim={kernel.ndim}")
    if kernel.shape[0] == 0:
        raise ValueError("window must be non-empty")

    if how_method == "auto":
        # FFT is float-only and cannot operate along a dim split into multiple chunks
        is_float = dataarray.dtype.kind == "f" or kernel.dtype.kind == "f"
        is_multi_chunked = len(dataarray.chunksizes.get(dim, ())) > 1
        how_method = "fft" if is_float and not is_multi_chunked else "direct"
        if (how_method, how_boundary) not in _METHODS:
            raise RuntimeError(
                f"Unable to auto-select a method for input and boundary {how_boundary!r}. "
                "Please select a method and boundary combination explicitly."
            )

    if (how_method, how_boundary) not in _METHODS:
        available = ", ".join(f"{m!r} and {b!r}" for m, b in _METHODS)
        raise ValueError(
            f"Unsupported combination of method and boundary: {how_method!r} and {how_boundary!r}. "
            f"Available combinations are: {available}"
        )

    if how_method == "direct":
        convolved = _convolve_direct_zeropad(dataarray, kernel, dim)
    else:
        convolved = _convolve_fft(dataarray, kernel, dim, how_boundary)
    return how_label_rename(convolved, how_label=how_label)


def _convolve_direct_zeropad(dataarray: xr.DataArray, kernel: Any, dim: str) -> xr.DataArray:
    """Rolling dot product-based convolution with zero-padding at the boundary."""
    kernel_dim = f"__convolve_window_{dim}"
    # Reversing the window gives convolution instead of cross-correlation
    kernel_da = xr.DataArray(array_namespace(kernel).flip(kernel), dims=[kernel_dim])
    return (
        dataarray.rolling({dim: kernel.shape[0]}, center=True)
        .construct(kernel_dim, fill_value=dataarray.dtype.type(0))
        .dot(kernel_da, dim=kernel_dim)
    )


def _convolve_fft(dataarray: xr.DataArray, kernel: Any, dim: str, how_boundary: BoundaryT) -> xr.DataArray:
    """FFT-based convolution, with a zero-padded or periodic boundary.

    A transform of length ``n`` convolves periodically with period ``n``. Zero-padding uses a
    transform long enough that the two ends of the signal do not wrap round onto each other.
    """
    if dataarray.dtype.kind != "f" or kernel.dtype.kind != "f":
        warnings.warn("FFT-based convolution casts inputs to float")
    nsig, nker = dataarray.sizes[dim], kernel.shape[0]
    if how_boundary == "periodic":
        n = nsig
        kernel = _wrap_window(kernel, n)
    else:
        n = nsig + nker - 1

    # The frequency coordinate is not used, so a unit spacing avoids inferring it from the
    # coordinate along dim, which may be irregular, repeated or missing.
    freq_dim = f"__convolve_frequency_{dim}"
    transform = {"dim": dim, "n": n, "freq_dim": freq_dim, "sample_spacing": 1.0}
    spectrum = fourier.rfft(dataarray, **transform) * fourier.rfft(xr.DataArray(kernel, dims=[dim]), **transform)
    convolved = fourier.irfft(spectrum, freq_dim, n=n, output_dim=dim)

    start = _window_centre(nker)
    if how_boundary == "periodic":
        convolved = convolved.roll({dim: -start})
    else:
        convolved = convolved.isel({dim: slice(start, start + nsig)})
    # The transforms drop the coordinates along dim, so keep everything but the values of the input
    return dataarray.copy(data=convolved.transpose(*dataarray.dims).data)


def _wrap_window(kernel: Any, n: int) -> Any:
    """Wrap a window round onto ``n`` points, adding up the values that land on the same point.

    Periodic convolution with a window longer than the period is the same as periodic
    convolution with the wrapped window.
    """
    if kernel.shape[0] <= n:
        return kernel
    xp = array_namespace(kernel)
    padded = xp.concat([kernel, xp.zeros(-kernel.shape[0] % n, dtype=kernel.dtype)])
    return xp.sum(xp.reshape(padded, (-1, n)), axis=0)
