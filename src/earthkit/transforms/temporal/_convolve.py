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

import numpy as np
import xarray as xr
from earthkit.utils.decorators import format_handler
from numpy.typing import ArrayLike

from earthkit.transforms import _tools
from earthkit.transforms._convolve import MethodT, _window_centre
from earthkit.transforms._convolve import convolve as _convolve


@format_handler()
def convolve(
    dataarray: xr.Dataset | xr.DataArray,
    window: ArrayLike,
    time_dim: str | None = None,
    remove_partial_periods: bool = False,
    *,
    how_method: MethodT = "auto",
    how_label: str | None = None,
) -> xr.Dataset | xr.DataArray:
    """Centred convolution along the time dimension.

    This is a convenience wrapper around :func:`earthkit.transforms.convolve` which detects the
    time dimension automatically from the metadata of the data object. Time series are
    zero-padded at the boundaries.

    Parameters
    ----------
    dataarray : xarray.DataArray | xarray.Dataset
        First input to the convolution.
    window : array_like
        Second input to the convolution, a 1-D kernel.
    time_dim : str, optional
        Name of the time dimension, or coordinate, in the xarray object,
        default behaviour is to deduce time dimension from
        attributes of coordinates, then fall back to `"time"`.
    remove_partial_periods : bool, default: False
        If True, remove time steps affected by padding at the start and end.
    how_method : {"auto", "direct", "fft"}, default: "auto"
        How the convolution is evaluated, see :func:`earthkit.transforms.convolve`.
    how_label : str | None, default: None
        Label to append to the name of the variable in the convoluted object,
        default is nothing.

    Returns
    -------
    xarray.DataArray or xarray.Dataset (as provided)
    """
    if time_dim is None:
        time_dim = _tools.get_dim_key(dataarray, "t")
    result = _convolve(dataarray, window, time_dim, how_boundary="zeropad", how_method=how_method, how_label=how_label)
    if remove_partial_periods:
        # Output point i uses the input points from i + centre - (size - 1) to i + centre
        size = np.shape(window)[0]
        centre = _window_centre(size)
        result = result.isel({time_dim: slice(size - 1 - centre, result.sizes[time_dim] - centre)})
    return result
