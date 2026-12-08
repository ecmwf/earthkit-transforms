# Copyright 2024-, European Centre for Medium Range Weather Forecasts.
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

"""Ranking of the values of earthkit data objects along time."""

import numpy as np
import xarray as xr
from earthkit.utils.decorators import format_handler

from earthkit.transforms import _tools


@format_handler()
@_tools.time_dim_decorator
def rank(
    dataarray: xr.Dataset | xr.DataArray,
    time_dim: str | None = None,
    frequency: str | None = None,
    ascending: bool = False,
    tolerance: float = 0.0,
) -> xr.Dataset | xr.DataArray:
    """Rank each time step among all time steps, for example to find records.

    The rank of a value is one more than the number of values that are higher than it, so
    that the highest value has rank 1 and equal values share a rank: the values 3, 5, 5, 1
    have the ranks 3, 1, 1, 4.

    Parameters
    ----------
    dataarray : xarray.DataArray | xarray.Dataset
        Data to rank along the time dimension. Any other dimension is ranked independently,
        so that gridded data gives the rank of each time step at each grid point.
    time_dim : str, optional
        Name of the time dimension. If not provided, it is detected from the data.
    frequency : str, optional
        Rank each time step among the time steps of the same calendar period only, e.g.
        `month` to rank each month among the same months of all years. Accepts the
        datetime components supported by xarray, such as `month`, `season` or `dayofyear`.
        Default is to rank each time step among all time steps.
    ascending : bool, optional
        If True, rank 1 is the lowest value instead of the highest. Default is False.
    tolerance : float, optional
        Values that differ by less than `tolerance` are tied: a value only counts as higher
        than another if it is higher by at least `tolerance`. Default is 0, where only equal
        values are tied.

    Returns
    -------
    xarray.DataArray | xarray.Dataset
        The rank of each time step, with the dimensions and coordinates of the data but
        without its attributes. Missing values have no rank and are not ranked against.

    """
    if isinstance(dataarray, xr.Dataset):
        return dataarray.map(
            lambda variable: (
                rank(variable, time_dim=time_dim, frequency=frequency, ascending=ascending, tolerance=tolerance)
                if time_dim in variable.dims
                else variable
            )
        )
    if frequency is not None:
        groups = dataarray.groupby(f"{time_dim}.{frequency}")
        return groups.map(rank, time_dim=time_dim, ascending=ascending, tolerance=tolerance)

    ranks = xr.apply_ufunc(
        _rank,
        dataarray,
        kwargs={"ascending": ascending, "tolerance": tolerance},
        input_core_dims=[[time_dim]],
        output_core_dims=[[time_dim]],
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True},
        output_dtypes=[float],
        keep_attrs=False,
    )
    return ranks.transpose(*dataarray.dims)


def _rank(values: np.ndarray, ascending: bool, tolerance: float) -> np.ndarray:
    """Rank the values along the last axis, see :func:`rank`."""
    values = np.asarray(values, dtype=float)
    if not ascending:
        values = -values
    size = values.shape[-1]
    # A value ranks behind those lower than its threshold. Sort the values and thresholds
    # together: a threshold then ranks behind the number of values that come before it.
    thresholds = values - tolerance
    is_threshold = np.arange(2 * size) >= size
    # Of a value and a threshold that are equal, the value comes first if it is to count as lower
    tie_break = is_threshold if tolerance > 0 else ~is_threshold
    both = np.concatenate([values, thresholds], axis=-1)
    order = np.lexsort((np.broadcast_to(tie_break, both.shape), both), axis=-1)
    values_before = np.cumsum(order < size, axis=-1)
    ranks = np.empty(both.shape)
    np.put_along_axis(ranks, order, values_before + 1.0, axis=-1)
    return np.where(np.isnan(values), np.nan, ranks[..., size:])
