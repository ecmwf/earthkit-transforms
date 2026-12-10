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

import math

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
    values = np.asarray(values)
    integer_values = np.issubdtype(values.dtype, np.integer)
    ranks = np.full(values.shape, np.nan, dtype=float)

    for index in np.ndindex(values.shape[:-1]):
        series = values[index]
        series_ranks = np.full(series.shape, np.nan, dtype=float)
        if integer_values:
            candidates = np.sort(series)
            size = candidates.shape[-1]
            if math.isnan(tolerance):
                series_ranks[:] = 1
            elif tolerance == math.inf:
                series_ranks[:] = 1
            else:
                minimum_difference = (
                    -math.inf
                    if tolerance == -math.inf
                    else math.floor(tolerance) + 1
                )
                for source_index, source in enumerate(series):
                    source_int = int(source)
                    if minimum_difference == -math.inf:
                        if ascending:
                            count = np.searchsorted(candidates, source_int, side="left")
                        else:
                            count = size - np.searchsorted(candidates, source_int, side="right")
                        series_ranks[source_index] = 1 + count
                    elif ascending:
                        count = np.searchsorted(candidates, source_int - minimum_difference, side="right")
                        series_ranks[source_index] = 1 + count
                    else:
                        first_higher = np.searchsorted(candidates, source_int + minimum_difference, side="left")
                        series_ranks[source_index] = 1 + size - first_higher
        else:
            finite = ~np.isnan(series)
            candidates = np.sort(series[finite])
            size = candidates.shape[-1]
            for source_index, source in enumerate(series):
                if np.isnan(source):
                    continue
                if ascending:
                    threshold = source - tolerance
                    count = np.searchsorted(candidates, threshold, side="left")
                    series_ranks[source_index] = 1 + count
                else:
                    threshold = source + tolerance
                    count = np.searchsorted(candidates, threshold, side="right")
                    series_ranks[source_index] = 1 + size - count

        ranks[index] = series_ranks

    return ranks
