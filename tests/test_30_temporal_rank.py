import numpy as np
import pandas as pd
import pytest
import xarray as xr

from earthkit.transforms import temporal


def _annual(values, **kwargs):
    time = pd.date_range("2000-01-01", periods=len(values), freq="YS")
    return xr.DataArray(np.array(values, dtype=float), dims="time", coords={"time": time}, **kwargs)


def test_rank_is_one_for_the_highest_value_and_equal_values_share_a_rank():
    result = temporal.rank(_annual([3, 5, 5, 1], name="t2m", attrs={"units": "K"}))
    np.testing.assert_array_equal(result.values, [3, 1, 1, 4])
    assert result.name == "t2m"
    assert result.time.equals(_annual([3, 5, 5, 1]).time)
    assert "units" not in result.attrs


def test_rank_of_unsigned_integers():
    result = temporal.rank(_annual([0, 1, 2]).astype("uint8"))
    np.testing.assert_array_equal(result.values, [3, 2, 1])


def test_rank_preserves_adjacent_large_integers():
    for dtype in (np.int64, np.uint64):
        first = np.iinfo(dtype).max - 1 if np.dtype(dtype).kind == "u" else 2**53
        second = first + 1
        data = xr.DataArray(
            np.array([first, second], dtype=dtype),
            dims="time",
            coords={"time": pd.date_range("2000-01-01", periods=2, freq="YS")},
        )
        np.testing.assert_array_equal(temporal.rank(data).values, [2, 1])

        data = xr.DataArray(
            np.array([second, first], dtype=dtype),
            dims="time",
            coords={"time": pd.date_range("2000-01-01", periods=2, freq="YS")},
        )
        np.testing.assert_array_equal(temporal.rank(data).values, [1, 2])


def test_rank_does_not_count_unchanged_tolerance_thresholds():
    data = xr.DataArray([1.0], dims="time")
    np.testing.assert_array_equal(temporal.rank(data, tolerance=1e-20).values, [1])

    infinities = xr.DataArray([np.inf], dims="time")
    np.testing.assert_array_equal(temporal.rank(infinities, tolerance=1.0).values, [1])


def test_rank_ascending_is_one_for_the_lowest_value():
    result = temporal.rank(_annual([3, 5, 5, 1]), ascending=True)
    np.testing.assert_array_equal(result.values, [2, 3, 3, 1])


def test_rank_ties_values_that_differ_by_less_than_the_tolerance():
    data = _annual([0.512, 0.507, 0.530, 0.410, 0.519])
    np.testing.assert_array_equal(temporal.rank(data).values, [3, 4, 1, 5, 2])
    # 0.519 is not 0.01 below 0.530, and 0.512 is not 0.01 below 0.519
    np.testing.assert_array_equal(temporal.rank(data, tolerance=0.01).values, [2, 3, 1, 5, 2])
    np.testing.assert_array_equal(temporal.rank(data, tolerance=0.01, ascending=True).values, [2, 2, 5, 1, 3])


def test_rank_leaves_missing_values_unranked():
    result = temporal.rank(_annual([3, np.nan, 5, 1]))
    np.testing.assert_array_equal(result.values, [2, np.nan, 1, 3])


def test_rank_by_frequency_ranks_each_month_among_the_same_months():
    time = pd.date_range("2000-01-01", periods=36, freq="MS")
    # Every month is warmer than in the year before, and July is always the warmest month
    values = time.year - 2000 + np.where(time.month == 7, 10.0, 0.0)
    data = xr.DataArray(values, dims="time", coords={"time": time})

    result = temporal.rank(data, frequency="month")

    assert result.time.equals(data.time)
    np.testing.assert_array_equal(result.values, np.repeat([3, 2, 1], 12))
    np.testing.assert_array_equal(temporal.rank(data).sel(time="2000-07").values, [3])


@pytest.mark.parametrize("chunks", [None, {"time": 2, "latitude": 1}], ids=["numpy", "dask"])
def test_rank_ranks_each_grid_point_along_time(chunks):
    values = np.array([[[1.0, 9.0], [5.0, 5.0]], [[2.0, 8.0], [5.0, np.nan]], [[3.0, 7.0], [4.0, 6.0]]])
    data = xr.DataArray(
        values,
        dims=("time", "latitude", "longitude"),
        coords={"time": pd.date_range("2000-01-01", periods=3, freq="YS")},
    )
    if chunks:
        data = data.chunk(chunks)

    result = temporal.rank(data)

    assert result.dims == data.dims
    expected = [[[3, 1], [1, 2]], [[2, 2], [1, np.nan]], [[1, 3], [3, 1]]]
    np.testing.assert_array_equal(result.values, expected)


def test_rank_dataset_ranks_the_variables_with_a_time_dimension():
    dataset = xr.Dataset({"t2m": _annual([3, 5, 1]), "orography": xr.DataArray(100.0)})
    result = temporal.rank(dataset)
    np.testing.assert_array_equal(result["t2m"].values, [2, 1, 3])
    assert result["orography"].item() == 100.0


def test_rank_along_a_named_time_dimension():
    data = _annual([3, 5, 1]).rename(time="forecast_time")
    result = temporal.rank(data, time_dim="forecast_time")
    np.testing.assert_array_equal(result.values, [2, 1, 3])
