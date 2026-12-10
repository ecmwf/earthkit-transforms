import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from earthkit.transforms import spatial
from earthkit.transforms.spatial import roll_longitudes, select_area


def grid(longitudes, latitudes=(-45.0, 0.0, 45.0), lon_name="longitude", lat_name="latitude"):
    """A dataset whose values identify their longitude and latitude, so that reordering can be checked."""
    longitudes = np.asarray(longitudes, dtype=float)
    latitudes = np.asarray(latitudes, dtype=float)
    values = latitudes[:, None] * 1000 + longitudes[None, :]
    return xr.Dataset(
        {"t": ((lat_name, lon_name), values, {"units": "K"})},
        coords={lat_name: latitudes, lon_name: longitudes},
        attrs={"title": "test"},
    )


def assert_values_follow_coords(result, original):
    """Each value of ``result`` is the value of ``original`` at the same longitude and latitude."""
    expected = original.t.sel(latitude=result.latitude).isel(
        longitude=[int(np.flatnonzero(original.longitude.values == lon)[0]) for lon in result.longitude.values]
    )
    np.testing.assert_array_equal(result.t.values, expected.values)


GLOBAL_0_360 = grid(np.arange(0.0, 360.0, 10.0))
GLOBAL_180 = grid(np.arange(-180.0, 180.0, 10.0))


def test_public_api():
    assert spatial.roll_longitudes is roll_longitudes
    assert spatial.select_area is select_area
    assert {"roll_longitudes", "select_area"} <= set(spatial.__all__)


@pytest.mark.parametrize("west", [-180, 180, 540])
def test_roll_longitudes_starts_at_west(west):
    result = roll_longitudes(GLOBAL_0_360, west)
    expected = np.concatenate([np.arange(180.0, 360.0, 10.0), np.arange(0.0, 180.0, 10.0)])
    np.testing.assert_array_equal(result.longitude.values, expected)
    assert_values_follow_coords(result, GLOBAL_0_360)
    assert result.attrs == GLOBAL_0_360.attrs
    assert result.t.attrs == GLOBAL_0_360.t.attrs


def test_roll_longitudes_west_between_grid_points():
    result = roll_longitudes(GLOBAL_0_360, -15)
    assert result.longitude.values[0] == 350
    assert result.longitude.values[-1] == 340


def test_roll_longitudes_same_start_returns_input():
    assert roll_longitudes(GLOBAL_180, -180) is GLOBAL_180
    assert roll_longitudes(GLOBAL_0_360, 0) is GLOBAL_0_360


def test_roll_longitudes_dataarray():
    result = roll_longitudes(GLOBAL_0_360.t, -180)
    assert isinstance(result, xr.DataArray)
    assert result.longitude.values[0] == 180


def test_roll_longitudes_roundtrip():
    rolled = roll_longitudes(GLOBAL_0_360, -180)
    assert roll_longitudes(rolled, 0).identical(GLOBAL_0_360)


def test_roll_longitudes_descending():
    data = grid(np.arange(350.0, -1.0, -10.0))
    result = roll_longitudes(data, -180)
    expected = np.concatenate([np.arange(170.0, -1.0, -10.0), np.arange(350.0, 179.0, -10.0)])
    np.testing.assert_array_equal(result.longitude.values, expected)


def test_roll_longitudes_regional_grid():
    data = grid(np.arange(-20.0, 41.0, 10.0))
    np.testing.assert_array_equal(roll_longitudes(data, -30).longitude.values, data.longitude.values)
    np.testing.assert_array_equal(roll_longitudes(data, 10).longitude.values, [10, 20, 30, 40, -20, -10, 0])


def test_roll_longitudes_repeated_meridian():
    data = grid(np.arange(0.0, 361.0, 10.0))
    assert roll_longitudes(data, 0) is data
    result = roll_longitudes(data, -20)
    np.testing.assert_array_equal(result.longitude.values[:5], [340, 350, 360, 0, 10])
    assert result.sizes["longitude"] == data.sizes["longitude"]


def test_roll_longitudes_lazy():
    data = GLOBAL_0_360.chunk(longitude=12)
    result = roll_longitudes(data, -180)
    assert result.t.chunks is not None
    assert result.compute().identical(roll_longitudes(GLOBAL_0_360, -180))


def test_roll_longitudes_lon_key():
    data = grid(np.arange(0.0, 360.0, 10.0), lon_name="x_coord", lat_name="y_coord")
    result = roll_longitudes(data, -180, lon_key="x_coord")
    assert result.x_coord.values[0] == 180


def test_roll_longitudes_2d_longitudes():
    data = xr.Dataset(
        {"t": (("y", "x"), np.zeros((2, 3)))},
        coords={"longitude": (("y", "x"), np.zeros((2, 3))), "latitude": (("y", "x"), np.zeros((2, 3)))},
    )
    with pytest.raises(NotImplementedError):
        roll_longitudes(data, 0, lon_key="longitude")


def test_select_area_inside_data():
    result = select_area(GLOBAL_180, {"north": 50, "west": -40, "south": -10, "east": 20})
    assert result.identical(GLOBAL_180.sel(latitude=slice(-10, 50), longitude=slice(-40, 20)))


def test_select_area_list_and_dict_agree():
    as_dict = select_area(GLOBAL_180, {"north": 50, "west": -40, "south": -10, "east": 20})
    as_list = select_area(GLOBAL_180, [50, -40, -10, 20])
    assert as_dict.identical(as_list)


def test_select_area_swapped_north_south():
    assert select_area(GLOBAL_180, [-10, -40, 50, 20]).identical(select_area(GLOBAL_180, [50, -40, -10, 20]))


@pytest.mark.parametrize("west, east", [(-30, 20), (330, 20), (330, 380), (-30, -340)])
def test_select_area_across_wrap_point(west, east):
    # The wrap-around point of 0..360 data is at Greenwich
    result = select_area(GLOBAL_0_360, [90, west, -90, east])
    np.testing.assert_array_equal(result.longitude.values, [330, 340, 350, 0, 10, 20])
    assert_values_follow_coords(result, GLOBAL_0_360)


def test_select_area_across_anti_meridian():
    result = select_area(GLOBAL_180, [90, 150, -90, -150])
    np.testing.assert_array_equal(result.longitude.values, [150, 160, 170, -180, -170, -160, -150])
    assert_values_follow_coords(result, GLOBAL_180)


@pytest.mark.parametrize("data", [GLOBAL_0_360, GLOBAL_180])
def test_select_area_other_convention(data):
    # The same box in either convention selects the same points
    result_180 = select_area(data, [90, -60, -90, -30])
    result_360 = select_area(data, [90, 300, -90, 330])
    assert result_180.identical(result_360)
    np.testing.assert_array_equal(np.mod(result_180.longitude.values, 360), [300, 310, 320, 330])


def test_select_area_whole_globe_other_convention():
    result = select_area(GLOBAL_0_360, [90, -180, -90, 180])
    assert result.sizes == GLOBAL_0_360.sizes
    assert result.identical(roll_longitudes(GLOBAL_0_360, -180))


def test_select_area_whole_globe_same_convention():
    assert select_area(GLOBAL_180, [90, -180, -90, 180]).identical(GLOBAL_180)


def test_select_area_partial_overlap():
    data = grid(np.arange(-20.0, 41.0, 10.0), latitudes=np.arange(30.0, 71.0, 10.0))
    result = select_area(data, [50, -40, 20, 10])
    assert result.identical(data.sel(latitude=slice(20, 50), longitude=slice(-40, 10)))


def test_select_area_regional_other_convention():
    data = grid(np.arange(-20.0, 41.0, 10.0))
    result = select_area(data, [90, 320, -90, 10])
    assert result.identical(data.sel(longitude=slice(-40, 10)))


def test_select_area_edges_are_inclusive():
    result = select_area(GLOBAL_180, [45, -20, -45, 20])
    np.testing.assert_array_equal(result.latitude.values, [-45, 0, 45])
    np.testing.assert_array_equal(result.longitude.values, [-20, -10, 0, 10, 20])


def test_select_area_rounding_error_on_edge():
    data = grid(np.arange(0.0, 360.0, 0.1).round(1))
    result = select_area(data, [90, -0.3, -90, 0.3])
    np.testing.assert_allclose(result.longitude.values, [359.7, 359.8, 359.9, 0.0, 0.1, 0.2, 0.3])


def test_select_area_descending_coordinates():
    data = grid(np.arange(350.0, -1.0, -10.0), latitudes=(45.0, 0.0, -45.0))
    result = select_area(data, [50, -20, -10, 20])
    np.testing.assert_array_equal(result.latitude.values, [45, 0])
    np.testing.assert_array_equal(result.longitude.values, [20, 10, 0, 350, 340])


def test_select_area_repeated_meridian():
    data = grid(np.arange(0.0, 361.0, 10.0))
    np.testing.assert_array_equal(select_area(data, [90, -20, -90, 20]).longitude.values, [340, 350, 360, 0, 10, 20])
    np.testing.assert_array_equal(select_area(data, [90, 0, -90, 20]).longitude.values, [0, 10, 20])
    np.testing.assert_array_equal(select_area(data, [90, 340, -90, 360]).longitude.values, [340, 350, 360])
    assert select_area(data, [90, 0, -90, 360]).identical(data)


def test_select_area_lazy():
    data = GLOBAL_0_360.chunk(longitude=12)
    result = select_area(data, [90, -30, -90, 20])
    assert result.t.chunks is not None
    assert result.compute().identical(select_area(GLOBAL_0_360, [90, -30, -90, 20]))


def test_select_area_lat_lon_keys():
    data = grid(np.arange(0.0, 360.0, 10.0), lon_name="x_coord", lat_name="y_coord")
    result = select_area(data, [50, -30, -10, 20], lat_key="y_coord", lon_key="x_coord")
    np.testing.assert_array_equal(result.x_coord.values, [330, 340, 350, 0, 10, 20])
    np.testing.assert_array_equal(result.y_coord.values, [0, 45])


@pytest.mark.parametrize(
    "area, match",
    [
        ([20, -40, 10, -30], "latitude"),
        ([90, 50, -90, 60], "longitude"),
    ],
)
def test_select_area_no_overlap(area, match):
    data = grid(np.arange(-20.0, 41.0, 10.0), latitudes=np.arange(30.0, 71.0, 10.0))
    with pytest.raises(ValueError, match=match):
        select_area(data, area)


@pytest.mark.parametrize("area", [[1, 2, 3], "1,2,3,4", {"north": 1, "south": 0, "east": 1}])
def test_select_area_invalid_area(area):
    with pytest.raises(ValueError):
        select_area(GLOBAL_180, area)


def test_select_area_unstructured_grid():
    data = xr.Dataset(
        {"t": (("values",), np.zeros(4))},
        coords={"latitude": (("values",), np.zeros(4)), "longitude": (("values",), np.arange(4.0))},
    )
    with pytest.raises(NotImplementedError):
        select_area(data, [90, 0, -90, 10], lat_key="latitude", lon_key="longitude")


@pytest.mark.parametrize(
    "west, east, grid_west, grid_east, expected",
    [
        # Inside the grid: unmoved only
        (20, 40, -2.5, 357.5, [0.0]),
        # West of Greenwich on a 0..360 grid: moved east only
        (-70, -40, -2.5, 357.5, [360.0]),
        # Across Greenwich on a 0..360 grid: both
        (-10, 10, -2.5, 357.5, [0.0, 360.0]),
        # On a grid that holds the meridian twice, 0 and 360: both copies
        (-1, 1, -2.5, 362.5, [0.0, 360.0]),
        (359, 361, -2.5, 362.5, [-360.0, 0.0]),
        # 0..360 geometry on a -180..180 grid
        (290, 320, -182.5, 177.5, [-360.0]),
        # The whole globe in the other convention
        (-180, 180, -2.5, 357.5, [0.0, 360.0]),
        # Far away in longitude: moved by more than one turn
        (-750, -720, -2.5, 357.5, [720.0, 1080.0]),
        # Touching the edge of the grid counts as overlapping
        (357.5, 360, -2.5, 357.5, [-360.0, 0.0]),
        # No copy overlaps a regional grid
        (100, 120, -20, 40, []),
    ],
)
def test_longitude_shifts(west, east, grid_west, grid_east, expected):
    from earthkit.transforms.spatial._tools import _longitude_shifts

    assert _longitude_shifts(west, east, grid_west, grid_east) == expected


def test_roll_longitudes_rotation_uses_roll(monkeypatch):
    """Rotations, the usual case for global grids, are done with xarray's roll rather than by indexing."""
    calls = []
    original_roll = xr.Dataset.roll

    def spy(self, *args, **kwargs):
        calls.append(kwargs.get("shifts", args[0] if args else None))
        return original_roll(self, *args, **kwargs)

    monkeypatch.setattr(xr.Dataset, "roll", spy)
    roll_longitudes(GLOBAL_0_360, -180)
    assert calls == [{"longitude": -18}]


def test_import_without_geopandas():
    """The longitude tools work with the core installation, which does not include geopandas."""
    code = (
        "import sys; sys.modules['geopandas'] = None\n"
        "import numpy as np, xarray as xr\n"
        "from earthkit.transforms.spatial import roll_longitudes, select_area\n"
        "ds = xr.Dataset(coords={'latitude': [0.0], 'longitude': np.arange(0.0, 360.0, 10.0)})\n"
        "assert list(select_area(ds, [10, -20, -10, 20]).longitude.values) == [340, 350, 0, 10, 20]\n"
        "assert roll_longitudes(ds, -180).longitude.values[0] == 180\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
