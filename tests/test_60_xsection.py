import http.client
import logging
import socket
import urllib.error
from datetime import timedelta

import numpy as np
import pytest
import xarray as xr

from earthkit.transforms import xsection
from earthkit.transforms.xsection import _xsection as _xs

try:
    import earthkit.data as ekd
except ImportError:
    ekd = None

try:
    import requests
except ImportError:
    requests = None

try:
    from earthkit.geo.polyline import sample_polyline
except ImportError:
    sample_polyline = None

try:
    from earthkit.meteo import constants as meteo_constants
    from earthkit.meteo import vertical as meteo_vertical
except ImportError:
    meteo_constants = None
    meteo_vertical = None

HAS_DATA = ekd is not None
HAS_GEO = sample_polyline is not None
HAS_METEO = meteo_vertical is not None

if HAS_DATA:
    # Use caching for speedy repeats of the network tests
    ekd.settings.set("cache-policy", "user")

requires_data = pytest.mark.skipif(not HAS_DATA, reason="earthkit-data is not available")
requires_geo = pytest.mark.skipif(
    not HAS_GEO,
    reason="earthkit-geo (module earthkit.geo.polyline) is not available, it is not in every release",
)
requires_meteo = pytest.mark.skipif(not HAS_METEO, reason="earthkit-meteo is not available")

# The attributes the helpers promise in their documentation
HEIGHT_ATTRS = {"standard_name": "altitude", "long_name": "geometric height", "units": "m"}
OROGRAPHY_ATTRS = {"standard_name": "surface_altitude", "long_name": "orography", "units": "m"}
SURFACE_PRESSURE_ATTRS = {"standard_name": "surface_air_pressure", "long_name": "surface pressure", "units": "Pa"}
DISTANCE_ATTRS = {"long_name": "distance along the cross-section", "units": "km"}
LATITUDE_ATTRS = {"standard_name": "latitude", "long_name": "latitude", "units": "degrees_north"}
LONGITUDE_ATTRS = {"standard_name": "longitude", "long_name": "longitude", "units": "degrees_east"}
WN_LONG_NAME = "component of U component normal to the cross-section, positive to the left of the direction of travel"
WP_LONG_NAME = "component of U component parallel to the cross-section, positive along the direction of travel"
# the long_name used for the vector when 'u' has no long_name: "the vector (u, v)"
WN_LONG_NAME_FALLBACK = (
    "component of the vector (u, v) normal to the cross-section, positive to the left of the direction of travel"
)
WP_LONG_NAME_FALLBACK = (
    "component of the vector (u, v) parallel to the cross-section, positive along the direction of travel"
)

# the constants earthkit-meteo uses, with the standard values as a fallback
G = meteo_constants.g if HAS_METEO else 9.80665  # m s-2
R_EARTH = meteo_constants.R_earth if HAS_METEO else 6371229.0  # m

# Synthetic model column: 91 model levels, using the levels 60..91 (down to the ground)
N_MODEL_LEVELS = 91
LEVELS = np.arange(60, N_MODEL_LEVELS + 1)
N_POINTS = 6
LINE_LATITUDES = np.array([48.0, 47.0, 46.0, 45.0, 44.0, 43.0])
LINE_LONGITUDES = np.array([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
LINE_DISTANCE = np.array([0.0, 121.0, 242.0, 363.0, 484.0, 605.0])
SURFACE_PRESSURE = 100000.0 + 20 * np.arange(N_POINTS)
SURFACE_GEOPOTENTIAL = G * (100.0 + 10 * np.arange(N_POINTS))


def geometric_height_from_z(z):
    """The documented conversion of a geopotential (m2 s-2) into a geometric height (m)."""
    gh = np.asarray(z, dtype=float) / G
    return R_EARTH * gh / (R_EARTH - gh)


def model_section(levels=LEVELS, surface_pressure=SURFACE_PRESSURE):
    """A cross-section-like :class:`xarray.Dataset` of a model-level column."""
    levels = np.asarray(levels)
    n_levels = levels.size
    temperature = 285.0 - 2.0 * np.arange(n_levels)[:, None] * np.ones((1, N_POINTS))
    return xr.Dataset(
        {
            "t": (("level", "distance"), temperature, {"units": "K"}),
            "q": (("level", "distance"), np.full((n_levels, N_POINTS), 0.004), {"units": "kg kg-1"}),
            "lnsp": (("distance",), np.log(np.asarray(surface_pressure, dtype=float))),
        },
        coords={
            "level": ("level", levels, {"axis": "Z", "long_name": "hybrid level"}),
            "distance": ("distance", LINE_DISTANCE, dict(DISTANCE_ATTRS)),
            "latitude": ("distance", LINE_LATITUDES),
            "longitude": ("distance", LINE_LONGITUDES),
        },
    )


def surface_geopotential():
    """The surface geopotential (m2 s-2) on ``distance``, as a separate :func:`cross_section` would give it."""
    return xr.DataArray(
        SURFACE_GEOPOTENTIAL,
        dims="distance",
        coords={"distance": LINE_DISTANCE, "latitude": ("distance", LINE_LATITUDES)},
        name="z",
        attrs={"units": "m2 s-2"},
    )


def wind_section(lats, lons, u_value, v_value, n_levels=None):
    """A cross-section-like :class:`xarray.Dataset` with a constant (u, v) wind along a line."""
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    n_points = lats.size
    dims = ("distance",) if n_levels is None else ("level", "distance")
    shape = (n_points,) if n_levels is None else (n_levels, n_points)
    coords = {
        "distance": ("distance", np.linspace(0.0, 100.0, n_points), dict(DISTANCE_ATTRS)),
        "latitude": ("distance", lats),
        "longitude": ("distance", lons),
    }
    if n_levels is not None:
        coords["level"] = ("level", np.arange(1, n_levels + 1))
    return xr.Dataset(
        {
            "u": (dims, np.full(shape, u_value, dtype=float), {"units": "m s-1", "long_name": "U component"}),
            "v": (dims, np.full(shape, v_value, dtype=float), {"units": "m s-1", "long_name": "V component"}),
        },
        coords=coords,
    )


# a small lat/lon grid as the input of cross_section(), and the points of a line across it
GRID_LATITUDES = np.linspace(40.0, 56.0, 8)
GRID_LONGITUDES = np.linspace(-10.0, 10.0, 12)
GRID_SHAPE = (GRID_LATITUDES.size, GRID_LONGITUDES.size)
GRID_LEVELS = (1000.0, 850.0, 700.0, 500.0)  # deliberately not sorted
SECTION_LATS = np.linspace(45.0, 50.0, 12)
SECTION_LONS = np.linspace(0.0, 5.0, 12)


def gridded_dataset(vdim="level", levels=GRID_LEVELS, level_attrs=None, surface=True):
    """An :class:`xarray.Dataset` on a lat/lon grid, with a variable ``t`` on the vertical dimension ``vdim``.

    The vertical coordinate is named ``vdim`` (``vdim=None`` gives surface data only) and
    carries ``level_attrs``, empty by default so that only its name can look vertical. The
    levels are given in descending order to check that the result is sorted.
    """
    n_levels = len(levels)
    coords = {
        "latitude": ("latitude", GRID_LATITUDES, {"standard_name": "latitude", "units": "degrees_north"}),
        "longitude": ("longitude", GRID_LONGITUDES, {"standard_name": "longitude", "units": "degrees_east"}),
    }
    data_vars = {}
    if vdim is not None:
        coords[vdim] = (vdim, np.asarray(levels, dtype=float), dict(level_attrs or {}))
        temperature = 285.0 - 3.0 * np.arange(n_levels)[:, None, None] * np.ones((1, *GRID_SHAPE))
        data_vars["t"] = ((vdim, "latitude", "longitude"), temperature, {"units": "K"})
    if surface:
        data_vars["sp"] = (("latitude", "longitude"), np.full(GRID_SHAPE, 100000.0))
    return xr.Dataset(data_vars, coords=coords)


def gridded_vector_dataset(vdim="level", levels=GRID_LEVELS, level_attrs=None):
    """A gridded dataset with a vector on (``vdim``, latitude, longitude): eastward ``u``, northward ``v``.

    ``u`` varies with the longitude and ``v`` with the latitude so that the regridded
    components are distinct. Neither has a ``long_name``, so the label of the results is
    the fallback "the vector (u, v)".
    """
    ds = gridded_dataset(vdim=vdim, levels=levels, level_attrs=level_attrs)
    n_levels = len(levels)
    idx = np.arange(n_levels, dtype=float)[:, None, None] * np.ones((1, *GRID_SHAPE))
    east = GRID_LONGITUDES[None, None, :] * np.ones((n_levels, GRID_SHAPE[0], 1))
    north = GRID_LATITUDES[None, :, None] * np.ones((n_levels, 1, GRID_SHAPE[1]))
    dims = (vdim, "latitude", "longitude")
    ds["u"] = (dims, 10.0 * idx + east, {"units": "m s-1"})
    ds["v"] = (dims, 10.0 * idx + north, {"units": "m s-1"})
    return ds


# --------------------------------------------------------------------------------------
# the public API
# --------------------------------------------------------------------------------------


def test_public_functions_are_exported():
    expected = [
        "cross_section",
        "geometric_height",
        "orography",
        "surface_pressure",
        "vector_cross_section",
    ]
    assert sorted(xsection.__all__) == expected
    for name in expected:
        assert callable(getattr(xsection, name))


# --------------------------------------------------------------------------------------
# _check_points
# --------------------------------------------------------------------------------------


def test_check_points_converts_to_float_arrays():
    lats, lons = _xs._check_points([1, 2, 3], [4, 5, 6])
    assert lats.dtype == float and lons.dtype == float
    assert lats.ndim == 1 and lons.ndim == 1
    np.testing.assert_array_equal(lats, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(lons, [4.0, 5.0, 6.0])


def test_check_points_accepts_a_tuple():
    lats, lons = _xs._check_points((10.0, 20.0), (30.0, 40.0))
    assert lats.shape == (2,) and lons.shape == (2,)


@pytest.mark.parametrize(
    "lats, lons, message",
    [
        ([[1, 2], [3, 4]], [[5, 6], [7, 8]], "must be 1-D arrays"),
        ([1, 2, 3], [4, 5], "same length"),
        ([], [], "must not be empty"),
        ([[1.0, 2.0]], [1.0, 2.0], "must be 1-D arrays"),
    ],
)
def test_check_points_errors(lats, lons, message):
    with pytest.raises(ValueError, match=message):
        _xs._check_points(lats, lons)


# --------------------------------------------------------------------------------------
# _get_variable
# --------------------------------------------------------------------------------------


def test_get_variable():
    got = _xs._get_variable(model_section(), "t")
    assert isinstance(got, xr.DataArray)
    assert got.name == "t"
    np.testing.assert_array_equal(got.values, model_section()["t"].values)


def test_get_variable_missing():
    with pytest.raises(ValueError, match=r"variable 'w' not found in the cross-section, got \['t', 'q', 'lnsp'\]"):
        _xs._get_variable(model_section(), "w")


# --------------------------------------------------------------------------------------
# _cumulative_distance
# --------------------------------------------------------------------------------------


@requires_geo
def test_cumulative_distance_starts_at_zero_and_increases():
    lats = np.array([10.0, 11.0, 12.0, 13.0])
    distance = _xs._cumulative_distance(lats, np.zeros(lats.size))
    assert distance[0] == 0.0
    assert np.all(np.diff(distance) > 0)
    # one degree of latitude is about 111.2 km on the haversine sphere
    np.testing.assert_allclose(np.diff(distance), 111.199, rtol=1e-3)


@requires_geo
def test_cumulative_distance_follows_the_great_circle():
    # at 60 deg N one degree of longitude is half of one degree of latitude
    along_parallel = _xs._cumulative_distance(np.array([60.0, 60.0]), np.array([0.0, 1.0]))[1]
    along_meridian = _xs._cumulative_distance(np.array([0.0, 1.0]), np.array([0.0, 0.0]))[1]
    np.testing.assert_allclose(along_parallel / along_meridian, np.cos(np.deg2rad(60.0)), rtol=1e-3)


@requires_geo
def test_cumulative_distance_is_the_same_backwards():
    lats = np.array([40.0, 56.0])
    lons = np.array([-10.0, 10.0])
    forward = _xs._cumulative_distance(lats, lons)
    backward = _xs._cumulative_distance(lats[::-1], lons[::-1])
    np.testing.assert_allclose(forward[1], backward[1], rtol=1e-12)


# --------------------------------------------------------------------------------------
# _vertical_candidates
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attrs",
    [
        {"axis": "Z"},
        {"axis": "z"},
        {"positive": "down"},
        {"positive": "up"},
        {"standard_name": "air_pressure"},
        {"standard_name": "atmosphere_hybrid_sigma_pressure_coordinate"},
        {"standard_name": "model_level_number"},
    ],
)
def test_vertical_candidates_from_the_coordinate_attributes(attrs):
    # a dimension with a neutral name is a candidate from the attributes of its coordinate alone
    ds = gridded_dataset(vdim="native", level_attrs=attrs)
    assert _xs._vertical_candidates(ds) == ["native"]


@pytest.mark.parametrize(
    "vdim", ["level", "levelist", "lev", "plev", "pressure", "isobaricInhPa", "isobaricInPa", "hybrid", "model_level"]
)
def test_vertical_candidates_from_the_dimension_name(vdim):
    # the coordinate has no attributes at all: only the name looks vertical
    assert _xs._vertical_candidates(gridded_dataset(vdim=vdim)) == [vdim]


def test_vertical_candidates_surface_data():
    # a dataset on latitude and longitude only, with a coordinate on another dimension, has no candidate
    ds = gridded_dataset(vdim=None).expand_dims(step=[0, 1], number=[0])
    ds = ds.assign_coords(plev=("plev", [100.0, 200.0], {"axis": "Z"}))
    assert _xs._vertical_candidates(ds) == []


def test_vertical_candidates_several():
    ds = gridded_dataset(vdim="hybrid", level_attrs={"positive": "down"})
    ds = ds.assign_coords(plev=("plev", [100.0, 200.0, 300.0], {"standard_name": "air_pressure"}))
    ds["q"] = (("plev", "latitude", "longitude"), np.zeros((3, *GRID_SHAPE)))
    assert _xs._vertical_candidates(ds) == ["hybrid", "plev"]


# --------------------------------------------------------------------------------------
# _vector_components
# --------------------------------------------------------------------------------------

# the normals of these lines are exactly (+-1, 0) or (0, +-1), so wn and wp are +- u or +- v
NORTHBOUND_LATS = [10.0, 20.0, 30.0]
SOUTHBOUND_LATS = [30.0, 20.0, 10.0]
EASTBOUND_LONS = [10.0, 20.0, 30.0]
WESTBOUND_LONS = [30.0, 20.0, 10.0]
MERIDIAN_LONS = [0.0, 0.0, 0.0]
EQUATOR_LATS = [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "lats, lons, u, v, wn, wp",
    [
        # heading north along a meridian: the normal points west, so an eastward wind is to the right
        (NORTHBOUND_LATS, MERIDIAN_LONS, 10.0, 0.0, -10.0, 0.0),
        (NORTHBOUND_LATS, MERIDIAN_LONS, 0.0, 10.0, 0.0, 10.0),
        # heading south: the normal points east
        (SOUTHBOUND_LATS, MERIDIAN_LONS, 10.0, 0.0, 10.0, 0.0),
        (SOUTHBOUND_LATS, MERIDIAN_LONS, 0.0, 10.0, 0.0, -10.0),
        # heading east along the equator: the normal points north
        (EQUATOR_LATS, EASTBOUND_LONS, 10.0, 0.0, 0.0, 10.0),
        (EQUATOR_LATS, EASTBOUND_LONS, 0.0, 10.0, 10.0, 0.0),
        # heading west: the normal points south
        (EQUATOR_LATS, WESTBOUND_LONS, 10.0, 0.0, 0.0, -10.0),
        (EQUATOR_LATS, WESTBOUND_LONS, 0.0, 10.0, -10.0, 0.0),
    ],
)
@requires_geo
def test_vector_components_values(lats, lons, u, v, wn, wp):
    xs = wind_section(lats, lons, u, v)
    res = _xs._vector_components(xs)
    assert set(res.data_vars) == {"u", "v", "wn", "wp"}
    for name, expected in (("wn", wn), ("wp", wp)):
        assert res[name].dims == ("distance",)
        np.testing.assert_allclose(res[name].values, expected, atol=1e-12)


@requires_geo
def test_vector_components_keeps_dimensions_and_attributes():
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 3.0, -4.0, n_levels=5)
    res = _xs._vector_components(xs)
    assert res["wn"].dims == ("level", "distance")
    assert res["wp"].dims == ("level", "distance")
    assert res["wn"].shape == (5, 3)
    assert res["wn"].attrs["units"] == "m s-1"
    assert res["wp"].attrs["units"] == "m s-1"
    # the long_name of the results: the vector is labelled with the long_name of u ("U component")
    assert res["wn"].attrs["long_name"] == WN_LONG_NAME
    assert res["wp"].attrs["long_name"] == WP_LONG_NAME
    np.testing.assert_allclose(res["wn"].values, -3.0, atol=1e-12)
    np.testing.assert_allclose(res["wp"].values, -4.0, atol=1e-12)
    # the input is not modified
    assert set(xs.data_vars) == {"u", "v"}


@requires_geo
def test_vector_components_copies_the_units_of_u():
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 1.0, 1.0)
    xs = xs.assign(u=xs["u"].assign_attrs(units="km h-1"))
    res = _xs._vector_components(xs)
    assert res["wn"].attrs["units"] == "km h-1"
    assert res["wp"].attrs["units"] == "km h-1"


@requires_geo
def test_vector_components_is_a_rotation():
    # (wn, wp) is a rotation of (u, v): the magnitude does not change, not even on a curved line
    lats, lons = sample_polyline([40, 56], [-10, 10], n=60)
    rng = np.random.default_rng(42)
    xs = wind_section(lats, lons, 0.0, 0.0)
    xs["u"] = (("distance",), rng.normal(0, 10, len(lats)))
    xs["v"] = (("distance",), rng.normal(0, 10, len(lats)))
    res = _xs._vector_components(xs)
    np.testing.assert_allclose(
        np.hypot(res["wn"].values, res["wp"].values),
        np.hypot(xs["u"].values, xs["v"].values),
        atol=1e-11,
    )


@requires_geo
def test_vector_components_custom_variable_names():
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 7.0, 0.0).rename(u="eastward", v="northward")
    res = _xs._vector_components(xs, u="eastward", v="northward")
    np.testing.assert_allclose(res["wn"].values, -7.0, atol=1e-12)


@requires_geo
def test_vector_components_normal_or_parallel_none_skips_it():
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 10.0, 20.0)
    only_normal = _xs._vector_components(xs, parallel=None)
    assert set(only_normal.data_vars) == {"u", "v", "wn"}
    np.testing.assert_allclose(only_normal["wn"].values, -10.0, atol=1e-12)
    only_parallel = _xs._vector_components(xs, normal=None)
    assert set(only_parallel.data_vars) == {"u", "v", "wp"}
    np.testing.assert_allclose(only_parallel["wp"].values, 20.0, atol=1e-12)


@requires_geo
def test_vector_components_custom_output_names():
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 10.0, 20.0)
    res = _xs._vector_components(xs, normal="across", parallel="along")
    assert set(res.data_vars) == {"u", "v", "across", "along"}
    np.testing.assert_allclose(res["across"].values, -10.0, atol=1e-12)
    np.testing.assert_allclose(res["along"].values, 20.0, atol=1e-12)
    # the long_names follow the output name given, with the same rotation described
    assert res["across"].attrs["long_name"] == WN_LONG_NAME
    assert res["along"].attrs["long_name"] == WP_LONG_NAME


@requires_geo
def test_vector_components_long_name_falls_back_to_the_variable_names():
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 1.0, 2.0)
    del xs["u"].attrs["long_name"]
    res = _xs._vector_components(xs)
    assert res["wn"].attrs["long_name"] == WN_LONG_NAME_FALLBACK
    assert res["wp"].attrs["long_name"] == WP_LONG_NAME_FALLBACK


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"normal": None, "parallel": None}, "both are None"),
        ({"normal": "a", "parallel": "a"}, "different names"),
        ({"normal": "u"}, "already a variable"),
        ({"parallel": "v"}, "already a variable"),
        ({"normal": "distance"}, "already a variable or coordinate"),
        ({"parallel": "latitude"}, "already a variable or coordinate"),
    ],
)
def test_vector_components_bad_output_names(kwargs, message):
    # the output names are checked before anything else, so this does not even need earthkit-geo
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 1.0, 2.0)
    with pytest.raises(ValueError, match=message):
        _xs._vector_components(xs, **kwargs)


@requires_geo
@pytest.mark.parametrize("missing", ["u", "v"])
def test_vector_components_missing_variable(missing):
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 1.0, 2.0).drop_vars(missing)
    with pytest.raises(ValueError, match=f"variable '{missing}' not found"):
        _xs._vector_components(xs)


@requires_geo
def test_vector_components_distance_must_be_the_last_dimension():
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 1.0, 2.0, n_levels=2).transpose("distance", "level")
    assert xs["u"].dims == ("distance", "level")
    with pytest.raises(ValueError, match=r"variable 'u' must have 'distance' as its last dimension"):
        _xs._vector_components(xs)


@requires_geo
def test_vector_components_u_and_v_must_share_the_dimensions():
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 1.0, 2.0, n_levels=3)
    xs["v"] = xs["v"].isel(level=0)
    with pytest.raises(ValueError, match="'u' and 'v' must have the same dimensions"):
        _xs._vector_components(xs)


@requires_geo
@pytest.mark.parametrize("missing", ["latitude", "longitude"])
def test_vector_components_needs_the_position_of_the_line(missing):
    xs = wind_section(NORTHBOUND_LATS, MERIDIAN_LONS, 1.0, 2.0).drop_vars(missing)
    with pytest.raises(ValueError, match=f"the cross-section needs a '{missing}' coordinate"):
        _xs._vector_components(xs)


@requires_geo
def test_vector_components_at_a_pole():
    xs = wind_section([90.0, 80.0, 70.0], [0.0, 0.0, 0.0], 1.0, 2.0)
    with pytest.raises(ValueError, match="pole"):
        _xs._vector_components(xs)


# --------------------------------------------------------------------------------------
# vector_cross_section (offline: needs earthkit-geo, not earthkit-data)
# --------------------------------------------------------------------------------------


@requires_geo
def test_vector_cross_section_is_cross_section_plus_vector_components():
    ds = gridded_vector_dataset()
    res = xsection.vector_cross_section(ds, SECTION_LATS, SECTION_LONS)
    expected = _xs._vector_components(xsection.cross_section(ds, SECTION_LATS, SECTION_LONS))

    # the whole cross-section is returned, u and v included, plus the two components
    assert set(res.data_vars) == {"t", "sp", "u", "v", "wn", "wp"}
    for name in res.data_vars:
        xr.testing.assert_identical(res[name], expected[name])
    assert res["wn"].dims == ("level", "distance")
    assert res["wn"].attrs["units"] == "m s-1"
    # gridded_vector_dataset gives u no long_name: the label names the two variables
    assert res["wn"].attrs["long_name"] == WN_LONG_NAME_FALLBACK
    assert res["wp"].attrs["long_name"] == WP_LONG_NAME_FALLBACK


@requires_geo
def test_vector_cross_section_passes_vertical_dim_and_levels():
    attrs = {"units": "hPa", "standard_name": "air_pressure"}
    ds = gridded_vector_dataset(vdim="isobaricInhPa", level_attrs=attrs)
    res = xsection.vector_cross_section(ds, SECTION_LATS, SECTION_LONS, levels=[700, 1000])
    assert res["wn"].dims == ("isobaricInhPa", "distance")
    np.testing.assert_array_equal(res["isobaricInhPa"].values, [700.0, 1000.0])

    explicit = xsection.vector_cross_section(ds, SECTION_LATS, SECTION_LONS, vertical_dim="isobaricInhPa")
    assert explicit["wn"].dims == ("isobaricInhPa", "distance")
    np.testing.assert_array_equal(explicit["isobaricInhPa"].values, sorted(GRID_LEVELS))

    with pytest.raises(ValueError, match=r"levels \[600\] are missing in data"):
        xsection.vector_cross_section(ds, SECTION_LATS, SECTION_LONS, levels=[600])


@requires_geo
def test_vector_cross_section_forwards_the_interpolation_method(monkeypatch):
    # "nn" is also the default, so only a non-default method proves the forwarding: a spy
    # on cross_section records what vector_cross_section passed to it, then runs the real one
    calls = []
    real_cross_section = _xs.cross_section

    def spy(data, lats, lons, **kwargs):
        calls.append(kwargs.get("interpolation", "MISSING"))
        return real_cross_section(data, lats, lons, **kwargs)

    monkeypatch.setattr(_xs, "cross_section", spy)
    res = xsection.vector_cross_section(gridded_vector_dataset(), SECTION_LATS, SECTION_LONS, interpolation="linear")
    assert calls == ["linear"], "the non-default interpolation must be forwarded to cross_section"
    assert res["wn"].dims == ("level", "distance"), "the forwarded method still produces a cross-section"

    xsection.vector_cross_section(gridded_vector_dataset(), SECTION_LATS, SECTION_LONS)
    assert calls[-1] == "nn", "the default is forwarded as it is"


@requires_geo
def test_vector_cross_section_custom_vector_and_output_names():
    ds = gridded_vector_dataset().rename(u="eastward", v="northward")
    res = xsection.vector_cross_section(
        ds, SECTION_LATS, SECTION_LONS, u="eastward", v="northward", normal="across", parallel=None
    )
    assert set(res.data_vars) == {"t", "sp", "eastward", "northward", "across"}
    direct = _xs._vector_components(
        xsection.cross_section(ds, SECTION_LATS, SECTION_LONS),
        u="eastward",
        v="northward",
        normal="across",
        parallel=None,
    )
    xr.testing.assert_identical(res["across"], direct["across"])
    assert res["across"].attrs["long_name"] == (
        "component of the vector (eastward, northward) normal to the cross-section, "
        "positive to the left of the direction of travel"
    )


def test_vector_cross_section_rejects_a_dataarray():
    # a DataArray holds a single variable, not the two components of a vector
    with pytest.raises(TypeError, match=r"DataArray"):
        xsection.vector_cross_section(gridded_dataset()["t"], SECTION_LATS, SECTION_LONS)


def test_vector_cross_section_checks_the_names_before_regridding():
    # "not data" would give a TypeError in cross_section: the ValueError proves the cheap
    # checks run first, without importing earthkit-geo or regridding anything
    with pytest.raises(ValueError, match="both are None"):
        xsection.vector_cross_section("not data", SECTION_LATS, SECTION_LONS, normal=None, parallel=None)
    with pytest.raises(ValueError, match="different names"):
        xsection.vector_cross_section("not data", SECTION_LATS, SECTION_LONS, normal="wn", parallel="wn")


@requires_geo
def test_vector_cross_section_other_errors():
    with pytest.raises(TypeError, match="must be a fieldlist"):
        xsection.vector_cross_section("not data", SECTION_LATS, SECTION_LONS)
    with pytest.raises(ValueError, match="variable 'u' not found"):
        xsection.vector_cross_section(gridded_dataset(), SECTION_LATS, SECTION_LONS)
    with pytest.raises(ValueError, match="same length"):
        xsection.vector_cross_section(gridded_vector_dataset(), SECTION_LATS, SECTION_LONS[:-1])


# --------------------------------------------------------------------------------------
# geometric_height
# --------------------------------------------------------------------------------------


@requires_meteo
def test_geometric_height():
    z = xr.DataArray(
        np.array([G * 1000.0, G * 500.0, 0.0]),
        dims="distance",
        name="z",
        attrs={"units": "m2 s-2", "long_name": "Geopotential"},
    )
    res = xsection.geometric_height(z)
    assert isinstance(res, xr.DataArray)
    assert res.dims == ("distance",)
    # z / g is the geopotential height, and the geometric height is a little larger
    np.testing.assert_allclose(res.values, [1000.157, 500.0392, 0.0], rtol=1e-5)
    np.testing.assert_allclose(res.values, geometric_height_from_z(z.values), rtol=1e-12)
    assert res.attrs == HEIGHT_ATTRS
    # the input is not modified
    assert z.attrs == {"units": "m2 s-2", "long_name": "Geopotential"}


@requires_meteo
def test_geometric_height_keeps_the_shape_and_the_coordinates():
    z = xr.DataArray(
        SURFACE_GEOPOTENTIAL[None, :] + np.arange(LEVELS.size)[:, None] * 100.0,
        dims=("level", "distance"),
        coords={"level": LEVELS, "distance": LINE_DISTANCE},
        name="z",
        attrs={"units": "m2 s-2"},
    )
    res = xsection.geometric_height(z)
    assert res.dims == ("level", "distance")
    assert res.shape == (LEVELS.size, N_POINTS)
    assert list(res.coords) == ["level", "distance"]
    np.testing.assert_allclose(res.values, geometric_height_from_z(z.values), rtol=1e-12)
    assert np.all(np.diff(res.values, axis=0) > 0), "a larger geopotential is a larger height"


# --------------------------------------------------------------------------------------
# orography
# --------------------------------------------------------------------------------------


@requires_meteo
def test_orography():
    zs = surface_geopotential()
    res = xsection.orography(zs)
    assert isinstance(res, xr.DataArray)
    assert res.name == "orography"
    assert res.dims == ("distance",)
    np.testing.assert_allclose(res.values, geometric_height_from_z(SURFACE_GEOPOTENTIAL), rtol=1e-12)
    # the surface geopotential of the synthetic line is that of 100 m to 150 m of altitude
    np.testing.assert_allclose(res.values, [100.00157, 110.0019, 120.00226, 130.00265, 140.00308, 150.00353], rtol=1e-5)
    assert res.attrs == OROGRAPHY_ATTRS
    # the input is not modified
    assert zs.name == "z"
    assert zs.attrs == {"units": "m2 s-2"}


@requires_meteo
def test_orography_drops_the_scalar_time_coordinates():
    zs = surface_geopotential().assign_coords(
        forecast_reference_time=np.datetime64("2011-12-15T12:00"),
        step=timedelta(hours=12),
        valid_time=np.datetime64("2011-12-16T00:00"),
    )
    assert {"forecast_reference_time", "step", "valid_time"} <= set(zs.coords)
    res = xsection.orography(zs)
    assert set(res.coords) == {"distance", "latitude"}
    assert res.dims == ("distance",)


# --------------------------------------------------------------------------------------
# surface_pressure
# --------------------------------------------------------------------------------------


def test_surface_pressure():
    xs = model_section()
    res = xsection.surface_pressure(xs)
    assert isinstance(res, xr.DataArray)
    assert res.name == "sp"
    assert res.dims == ("distance",)
    np.testing.assert_allclose(res.values, SURFACE_PRESSURE, rtol=1e-12)
    assert res.attrs == SURFACE_PRESSURE_ATTRS
    np.testing.assert_allclose(res.values[0], 100000.0)
    assert "lnsp" in xs.data_vars  # the input is not modified


def test_surface_pressure_custom_name():
    xs = model_section().rename(lnsp="lps")
    res = xsection.surface_pressure(xs, lnsp="lps")
    np.testing.assert_allclose(res.values, SURFACE_PRESSURE, rtol=1e-12)
    assert res.name == "sp"


def test_surface_pressure_missing_variable():
    xs = model_section().drop_vars("lnsp")
    with pytest.raises(ValueError, match="variable 'lnsp' not found"):
        xsection.surface_pressure(xs)


def test_surface_pressure_must_be_on_distance():
    xs = model_section()
    xs["lnsp"] = (("level", "distance"), np.tile(np.log(SURFACE_PRESSURE), (LEVELS.size, 1)))
    with pytest.raises(ValueError, match=r"variable 'lnsp' must have the dimension \('distance',\)"):
        xsection.surface_pressure(xs)


# --------------------------------------------------------------------------------------
# cross_section on a synthetic lat/lon grid (offline: needs earthkit-geo, not earthkit-data)
# --------------------------------------------------------------------------------------


@requires_geo
def test_cross_section_surface_data_has_no_vertical_dimension():
    # surface data has no vertical dimension: the result is on "distance" only
    xs = xsection.cross_section(gridded_dataset(vdim=None), SECTION_LATS, SECTION_LONS)
    assert xs["sp"].dims == ("distance",)
    assert set(xs.sizes) == {"distance"}
    np.testing.assert_allclose(xs["sp"].values, 100000.0)
    # asking for levels on such data fails, naming the requested vertical_dim
    with pytest.raises(ValueError, match=r"levels cannot be selected: data has no 'level' dimension"):
        xsection.cross_section(gridded_dataset(vdim=None), SECTION_LATS, SECTION_LONS, levels=[500])
    with pytest.raises(ValueError, match=r"data has no 'plev' dimension"):
        xsection.cross_section(
            gridded_dataset(vdim=None), SECTION_LATS, SECTION_LONS, vertical_dim="plev", levels=[500]
        )


@requires_geo
@pytest.mark.parametrize("vdim", ["plev", "isobaricInhPa", "hybrid"])
def test_cross_section_detects_the_vertical_dim_by_name(vdim):
    ds = gridded_dataset(vdim=vdim).transpose("latitude", "longitude", vdim)
    xs = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS)
    assert xs["t"].dims == (vdim, "distance")
    # the dim keeps its name and is sorted ascending; its coordinate gets axis="Z"
    np.testing.assert_array_equal(xs[vdim].values, sorted(GRID_LEVELS))
    assert xs[vdim].attrs["axis"] == "Z"
    assert xs["sp"].dims == ("distance",)
    assert xs["distance"].attrs == DISTANCE_ATTRS


@requires_geo
@pytest.mark.parametrize(
    "attrs", [{"axis": "Z"}, {"positive": "down"}, {"standard_name": "atmosphere_hybrid_height_coordinate"}]
)
def test_cross_section_detects_the_vertical_dim_from_the_coordinate_attributes(attrs):
    ds = gridded_dataset(vdim="native", level_attrs=attrs)
    xs = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS)
    assert xs["t"].dims == ("native", "distance")
    np.testing.assert_array_equal(xs["native"].values, sorted(GRID_LEVELS))
    assert xs["native"].attrs["axis"] == "Z"
    for key, value in attrs.items():
        assert xs["native"].attrs[key] == value, "the attributes of the input are kept"


@requires_geo
def test_cross_section_detected_vertical_dim_keeps_the_other_dimensions_in_front():
    ds = gridded_dataset(vdim="isobaricInhPa", level_attrs={"units": "hPa"}).expand_dims(step=[0, 1])
    xs = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS)
    assert xs["t"].dims == ("step", "isobaricInhPa", "distance")
    assert xs["sp"].dims == ("step", "distance")
    assert "axis" in xs["isobaricInhPa"].attrs


@requires_geo
def test_cross_section_logs_the_detected_vertical_dim(caplog):
    with caplog.at_level(logging.INFO, logger="earthkit.transforms.xsection._xsection"):
        xsection.cross_section(gridded_dataset(vdim="plev"), SECTION_LATS, SECTION_LONS)
    messages = [record.getMessage() for record in caplog.records if record.levelno >= logging.INFO]
    assert any("vertical dimension 'level' is not in the data" in m and "'plev'" in m for m in messages)


@requires_geo
def test_cross_section_levels_on_a_detected_vertical_dim():
    attrs = {"units": "hPa", "positive": "down", "standard_name": "air_pressure"}
    ds = gridded_dataset(vdim="isobaricInhPa", level_attrs=attrs)
    selected = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS, levels=[700, 1000])
    assert selected["t"].dims == ("isobaricInhPa", "distance")
    np.testing.assert_array_equal(selected["isobaricInhPa"].values, [700.0, 1000.0])
    # the levels are sorted, whichever order they are requested in
    reversed_order = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS, levels=[1000, 700])
    np.testing.assert_array_equal(reversed_order["isobaricInhPa"].values, [700.0, 1000.0])
    # variables without the vertical dimension are not affected
    assert selected["sp"].dims == ("distance",)
    with pytest.raises(ValueError, match=r"levels \[600\] are missing in data"):
        xsection.cross_section(ds, SECTION_LATS, SECTION_LONS, levels=[700, 600])


@requires_geo
def test_cross_section_explicit_vertical_dim_is_used_even_when_others_look_vertical():
    # "plev" and "hybrid" both look vertical: detection cannot decide, but the explicit "plev" is used
    ds = gridded_dataset(vdim="plev", level_attrs={"units": "hPa"})
    ds = ds.assign_coords(hybrid=("hybrid", [1.0, 2.0, 3.0], {"positive": "down"}))
    ds["q"] = (("hybrid", "latitude", "longitude"), np.zeros((3, *GRID_SHAPE)))
    with pytest.raises(ValueError, match="look vertical"):
        xsection.cross_section(ds, SECTION_LATS, SECTION_LONS)
    xs = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS, vertical_dim="plev")
    assert xs["t"].dims == ("plev", "distance")
    assert "axis" in xs["plev"].attrs
    assert xs["q"].dims == ("hybrid", "distance"), "the other dimension keeps its own place and attributes"
    assert "axis" not in xs["hybrid"].attrs


@requires_geo
def test_cross_section_ambiguous_vertical_dim_lists_the_candidates():
    ds = gridded_dataset(vdim="hybrid", level_attrs={"positive": "down"})
    ds = ds.assign_coords(plev=("plev", [100.0, 200.0, 300.0], {"standard_name": "air_pressure"}))
    ds["q"] = (("plev", "latitude", "longitude"), np.zeros((3, *GRID_SHAPE)))
    with pytest.raises(ValueError, match="look vertical") as excinfo:
        xsection.cross_section(ds, SECTION_LATS, SECTION_LONS, levels=[200])
    message = str(excinfo.value)
    assert "'hybrid'" in message and "'plev'" in message and "vertical_dim" in message


# --------------------------------------------------------------------------------------
# cross_section on a vertical dimension without a coordinate
# --------------------------------------------------------------------------------------


@requires_geo
@pytest.mark.parametrize("vdim", ["plev", "isobaricInhPa", "hybrid"])
def test_cross_section_detected_vertical_dim_without_coordinate_gets_its_position(vdim):
    # the dimension is only a dim: its positional coordinate must still appear with axis="Z"
    ds = gridded_dataset(vdim=vdim).drop_vars(vdim)
    assert vdim in ds.dims and vdim not in ds.coords
    xs = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS)
    assert xs["t"].dims == (vdim, "distance"), "the vertical dim stays just before distance"
    assert vdim in xs.coords
    np.testing.assert_array_equal(xs[vdim].values, np.arange(len(GRID_LEVELS)))
    assert xs[vdim].attrs["axis"] == "Z"
    assert xs["sp"].dims == ("distance",)


@requires_geo
def test_cross_section_explicit_vertical_dim_without_coordinate_gets_its_position():
    # "native" has no attributes and no known vertical name: only the explicit choice finds it
    ds = gridded_dataset(vdim="native").drop_vars("native")
    assert _xs._vertical_candidates(ds) == []
    xs = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS, vertical_dim="native")
    assert xs["t"].dims == ("native", "distance")
    np.testing.assert_array_equal(xs["native"].values, np.arange(len(GRID_LEVELS)))
    assert xs["native"].attrs["axis"] == "Z"


@requires_geo
def test_cross_section_dataarray_vertical_dim_without_coordinate_gets_its_position():
    da = gridded_dataset(vdim="plev")["t"].drop_vars("plev")
    xs = xsection.cross_section(da, SECTION_LATS, SECTION_LONS)
    assert xs.dims == ("plev", "distance")
    np.testing.assert_array_equal(xs["plev"].values, np.arange(len(GRID_LEVELS)))
    assert xs["plev"].attrs["axis"] == "Z"


@requires_geo
def test_cross_section_levels_and_values_of_a_vertical_dim_without_coordinate():
    # the materialised coordinate holds the data in place: the levels are the positions and
    # the regridded values are those of the same data with an (already sorted) coordinate
    levels = (1.0, 2.0, 3.0, 4.0)
    ds = gridded_dataset(vdim="plev", levels=levels)
    coordless = ds.drop_vars("plev")
    with_coords = xsection.cross_section(ds, SECTION_LATS, SECTION_LONS)
    xs = xsection.cross_section(coordless, SECTION_LATS, SECTION_LONS)
    np.testing.assert_array_equal(xs["plev"].values, [0, 1, 2, 3])
    np.testing.assert_array_equal(xs["t"].values, with_coords["t"].values)

    # levels refer to the positional values and are kept in ascending order whichever way they are given
    selected = xsection.cross_section(coordless, SECTION_LATS, SECTION_LONS, levels=[3, 1])
    np.testing.assert_array_equal(selected["plev"].values, [1, 3])
    np.testing.assert_array_equal(selected["t"].values, xs["t"].isel(plev=[1, 3]).values)
    with pytest.raises(ValueError, match=r"levels \[4, 7\] are missing in data"):
        xsection.cross_section(coordless, SECTION_LATS, SECTION_LONS, levels=[4, 2, 7])

    # the vertical dimension stays just before "distance", also behind leading dimensions
    stepped = xsection.cross_section(coordless.expand_dims(step=[0, 1]), SECTION_LATS, SECTION_LONS)
    assert stepped["t"].dims == ("step", "plev", "distance")
    assert "axis" in stepped["plev"].attrs


# --------------------------------------------------------------------------------------
# sample data
# --------------------------------------------------------------------------------------


# The errors that mean a sample file could not be fetched over the network. Anything else, a
# PermissionError from the earthkit-data cache or a decoding failure for example, is a problem with
# this machine or with the test itself and must not be turned into a skip.
DOWNLOAD_ERRORS = [
    ConnectionError,  # covers ConnectionRefusedError, ConnectionResetError and ConnectionAbortedError
    TimeoutError,
    socket.timeout,  # the same class as TimeoutError since Python 3.10
    socket.gaierror,  # the name of the sample data server cannot be resolved
    urllib.error.URLError,
    http.client.HTTPException,
]
if requests is not None:
    # earthkit-data downloads sample files with requests. Its errors wrap the socket and urllib3 ones
    # above, but they do not inherit from them, so they are listed as well: ConnectionError covers
    # SSLError and ProxyError, Timeout covers ConnectTimeout and ReadTimeout.
    DOWNLOAD_ERRORS += [
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,  # the transfer was interrupted
    ]
DOWNLOAD_ERRORS = tuple(DOWNLOAD_ERRORS)


def _is_download_error(exc):
    """Whether an exception raised while downloading a sample file is a network failure."""
    # An HTTP error means the server answered, so it is looked at before the general check at the
    # end. urllib's HTTPError inherits from URLError, one of the DOWNLOAD_ERRORS, and a 4xx, a file
    # the server does not have for example, is a problem with this test and must not be skipped.
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500
    if requests is not None and isinstance(exc, requests.exceptions.HTTPError):
        status = getattr(exc.response, "status_code", None)
        # the server answered: 5xx is its problem, 4xx means this test asks for the wrong file
        return status is not None and status >= 500
    return isinstance(exc, DOWNLOAD_ERRORS)


def _sample(name):
    """Load a sample file with earthkit-data, skipping the test only when the download fails."""
    if ekd is None:
        pytest.skip("earthkit-data is not available")
    # `from_source` is the step that downloads the file, so only its errors can be network failures.
    # Reading and decoding it happens in `to_fieldlist()`, outside the try, and must fail the test.
    try:
        source = ekd.from_source("sample", name)
    except Exception as exc:
        if not _is_download_error(exc):
            raise
        pytest.skip(f"cannot download the sample file '{name}': {type(exc).__name__}: {exc}")
    return source.to_fieldlist()


def _as_xarray(fields):
    """The xarray Dataset that :func:`cross_section` builds from a fieldlist, as an input of its own.

    Using the same ``to_xarray()`` call as the fieldlist path of ``cross_section`` keeps the
    forecast time (``forecast_reference_time``, ``step`` and the ``valid_time`` coordinate) in
    the input, so the time coordinates of the results can be checked and the two input kinds
    compared. ``cross_section`` squeezes those dims when they have a single value, but only
    for the dims it added from a fieldlist itself; :func:`_squeeze_time` does the same here.
    """
    return fields.to_xarray(ensure_dims=["forecast_reference_time", "step"], add_valid_time_coord=True)


def _squeeze_time(obj):
    """Drop the size-1 ``forecast_reference_time`` and ``step`` dims of a cross-section result.

    This is what :func:`cross_section` does for a fieldlist input only; applying it to the
    result of an xarray input makes the two comparable. It is a no-op when the dims are
    already gone or have several values.
    """
    for dim in ("forecast_reference_time", "step"):
        if obj.sizes.get(dim) == 1:
            obj = obj.squeeze(dim)
    return obj


def _input(fields, input_kind):
    """The sample data as a fieldlist (``grib``) or as the equivalent xarray Dataset (``xarray``)."""
    return fields if input_kind == "grib" else _as_xarray(fields)


@requires_data
def test_sample_helper_skips_when_the_connection_fails(monkeypatch):
    def connection_error(*args, **kwargs):
        raise ConnectionError("no route to the sample data server")

    monkeypatch.setattr(ekd, "from_source", connection_error)
    with pytest.raises(pytest.skip.Exception, match="cannot download the sample file"):
        _sample("xs_pl_input.grib1")


@requires_data
def test_sample_helper_skips_when_the_server_is_down(monkeypatch):
    class Response:
        status_code = 503

    def server_error(*args, **kwargs):
        raise requests.exceptions.HTTPError("503 Server Error", response=Response())

    monkeypatch.setattr(ekd, "from_source", server_error)
    with pytest.raises(pytest.skip.Exception):
        _sample("xs_pl_input.grib1")


@requires_data
def test_sample_helper_does_not_skip_on_other_errors(monkeypatch):
    def value_error(*args, **kwargs):
        raise ValueError("cannot decode this file")

    monkeypatch.setattr(ekd, "from_source", value_error)
    with pytest.raises(ValueError, match="cannot decode"):
        _sample("xs_pl_input.grib1")

    class Response:
        status_code = 404

    def missing_file(*args, **kwargs):
        raise requests.exceptions.HTTPError("404 Client Error", response=Response())

    monkeypatch.setattr(ekd, "from_source", missing_file)
    with pytest.raises(requests.exceptions.HTTPError, match="404"):
        _sample("no_such_file_on_the_server.grib1")


class _Response:
    """The part of a requests response the helper looks at."""

    def __init__(self, status_code):
        self.status_code = status_code


def _urllib_http_error(status_code, message):
    """The error urllib raises when the server answers with an HTTP status, as earthkit-data does."""
    return urllib.error.HTTPError("https://apps.ecmwf.int/xs_pl_input.grib1", status_code, message, None, None)


def _http_error_id(error):
    """The library that raised an HTTP error and the status it reports, for the id of a test."""
    status = getattr(error, "code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return f"{type(error).__module__.split('.')[0]}-{type(error).__name__}-{status}"


# the server answered and refused: 4xx means this test asks for the wrong file, it must fail, not be
# skipped. urllib's HTTPError inherits from URLError, one of the DOWNLOAD_ERRORS, so it needs its own check
CLIENT_ERRORS = [_urllib_http_error(403, "Forbidden"), _urllib_http_error(404, "Not Found")]
if requests is not None:
    CLIENT_ERRORS += [
        requests.exceptions.HTTPError("403 Client Error", response=_Response(403)),
        requests.exceptions.HTTPError("404 Client Error", response=_Response(404)),
        requests.exceptions.HTTPError("no response attached"),
    ]

# the server answered and could not do its job: 5xx is not this test's problem, it is skipped
SERVER_ERRORS = [_urllib_http_error(500, "Internal Server Error"), _urllib_http_error(503, "Service Unavailable")]
if requests is not None:
    SERVER_ERRORS += [
        requests.exceptions.HTTPError("500 Server Error", response=_Response(500)),
        requests.exceptions.HTTPError("503 Server Error", response=_Response(503)),
    ]


@pytest.mark.parametrize("error", CLIENT_ERRORS, ids=_http_error_id)
def test_an_http_client_error_is_not_a_download_error(error):
    assert _is_download_error(error) is False, "a 4xx answer says this test asks for the wrong file"


@pytest.mark.parametrize("error", SERVER_ERRORS, ids=_http_error_id)
def test_an_http_server_error_is_a_download_error(error):
    assert _is_download_error(error) is True, "a 5xx answer is a failure of the download"


@requires_data
@pytest.mark.parametrize("error", CLIENT_ERRORS, ids=_http_error_id)
def test_sample_helper_does_not_skip_on_an_http_client_error(monkeypatch, error):
    """A 4xx answer from the server, urllib's HTTPError included, must reach the test."""

    def failing_from_source(*args, **kwargs):
        raise error

    monkeypatch.setattr(ekd, "from_source", failing_from_source)
    with pytest.raises(type(error)) as excinfo:
        _sample("no_such_file_on_the_server.grib1")
    assert excinfo.value is error, "the 4xx must not be turned into a skip"


@requires_data
@pytest.mark.parametrize("error", SERVER_ERRORS, ids=_http_error_id)
def test_sample_helper_skips_on_an_http_server_error(monkeypatch, error):
    """A 5xx answer is the server's problem, whichever library reports it."""

    def failing_from_source(*args, **kwargs):
        raise error

    monkeypatch.setattr(ekd, "from_source", failing_from_source)
    with pytest.raises(pytest.skip.Exception, match="cannot download the sample file"):
        _sample("xs_pl_input.grib1")


# the failures of a download: no answer from the server, or an answer that says the server could not do it
DOWNLOAD_FAILURES = [
    ConnectionRefusedError(111, "connection refused"),
    ConnectionResetError(104, "connection reset by peer"),
    ConnectionAbortedError(103, "connection aborted"),
    BrokenPipeError(32, "broken pipe"),
    TimeoutError("the read timed out"),
    socket.timeout("the connection timed out"),
    socket.gaierror(-2, "name or service not known"),
    urllib.error.URLError("no route to the host"),
    http.client.BadStatusLine("garbage from the proxy"),
    http.client.IncompleteRead(b"only a part of the file"),
    http.client.RemoteDisconnected("the server closed the connection"),
]
if requests is not None:
    DOWNLOAD_FAILURES += [
        requests.exceptions.ConnectionError("failed to establish a new connection"),
        requests.exceptions.SSLError("certificate verify failed"),
        requests.exceptions.ProxyError("cannot connect to the proxy"),
        requests.exceptions.ConnectTimeout("connect timed out"),
        requests.exceptions.ReadTimeout("read timed out"),
        requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead"),
        requests.exceptions.HTTPError("500 Server Error", response=_Response(500)),
        requests.exceptions.HTTPError("502 Bad Gateway", response=_Response(502)),
        requests.exceptions.HTTPError("504 Gateway Timeout", response=_Response(504)),
    ]

# everything else that can go wrong while loading a sample file: local files, cache and decoding
LOCAL_FAILURES = [
    PermissionError(13, "permission denied for the earthkit-data cache"),
    FileNotFoundError(2, "the cached file is gone"),
    IsADirectoryError(21, "the cache entry is a directory"),
    OSError(5, "an operating system error that is not a connection error"),
    ValueError("cannot decode this file"),
    TypeError("not a fieldlist"),
    RuntimeError("the reader gave up"),
]


@requires_data
@pytest.mark.parametrize("failure", DOWNLOAD_FAILURES, ids=lambda failure: type(failure).__name__)
def test_sample_helper_skips_on_every_download_failure(monkeypatch, failure):
    def failing_from_source(*args, **kwargs):
        raise failure

    monkeypatch.setattr(ekd, "from_source", failing_from_source)
    with pytest.raises(pytest.skip.Exception, match="cannot download the sample file"):
        _sample("xs_pl_input.grib1")


@requires_data
@pytest.mark.parametrize("failure", LOCAL_FAILURES, ids=lambda failure: type(failure).__name__)
def test_sample_helper_does_not_skip_on_a_local_failure_of_the_download_step(monkeypatch, failure):
    """A cache or filesystem error while the file is fetched is a problem with this machine, not with the network."""

    def failing_from_source(*args, **kwargs):
        raise failure

    monkeypatch.setattr(ekd, "from_source", failing_from_source)
    with pytest.raises(type(failure)) as excinfo:
        _sample("xs_pl_input.grib1")
    assert excinfo.value is failure, "the helper must let the original error through"


@requires_data
@pytest.mark.parametrize("failure", LOCAL_FAILURES, ids=lambda failure: type(failure).__name__)
def test_sample_helper_does_not_skip_when_the_downloaded_file_cannot_be_read(monkeypatch, failure):
    """`to_fieldlist` reads and decodes the downloaded file, its errors must fail the test."""

    class FailingSource:
        def to_fieldlist(self):
            raise failure

    monkeypatch.setattr(ekd, "from_source", lambda *args, **kwargs: FailingSource())
    with pytest.raises(type(failure)) as excinfo:
        _sample("xs_pl_input.grib1")
    assert excinfo.value is failure, "the error of to_fieldlist must not be turned into a skip"


@requires_data
def test_sample_helper_only_skips_on_the_download_step(monkeypatch):
    """Even a connection error after the download is not skipped: only the download can be a network failure."""

    class FailingSource:
        def to_fieldlist(self):
            raise ConnectionError("no route to the sample data server")

    monkeypatch.setattr(ekd, "from_source", lambda *args, **kwargs: FailingSource())
    with pytest.raises(ConnectionError, match="no route"):
        _sample("xs_pl_input.grib1")


@pytest.fixture(scope="module")
def pl_fields():
    """Temperature, wind and surface pressure on pressure levels, at three steps, on a 1 degree grid."""
    return _sample("xs_pl_input.grib1")


# the line of the tutorials: (40 N, 10 W) to (56 N, 10 E), a great circle about 2300 km long
LINE_LATS = [40, 56]
LINE_LONS = [-10, 10]
LINE_KM = 2302.1


def _line(n=40):
    lats, lons = sample_polyline(LINE_LATS, LINE_LONS, n=n)
    return np.asarray(lats), np.asarray(lons)


@requires_data
@requires_geo
@pytest.mark.parametrize("input_kind", ["grib", "xarray", "dataarray"])
def test_cross_section_result_follows_the_input(pl_fields, input_kind):
    fields = pl_fields.sel({"parameter.variable": "t", "time.step": timedelta(hours=12)})
    data = _input(fields, input_kind)
    if input_kind == "dataarray":
        data = data["t"]

    lats, lons = _line()
    xs = xsection.cross_section(data, lats, lons)

    if input_kind == "dataarray":
        assert isinstance(xs, xr.DataArray)
        assert xs.name == "t"
    else:
        assert isinstance(xs, xr.Dataset)
        assert "t" in xs.data_vars

    # cross_section squeezes the single-value time dims it added from a fieldlist itself, an
    # xarray or DataArray input keeps them: the only assertion that depends on the input kind
    if input_kind == "grib":
        assert dict(xs.sizes) == {"level": 6, "distance": lats.size}
    else:
        assert dict(xs.sizes) == {"forecast_reference_time": 1, "step": 1, "level": 6, "distance": lats.size}
        xs = _squeeze_time(xs)

    temperature = xs if input_kind == "dataarray" else xs["t"]
    assert temperature.dims == ("level", "distance")
    assert temperature.shape == (6, lats.size)
    np.testing.assert_array_equal(xs["level"].values, [300, 400, 500, 700, 850, 1000])
    assert xs["level"].attrs["axis"] == "Z"
    assert temperature.attrs["units"] == "kelvin"
    assert temperature.attrs["standard_name"] == "air_temperature"


@requires_data
@requires_geo
@pytest.mark.parametrize("n", [3, 40])
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_cross_section_distance_and_position(pl_fields, n, input_kind):
    fields = pl_fields.sel({"parameter.variable": "t", "time.step": timedelta(hours=12)})
    lats, lons = _line(n=n)
    xs = xsection.cross_section(_input(fields, input_kind), lats, lons)

    # the coordinates of the line are on "distance" only, whichever input kind was used:
    # the time dims a Dataset input keeps (and a fieldlist one loses to the squeeze) are
    # leading dimensions and do not touch them
    distance = xs["distance"].values
    assert distance[0] == 0.0
    assert np.all(np.diff(distance) > 0)
    assert distance.size == n
    # the length of the line does not depend on how it is sampled
    np.testing.assert_allclose(distance[-1], LINE_KM, rtol=1e-3)
    np.testing.assert_allclose(xs["latitude"].values, lats)
    np.testing.assert_allclose(xs["longitude"].values, lons)
    assert xs["distance"].attrs == DISTANCE_ATTRS
    assert xs["latitude"].attrs == LATITUDE_ATTRS
    assert xs["longitude"].attrs == LONGITUDE_ATTRS
    assert xs["latitude"].dims == ("distance",)


@requires_data
@requires_geo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_cross_section_keeps_the_forecast_time(pl_fields, input_kind):
    """The forecast time of a fieldlist with several steps stays in the cross-section."""
    fields = pl_fields.sel({"parameter.variable": ["t", "sp"]})
    xs = xsection.cross_section(_input(fields, input_kind), *_line())

    # only the fieldlist loses its single-value forecast_reference_time dim: cross_section
    # squeezes the time dims it added from the fieldlist itself, a Dataset input keeps them
    lead = () if input_kind == "grib" else ("forecast_reference_time",)
    assert xs["t"].dims == lead + ("step", "level", "distance")
    # the surface pressure has no level dimension, it stays on (step, distance)
    assert xs["sp"].dims == lead + ("step", "distance")
    assert xs.sizes["step"] == 3
    for coord in ("forecast_reference_time", "step", "valid_time"):
        assert coord in xs.coords
    assert sorted(step.item().total_seconds() for step in xs["step"].values) == [12 * 3600, 18 * 3600, 24 * 3600]
    if input_kind == "grib":
        # the single forecast_reference_time dim is squeezed away, valid_time ends up on step only
        assert xs["valid_time"].dims == ("step",)
    else:
        # the Dataset input has both time dims, and valid_time is defined on the pair
        assert xs["valid_time"].dims == ("forecast_reference_time", "step")
    assert bool((xs["valid_time"] > xs["forecast_reference_time"]).all())


@requires_data
@requires_geo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_cross_section_time_coordinates_of_one_step(pl_fields, input_kind):
    fields = pl_fields.sel({"parameter.variable": ["t", "sp"], "time.step": timedelta(hours=12)})
    xs = xsection.cross_section(_input(fields, input_kind), *_line())

    if input_kind == "grib":
        # the forecast_reference_time and step dims were added by the conversion inside
        # cross_section, which squeezes them again: only a fieldlist gives scalar times
        assert dict(xs.sizes) == {"level": 6, "distance": 40}
        assert xs["forecast_reference_time"].dims == ()
        assert xs["step"].dims == ()
        assert xs["valid_time"].dims == ()
    else:
        # the Dataset input brings the time dims in, cross_section leaves them as they are,
        # and valid_time stays defined on both of them
        assert dict(xs.sizes) == {"forecast_reference_time": 1, "step": 1, "level": 6, "distance": 40}
        assert xs["forecast_reference_time"].dims == ("forecast_reference_time",)
        assert xs["step"].dims == ("step",)
        assert xs["valid_time"].dims == ("forecast_reference_time", "step")


@requires_data
@requires_geo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_cross_section_levels(pl_fields, input_kind):
    fields = pl_fields.sel({"parameter.variable": ["t", "sp"], "time.step": timedelta(hours=12)})
    lats, lons = _line()
    data = _input(fields, input_kind)
    # the squeeze drops the single-value time dims a Dataset input keeps; cross_section has
    # already done it for the fieldlist one (see test_cross_section_time_coordinates_of_one_step)
    full = _squeeze_time(xsection.cross_section(data, lats, lons))
    selected = _squeeze_time(xsection.cross_section(data, lats, lons, levels=[500, 850]))

    np.testing.assert_array_equal(selected["level"].values, [500, 850])
    np.testing.assert_allclose(selected["t"].values, full.sel(level=[500, 850])["t"].values)

    # the levels are sorted, whichever order they are requested in
    reversed_order = _squeeze_time(xsection.cross_section(data, lats, lons, levels=[850, 500]))
    np.testing.assert_array_equal(reversed_order["level"].values, [500, 850])

    # variables without a level dimension are not affected
    assert selected["sp"].dims == ("distance",)
    np.testing.assert_allclose(selected["sp"].values, full["sp"].values)


@requires_data
@requires_geo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_cross_section_keeps_the_global_attributes(pl_fields, input_kind):
    fields = pl_fields.sel({"parameter.variable": "t", "time.step": timedelta(hours=12)})
    # the fieldlist is converted with this very to_xarray() call inside cross_section, so its
    # global attributes are the ones the Dataset input has too
    dataset = _as_xarray(fields)
    xs = xsection.cross_section(_input(fields, input_kind), *_line())
    assert xs.attrs["Conventions"] == dataset.attrs["Conventions"]
    assert "_earthkit" not in xs.attrs


@requires_data
@requires_geo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_cross_section_does_not_modify_the_input(pl_fields, input_kind):
    fields = pl_fields.sel({"parameter.variable": "t", "time.step": timedelta(hours=12)})
    if input_kind == "grib":
        # cross_section only reads the fieldlist: a conversion afterwards gives the same fields
        before = _as_xarray(fields)
        count = len(fields)
        xsection.cross_section(fields, *_line())
        assert len(fields) == count, "the fieldlist must not be modified"
        xr.testing.assert_identical(_as_xarray(fields), before)
    else:
        dataset = _as_xarray(fields)
        sizes = dict(dataset.sizes)
        variables = list(dataset.data_vars)
        xsection.cross_section(dataset, *_line())
        assert dict(dataset.sizes) == sizes
        assert list(dataset.data_vars) == variables


@requires_data
@requires_geo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_cross_section_errors(pl_fields, input_kind):
    fields = pl_fields.sel({"parameter.variable": "t", "time.step": timedelta(hours=12)})
    data = _input(fields, input_kind)
    lats, lons = _line()

    with pytest.raises(ValueError, match="same length"):
        xsection.cross_section(data, lats, lons[:-1])
    with pytest.raises(ValueError, match="must be 1-D arrays"):
        xsection.cross_section(data, [lats, lats], [lons, lons])
    with pytest.raises(TypeError, match="must be a fieldlist, an xarray.Dataset or an xarray.DataArray"):
        xsection.cross_section("not data", lats, lons)
    with pytest.raises(ValueError, match=r"levels \[999, 1001\] are missing in data"):
        xsection.cross_section(data, lats, lons, levels=[999, 500, 1001])
    if input_kind == "grib":
        # a fieldlist of surface fields only has no level dimension to select levels on
        no_levels = pl_fields.sel({"parameter.variable": "sp", "time.step": timedelta(hours=12)})
    else:
        no_levels = data.isel(level=0)
    with pytest.raises(ValueError, match="data has no 'level' dimension"):
        xsection.cross_section(no_levels, lats, lons, levels=[500])


@requires_data
@requires_geo
def test_cross_section_of_fields_on_incompatible_steps():
    """Fields that earthkit-data cannot put in one Dataset (here: model levels and step 0 orography) are refused."""
    fields = _sample("xs_ml_wind_orog.grib")
    with pytest.raises(ValueError, match="cannot convert data to xarray"):
        xsection.cross_section(fields, *_line())


@requires_data
@requires_geo
@requires_meteo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_model_level_chain_on_sample_data(input_kind):
    """cross_section -> surface_pressure -> _vector_components on model levels."""
    fields = _sample("joachim_ml.grib")
    lats, lons = np.asarray(sample_polyline([48.32, 40.43], [1.18, 2.44], n=60, method="linear"))
    data = _input(fields.sel({"parameter.variable": ["u", "v", "t", "lnsp"]}), input_kind)
    # the single-value time dims of a Dataset input are kept by cross_section (only the ones
    # it adds from a fieldlist are squeezed); dropping them gives the fieldlist result
    xs = _squeeze_time(xsection.cross_section(data, lats, lons))

    assert xs["t"].dims == ("level", "distance")
    assert xs["lnsp"].dims == ("distance",)
    # the model levels of this file are the whole column, numbered from 1 down to the lowest one
    np.testing.assert_array_equal(xs["level"].values, np.arange(1, xs.sizes["level"] + 1))
    np.testing.assert_allclose(xs["distance"].values[-1], _xs._cumulative_distance(lats, lons)[-1], rtol=1e-12)

    sp = xsection.surface_pressure(xs)
    assert sp.attrs == SURFACE_PRESSURE_ATTRS
    assert 70000 < sp.values.min() < sp.values.max() < 106000  # the line crosses the Pyrenees

    rotated = _xs._vector_components(xs, method="linear")
    np.testing.assert_allclose(
        np.hypot(rotated["wn"].values, rotated["wp"].values),
        np.hypot(rotated["u"].values, rotated["v"].values),
        atol=1e-9,
    )


@requires_data
@requires_geo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_vector_cross_section_on_sample_data(pl_fields, input_kind):
    """vector_cross_section end to end: the whole cross-section plus the rotated components."""
    fields = pl_fields.sel({"parameter.variable": ["u", "v", "t"], "time.step": timedelta(hours=12)})
    lats, lons = _line()
    data = _input(fields, input_kind)
    # the squeeze drops the single-value time dims a Dataset input keeps, see
    # test_cross_section_time_coordinates_of_one_step; it is a no-op for the fieldlist one
    res = _squeeze_time(xsection.vector_cross_section(data, lats, lons, levels=[500, 850]))

    # all the input variables are kept, the two components are added
    assert set(res.data_vars) == {"u", "v", "t", "wn", "wp"}
    assert res["wn"].dims == ("level", "distance")
    np.testing.assert_array_equal(res["level"].values, [500, 850])

    # the same values as cross_section followed by _vector_components
    xs = _squeeze_time(xsection.cross_section(data, lats, lons, levels=[500, 850]))
    expected = _xs._vector_components(xs)
    for name in ("wn", "wp"):
        xr.testing.assert_identical(res[name], expected[name])
    xr.testing.assert_identical(res["t"], xs["t"])

    # the components of this vector are labelled with the long_name of u
    assert res["wn"].attrs["long_name"].startswith("component of U component of wind normal")
    assert res["wn"].attrs["units"] == "meter / second"

    # the rotation does not change the magnitude of the vector
    np.testing.assert_allclose(
        np.hypot(res["wn"].values, res["wp"].values),
        np.hypot(res["u"].values, res["v"].values),
        atol=1e-9,
    )


@requires_data
@requires_geo
@requires_meteo
@pytest.mark.parametrize("input_kind", ["grib", "xarray"])
def test_surface_pressure_and_orography_on_sample_data(input_kind):
    """Surface pressure and orography from a file with temperature, humidity and surface geopotential."""
    fields = _sample("xs_ml_wind_orog.grib")
    lats, lons = np.asarray(sample_polyline([37.1, 37.3], [-104.4, -89.5], n=50, method="linear"))

    # the surface geopotential is at another step than the model-level fields, so it needs its own call
    model_levels = _input(fields.sel({"parameter.variable": ["t", "q", "lnsp"]}), input_kind)
    surface_z = _input(fields.sel({"parameter.variable": "z"}), input_kind)
    # cross_section keeps the single-value time dims of a Dataset input and squeezes those it
    # added from a fieldlist; the squeeze gives both input kinds the fieldlist shape, which
    # surface_pressure (distance only) and orography (scalar times dropped) need
    xs = _squeeze_time(xsection.cross_section(model_levels, lats, lons))
    zs = _squeeze_time(xsection.cross_section(surface_z, lats, lons)["z"])

    assert xs["t"].dims == ("level", "distance")
    assert xs["lnsp"].dims == ("distance",)

    sp = xsection.surface_pressure(xs)
    assert sp.name == "sp"
    assert sp.dims == ("distance",)
    assert sp.attrs == SURFACE_PRESSURE_ATTRS

    orography = xsection.orography(zs)
    assert orography.name == "orography"
    assert orography.dims == ("distance",)
    assert "step" not in orography.coords
    assert 0 < orography.values.min() < orography.values.max() < 3000  # from the plains to the Rockies


@requires_data
@requires_geo
@requires_meteo
@pytest.mark.parametrize("input_kind", ["grib", "xarray", "dataarray"])
def test_geometric_height_of_pressure_levels_on_sample_data(input_kind):
    fields = _sample("xs_pl_orog.grib")
    lats, lons = np.asarray(sample_polyline([50.21, 40.82], [-91.82, -84.71], n=50, method="linear"))
    data = _input(fields.sel({"parameter.variable": ["t", "z"], "vertical.level_type": "pressure"}), input_kind)
    if input_kind == "dataarray":
        data = data["z"]

    if input_kind == "dataarray":
        # geometric_height takes a DataArray: regridding the "z" variable on its own uses it
        z = xsection.cross_section(data, lats, lons)
        xs = z.to_dataset(name="z")
    else:
        xs = xsection.cross_section(data, lats, lons)
        z = xs["z"]
    # the xarray inputs keep their single-value time dims, see
    # test_cross_section_time_coordinates_of_one_step; a fieldlist result has none left
    xs = _squeeze_time(xs)
    z = _squeeze_time(z)

    height = xsection.geometric_height(z)
    assert height.dims == ("level", "distance")
    assert height.attrs == HEIGHT_ATTRS
    np.testing.assert_allclose(height.values, geometric_height_from_z(xs["z"].values), rtol=1e-12)
    # the levels go from 300 to 1000 hPa: the height decreases as the level number (pressure) increases
    np.testing.assert_array_equal(xs["level"].values, sorted(xs["level"].values))
    assert np.all(np.diff(height.values, axis=0) < 0)
    assert 8000 < height.values[0].mean() < 12000  # the 300 hPa level is around 9 km
    assert 0 < height.values[-1].mean() < 1500  # the 1000 hPa level is near the ground


@requires_data
@requires_geo
def test_cross_section_detects_a_renamed_vertical_dim(pl_fields, caplog):
    """A Dataset whose vertical dim is named after the level type is detected, as the fieldlist "level"."""
    fields = pl_fields.sel({"parameter.variable": "t", "time.step": timedelta(hours=12)})
    dataset = _as_xarray(fields).rename(level="isobaricInhPa")

    with caplog.at_level(logging.INFO, logger="earthkit.transforms.xsection._xsection"):
        by_name = xsection.cross_section(dataset, *_line())
    # "level" is not in the Dataset: the detection found the renamed dimension and said so
    messages = [record.getMessage() for record in caplog.records if record.levelno >= logging.INFO]
    assert any("vertical dimension 'level' is not in the data" in m and "'isobaricInhPa'" in m for m in messages)

    # the result keeps the name of the detected dimension, sorted and labelled as a vertical axis
    assert by_name["t"].dims == ("forecast_reference_time", "step", "isobaricInhPa", "distance")
    assert "level" not in by_name.sizes
    np.testing.assert_array_equal(by_name["isobaricInhPa"].values, [300, 400, 500, 700, 850, 1000])
    assert by_name["isobaricInhPa"].attrs["axis"] == "Z"

    # the same values as the "level" of the fieldlist: the name of the dimension changes nothing
    from_fields = xsection.cross_section(fields, *_line())
    xr.testing.assert_identical(_squeeze_time(by_name).rename(isobaricInhPa="level"), from_fields)

    # asking for the absent "level" explicitly still detects it, and levels are selected on it
    selected = xsection.cross_section(dataset, *_line(), vertical_dim="level", levels=[500, 850])
    np.testing.assert_array_equal(selected["isobaricInhPa"].values, [500, 850])
    xr.testing.assert_identical(
        _squeeze_time(selected).rename(isobaricInhPa="level"),
        xsection.cross_section(fields, *_line(), levels=[500, 850]),
    )


@requires_data
@requires_geo
def test_cross_section_agrees_between_grib_and_xarray_input(pl_fields):
    """The fieldlist path and the same data converted to xarray give the same cross-sections."""
    lats, lons = _line()

    fields = pl_fields.sel({"parameter.variable": ["t", "sp"], "time.step": timedelta(hours=12)})
    from_grib = xsection.cross_section(fields, lats, lons)
    # the squeeze removes the single-value time dims the Dataset input keeps: cross_section
    # only squeezes the ones it added from a fieldlist itself
    from_xarray = _squeeze_time(xsection.cross_section(_as_xarray(fields), lats, lons))
    xr.testing.assert_identical(from_xarray, from_grib)

    wind = pl_fields.sel({"parameter.variable": ["u", "v"], "time.step": timedelta(hours=12)})
    from_grib = xsection.vector_cross_section(wind, lats, lons)
    from_xarray = _squeeze_time(xsection.vector_cross_section(_as_xarray(wind), lats, lons))
    xr.testing.assert_identical(from_xarray, from_grib)
