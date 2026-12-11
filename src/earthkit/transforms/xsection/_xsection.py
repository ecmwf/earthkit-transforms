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

"""Vertical cross-section computations.

Implementation of the functions re-exported by :mod:`earthkit.transforms.xsection`.
earthkit-geo and earthkit-meteo are optional dependencies, imported inside the
functions that need them.
"""

import importlib
import logging

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

# dimensions added when a fieldlist is converted to xarray (squeezed when they have a single value)
_TIME_DIMS = ("forecast_reference_time", "step")

# horizontal, time and regridded-point dimensions; they are never candidates for the vertical dimension
_NON_VERTICAL_DIMS = (
    "values",
    "latitude",
    "lat",
    "longitude",
    "lon",
    "long",
    "x",
    "y",
    "projection_x_coordinate",
    "projection_y_coordinate",
    "forecast_reference_time",
    "step",
    "time",
    "valid_time",
)

# CF standard names of a vertical coordinate
_VERTICAL_STANDARD_NAMES = (
    "air_pressure",
    "air_potential_temperature",
    "altitude",
    "atmosphere_hybrid_height_coordinate",
    "atmosphere_hybrid_sigma_pressure_coordinate",
    "atmosphere_ln_pressure_coordinate",
    "atmosphere_sigma_coordinate",
    "depth",
    "elevation",
    "ertel_potential_vorticity",
    "geopotential_height",
    "height",
    "model_level_number",
    "ocean_sigma_coordinate",
)

# names of vertical dimensions and coordinates, whatever their CF attributes
_VERTICAL_NAMES = (
    "altitude",
    "depth",
    "eta",
    "height",
    "heightAboveGround",
    "hybrid",
    "isobaricInPa",
    "isobaricInhPa",
    "lev",
    "level",
    "levelist",
    "model_level",
    "plev",
    "pressure",
    "sigma",
)

# values of the ``positive`` attribute of a vertical coordinate
_VERTICAL_POSITIVE = ("up", "down")

# CF attributes of the coordinates of the result
_DISTANCE_ATTRS = {"long_name": "distance along the cross-section", "units": "km"}
_LATITUDE_ATTRS = {"standard_name": "latitude", "long_name": "latitude", "units": "degrees_north"}
_LONGITUDE_ATTRS = {"standard_name": "longitude", "long_name": "longitude", "units": "degrees_east"}

# CF attributes of the results of the helpers
_HEIGHT_ATTRS = {"standard_name": "altitude", "long_name": "geometric height", "units": "m"}
_OROGRAPHY_ATTRS = {"standard_name": "surface_altitude", "long_name": "orography", "units": "m"}
_SURFACE_PRESSURE_ATTRS = {"standard_name": "surface_air_pressure", "long_name": "surface pressure", "units": "Pa"}

# templates of the ``long_name`` of the results of _vector_components(); {label} describes the vector
# (see _vector_label)
_NORMAL_LONG_NAME = "component of {label} normal to the cross-section, positive to the left of the direction of travel"
_PARALLEL_LONG_NAME = "component of {label} parallel to the cross-section, positive along the direction of travel"

# scalar coordinates of the forecast time added by cross_section() for a fieldlist
_TIME_COORDS = ("forecast_reference_time", "step", "valid_time")


def _require(module, package):
    """Import an optional dependency, raising a clear ImportError when it is missing.

    Parameters
    ----------
    module: str
        Name of the module to import, e.g. ``"earthkit.geo"``.
    package: str
        Name of the distribution providing it, e.g. ``"earthkit-geo"``, used in the
        error message.

    Returns
    -------
    module
        The imported module.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"this function requires the '{package}' package (module '{module}'), which is not installed. "
            f"Install it with 'pip install {package}' or 'conda install -c conda-forge {package}'."
        ) from exc


def _check_points(lats, lons):
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    if lats.ndim != 1 or lons.ndim != 1:
        raise ValueError(f"lats and lons must be 1-D arrays, got shapes {lats.shape} and {lons.shape}")
    if lats.shape != lons.shape:
        raise ValueError(f"lats and lons must have the same length, got {lats.size} and {lons.size}")
    if lats.size == 0:
        raise ValueError("lats and lons must not be empty")
    return lats, lons


def _cumulative_distance(lats, lons):
    """Return the distance (km) along the points, starting from 0 at the first point."""
    haversine_distance = _require("earthkit.geo.distance", "earthkit-geo").haversine_distance
    steps = [float(haversine_distance((lats[i], lons[i]), (lats[i + 1], lons[i + 1]))) for i in range(lats.size - 1)]
    return np.concatenate([[0.0], np.cumsum(steps)]) / 1000.0


def _vertical_candidates(ds):
    """Return the names of the dimensions of ``ds`` which look vertical, in dimension order.

    Only the dimensions of the data variables are considered, and never the horizontal,
    time or ``values`` dimensions (:data:`_NON_VERTICAL_DIMS`). A dimension is a candidate
    when its coordinate carries a CF attribute of a vertical axis (``axis="Z"``,
    ``positive`` in :data:`_VERTICAL_POSITIVE` or a ``standard_name`` in
    :data:`_VERTICAL_STANDARD_NAMES`) or when it has a name in :data:`_VERTICAL_NAMES`.
    """
    used = {dim for name in ds.data_vars for dim in ds[name].dims}
    candidates = []
    for dim in ds.sizes:
        if dim not in used or dim in _NON_VERTICAL_DIMS:
            continue
        attrs = ds[dim].attrs if dim in ds.coords else {}
        if (
            str(attrs.get("axis", "")).strip().upper() == "Z"
            or str(attrs.get("positive", "")).strip().lower() in _VERTICAL_POSITIVE
            or str(attrs.get("standard_name", "")).strip() in _VERTICAL_STANDARD_NAMES
            or dim in _VERTICAL_NAMES
        ):
            candidates.append(dim)
    return candidates


def cross_section(data, lats, lons, *, vertical_dim="level", levels=None, interpolation="nn"):
    """Build a cross-section from data and the points of a line.

    A fieldlist is converted to xarray with ``to_xarray()``. The levels are then
    selected and the xarray object is passed unchanged to
    :func:`earthkit.geo.regrid`, which determines the grid from the data. The
    result follows the CF conventions as far as possible.

    Parameters
    ----------
    data: earthkit.data.FieldList, xarray.Dataset or xarray.DataArray
        Data to use. A fieldlist is converted with a single ``to_xarray()`` call
        (with the forecast reference time and the step as dimensions and the valid
        time as a coordinate), so all its fields must be on the same grid.
        Variables on a vertical coordinate must have a vertical dimension
        (``vertical_dim`` or a detected one) and become variables on (that
        dimension, ``distance``); variables without it (e.g. surface pressure)
        become variables on ``distance``. Other dimensions (e.g. ``step``) are
        kept in front of the vertical dimension and ``distance``.
    lats: array-like
        1-D latitudes (degrees) of the points of the cross-section.
    lons: array-like
        1-D longitudes (degrees) of the points of the cross-section. Must have
        the same length as ``lats``.
    vertical_dim: str, optional
        Name of the vertical dimension in ``data``. The default is "level". When
        ``data`` has no such dimension, the vertical dimension is detected among
        the dimensions of the data variables: a dimension whose coordinate has
        ``axis="Z"``, ``positive`` in ("up", "down") or a vertical CF
        ``standard_name`` (e.g. "air_pressure"), or a dimension with a known
        vertical name (e.g. "plev", "isobaricInhPa", "hybrid"). Exactly one such
        dimension is used, several are refused with an error and none means that
        the data has no vertical dimension (e.g. surface fields only).
    levels: list of int, optional
        Levels to keep on the vertical dimension. On a vertical dimension
        without a coordinate, these are the positional indices 0..n-1.
        Variables without it are not affected. By default all levels are kept.
    interpolation: str, optional
        Interpolation method passed to :func:`earthkit.geo.regrid`. The default is
        "nn" (nearest neighbour).

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        A DataArray when ``data`` is a DataArray, otherwise a Dataset. The result
        has the coordinates ``distance`` (km, cumulative along the points, 0 at
        the first point; ``long_name`` and ``units``), the vertical dimension
        (``vertical_dim`` or the detected one, when the data has one; it keeps
        its own name, is sorted ascending and its coordinate gets ``axis="Z"``,
        materialised as the positional index 0..n-1 when the data has no
        coordinate on that dimension), and the auxiliary coordinates
        ``latitude`` and ``longitude`` defined on
        ``distance`` (with ``standard_name``, ``long_name`` and ``units``). When
        ``data`` is a fieldlist, the forecast time is kept in the coordinates
        ``forecast_reference_time``, ``step`` (``standard_name="forecast_period"``)
        and ``valid_time`` (``standard_name="time"``). They are scalar when the
        fieldlist has a single forecast time and step; with several steps ``step``
        stays a dimension and ``valid_time`` is defined on it. The variable
        attributes are those returned by regrid (e.g. ``standard_name``,
        ``units`` and ``long_name``); no unit conversion is done. The global
        attributes of a Dataset (e.g. ``Conventions``) are kept, but those set by
        regrid are not replaced and ``_earthkit`` is not copied. The input is not
        modified.

    Raises
    ------
    ValueError
        If ``lats`` and ``lons`` are not 1-D arrays of equal length, if a fieldlist
        cannot be converted to xarray (e.g. fields on different grids or at different
        steps; convert such fields, e.g. the orography at step 0, in a separate call),
        if ``vertical_dim`` is not in the data and several dimensions look vertical
        (pass the one to use in ``vertical_dim``), or if ``levels`` is given and the
        data has no ``vertical_dim`` dimension or a requested level is missing.
    TypeError
        If ``data`` is not a fieldlist or xarray data.

    Notes
    -----
    While regridding, earthkit may log an "Error setting gridSpec" message with a
    traceback. It is harmless: the result is not affected.

    Examples
    --------
    >>> fl = ekd.from_source("sample", "xs_pl_input.grib1").to_fieldlist()
    >>> fl = fl.sel(
    ...     {"parameter.variable": ["t", "sp"], "time.step": timedelta(hours=12)}
    ... )
    >>> lats, lons = sample_polyline([40, 56], [-10, 10], n=200)
    >>> xs = cross_section(fl, lats, lons)
    >>> xs = cross_section(fl.to_xarray(), lats, lons, levels=[500, 850])
    >>> # a Dataset read with cfgrib, whose vertical dimension is named after the level type
    >>> xs = cross_section(ds, lats, lons, vertical_dim="isobaricInhPa")
    """
    regrid = _require("earthkit.geo", "earthkit-geo").regrid

    lats, lons = _check_points(lats, lons)

    # convert the input to an xarray Dataset
    is_dataarray = isinstance(data, xr.DataArray)
    is_fieldlist = False
    if is_dataarray or isinstance(data, xr.Dataset):
        source = data
    elif hasattr(data, "to_xarray"):
        is_fieldlist = True
        try:
            source = data.to_xarray(ensure_dims=list(_TIME_DIMS), add_valid_time_coord=True)
        except Exception as exc:
            raise ValueError(
                f"cannot convert data to xarray ({exc}). All the fields must be on the same grid and share the "
                "same time dimensions (forecast reference time and step). Fields at a different step (e.g. the "
                "orography at step 0) must be converted in a separate call."
            ) from exc
    else:
        raise TypeError(f"data must be a fieldlist, an xarray.Dataset or an xarray.DataArray, got {type(data)}")

    # the global attributes of the input are added to the result later
    global_attrs = {} if is_dataarray else dict(source.attrs)

    if is_dataarray:
        name = source.name
        ds = source.to_dataset(name="__data__")
    else:
        ds = source

    # the vertical dimension: the given one when it is in the data, the detected one otherwise
    if vertical_dim in ds.dims:
        vdim = vertical_dim
    else:
        candidates = _vertical_candidates(ds)
        if len(candidates) > 1:
            raise ValueError(
                f"the vertical dimension '{vertical_dim}' is not in the data and several dimensions look vertical: "
                f"{candidates}. Pass the one to use in 'vertical_dim'."
            )
        vdim = candidates[0] if candidates else None
        if vdim is not None:
            logger.info(
                "the vertical dimension '%s' is not in the data: using the detected vertical dimension '%s'",
                vertical_dim,
                vdim,
            )

    # a vertical dimension without a coordinate gets its implicit positional index (0..n-1)
    # as one, so that levels can be selected on it and it carries axis="Z" in the result
    if vdim is not None and vdim not in ds.coords:
        ds = ds.assign_coords({vdim: np.arange(ds.sizes[vdim])})

    # select the levels
    if levels is not None:
        requested = list(levels)
        if vdim is None:
            raise ValueError(f"levels cannot be selected: data has no '{vertical_dim}' dimension")
        missing = sorted(set(requested) - set(ds[vdim].values.tolist()))
        if missing:
            raise ValueError(f"levels {missing} are missing in data")
        ds = ds.sel({vdim: requested})
    if vdim is not None:
        ds = ds.sortby(vdim)

    # regrid to the points of the line
    out_grid = {"latitudes": lats.tolist(), "longitudes": lons.tolist()}
    res = regrid(ds, out_grid=out_grid, interpolation=interpolation)
    if "values" not in res.dims:
        raise ValueError(f"regridding did not produce a 'values' dimension, got {list(res.dims)}")

    # a single forecast time and step become scalar coordinates (only for the dims added by the fieldlist conversion)
    if is_fieldlist:
        for dim in _TIME_DIMS:
            if res.sizes.get(dim) == 1:
                res = res.squeeze(dim)

    # build the cross-section: "distance" last, the vertical dimension just before it
    res = res.rename_dims({"values": "distance"})
    res = res.assign_coords(
        distance=("distance", _cumulative_distance(lats, lons), _DISTANCE_ATTRS),
        latitude=("distance", lats, _LATITUDE_ATTRS),
        longitude=("distance", lons, _LONGITUDE_ATTRS),
    )
    if vdim is not None and vdim in res.coords:
        res[vdim].attrs = {**res[vdim].attrs, "axis": "Z"}
    res = res.transpose(..., *([vdim] if vdim is not None and vdim in res.dims else []), "distance")

    # keep the global attributes (e.g. Conventions) of the input, but never replace those set by regrid()
    res.attrs = {**{k: v for k, v in global_attrs.items() if k != "_earthkit"}, **res.attrs}

    if is_dataarray:
        res = res["__data__"].rename(name)
    return res


def _get_variable(xs, name):
    if name not in xs.data_vars:
        raise ValueError(f"variable '{name}' not found in the cross-section, got {list(xs.data_vars)}")
    return xs[name]


def _check_component_names(normal, parallel):
    """Validate the names of the output components, without looking at the data."""
    if normal is None and parallel is None:
        raise ValueError("at least one of 'normal' and 'parallel' must be requested, but both are None")
    if normal == parallel:  # both None has just been refused, so this is a single repeated name
        raise ValueError(f"'normal' and 'parallel' must have different names, got '{normal}' for both")


def _vector_label(u_da, u, v):
    """Describe the vector whose components are computed, for the ``long_name`` of the results.

    The label is the ``long_name`` of ``u`` when it has a non-empty one (e.g. "U component"),
    and ``the vector ({u}, {v})``, naming the two input variables, otherwise.
    """
    label = u_da.attrs.get("long_name")
    if isinstance(label, str) and label.strip():
        return label.strip()
    return f"the vector ({u}, {v})"


def _vector_components(xs, *, u="u", v="v", method="great_circle", normal="wn", parallel="wp"):
    """Add the components of a vector normal to and parallel with the cross-section.

    The vector is any vector given by its eastward (``u``) and northward (``v``)
    components. With ``east, north = polyline_normals(latitude, longitude, method)``
    the unit normal pointing to the left of the direction of travel, the components
    are::

        normal = u * east + v * north     (positive to the left of the direction of travel)
        parallel = u * north - v * east   (positive along the direction of travel)

    Parameters
    ----------
    xs: xarray.Dataset
        Cross-section as returned by :func:`cross_section`, with ``u`` and ``v`` on
        (..., ``distance``) and the coordinates ``latitude`` and ``longitude`` on
        ``distance``. Extra leading dimensions (e.g. ``step``, ``level``) are kept.
    u: str, optional
        Name of the eastward component in ``xs``. The default is "u".
    v: str, optional
        Name of the northward component in ``xs``. The default is "v".
    method: str, optional
        Interpolation method for the segments of the line, passed to
        :func:`earthkit.geo.polyline.polyline_normals`. It **must be the same**
        as the one used in :func:`earthkit.geo.polyline.sample_polyline` to
        create the points of the cross-section. The default is "great_circle".
    normal: str or None, optional
        Name of the normal component in the result. The default is "wn".
        ``None`` skips it.
    parallel: str or None, optional
        Name of the parallel component in the result. The default is "wp".
        ``None`` skips it.

    Returns
    -------
    xarray.Dataset
        A copy of ``xs`` with the additional variables ``normal`` and ``parallel``
        (whichever are not ``None``) on the dimensions of ``u``. Their ``units`` are
        those of ``u`` and their ``long_name`` describes the rotation, with a label
        for the vector: the ``long_name`` of ``u`` when it has one, otherwise
        ``the vector ({u}, {v})``. ``xs`` is not modified.

    Raises
    ------
    ValueError
        If ``normal`` and ``parallel`` are both ``None`` or the same name, or one of
        them is already a variable or coordinate of ``xs``, if ``u`` or ``v`` are
        missing or do not have ``distance`` as last dimension or do not share the
        same dimensions, if ``xs`` has no ``latitude``/``longitude`` coordinates on
        ``distance``, or if the normals cannot be computed (e.g. a point of the line
        is at a pole).
    """
    _check_component_names(normal, parallel)
    for name in (normal, parallel):
        if name is not None and (name in xs.data_vars or name in xs.coords):
            raise ValueError(f"cannot add '{name}': it is already a variable or coordinate of the cross-section")

    polyline_normals = _require("earthkit.geo.polyline", "earthkit-geo").polyline_normals

    u_da = _get_variable(xs, u)
    v_da = _get_variable(xs, v)
    for name, da in ((u, u_da), (v, v_da)):
        if da.dims[-1:] != ("distance",):
            raise ValueError(f"variable '{name}' must have 'distance' as its last dimension, got {da.dims}")
    if u_da.dims != v_da.dims:
        raise ValueError(f"'{u}' and '{v}' must have the same dimensions, got {u_da.dims} and {v_da.dims}")
    for name in ("latitude", "longitude"):
        if name not in xs.coords or xs[name].dims != ("distance",):
            raise ValueError(f"the cross-section needs a '{name}' coordinate on 'distance'")

    east, north = polyline_normals(xs["latitude"].values, xs["longitude"].values, method=method)
    east = xr.DataArray(east, dims="distance")
    north = xr.DataArray(north, dims="distance")

    units = u_da.attrs.get("units")
    label = _vector_label(u_da, u, v)
    out = xs.copy()
    requested = []
    if normal is not None:
        requested.append((normal, u_da * east + v_da * north, _NORMAL_LONG_NAME.format(label=label)))
    if parallel is not None:
        requested.append((parallel, u_da * north - v_da * east, _PARALLEL_LONG_NAME.format(label=label)))
    for name, values, long_name in requested:
        attrs = {"long_name": long_name}
        if units is not None:
            attrs["units"] = units
        out[name] = values.assign_attrs(attrs)
    return out


def vector_cross_section(
    data,
    lats,
    lons,
    *,
    u="u",
    v="v",
    method="great_circle",
    normal="wn",
    parallel="wp",
    vertical_dim="level",
    levels=None,
    interpolation="nn",
):
    """Build a cross-section and add the components of a vector normal to and parallel with it.

    A convenience combination of :func:`cross_section` and :func:`_vector_components`: the
    data are turned into a cross-section, then the vector given by its eastward (``u``)
    and northward (``v``) components is rotated into the frame of the line. The whole
    cross-section is returned, including all the variables of ``data`` (``u`` and ``v``
    among them) and the requested components.

    Parameters
    ----------
    data: earthkit.data.FieldList or xarray.Dataset
        Data to use, with the two components of the vector among its variables. See
        :func:`cross_section`.
    lats: array-like
        1-D latitudes (degrees) of the points of the cross-section.
    lons: array-like
        1-D longitudes (degrees) of the points of the cross-section. Must have the
        same length as ``lats``.
    u: str, optional
        Name of the eastward component in ``data``. The default is "u".
    v: str, optional
        Name of the northward component in ``data``. The default is "v".
    method: str, optional
        Interpolation method for the segments of the line, passed to
        :func:`earthkit.geo.polyline.polyline_normals`. It **must be the same** as
        the one used in :func:`earthkit.geo.polyline.sample_polyline` to create the
        points of the cross-section. The default is "great_circle".
    normal: str or None, optional
        Name of the normal component in the result. The default is "wn". ``None``
        skips it.
    parallel: str or None, optional
        Name of the parallel component in the result. The default is "wp". ``None``
        skips it.
    vertical_dim: str, optional
        Name of the vertical dimension in ``data``. See :func:`cross_section`. The
        default is "level".
    levels: list of int, optional
        Levels to keep on the vertical dimension. See :func:`cross_section`. By
        default all levels are kept.
    interpolation: str, optional
        Interpolation method passed to :func:`earthkit.geo.regrid`. The default is
        "nn" (nearest neighbour).

    Returns
    -------
    xarray.Dataset
        The cross-section as returned by :func:`cross_section`, with the variables
        ``normal`` and ``parallel`` (whichever are not ``None``) added on the
        dimensions of ``u``. See :func:`_vector_components` for their attributes.

    Raises
    ------
    TypeError
        If ``data`` is an :class:`xarray.DataArray`, which cannot hold the two
        components, or if it is not a fieldlist or xarray data.
    ValueError
        As in :func:`cross_section` and :func:`_vector_components`, e.g. if
        ``normal`` and ``parallel`` are both ``None`` or the same name, or if ``u``
        or ``v`` are missing from the cross-section.

    Examples
    --------
    >>> fl = ekd.from_source("sample", "xs_pl_input.grib1").to_fieldlist()
    >>> fl = fl.sel(
    ...     {"parameter.variable": ["u", "v"], "time.step": timedelta(hours=12)}
    ... )
    >>> lats, lons = sample_polyline([40, 56], [-10, 10], n=200)
    >>> xs = vector_cross_section(fl, lats, lons)
    >>> # a vector given by other variables, only the component along the line
    >>> xs = vector_cross_section(
    ...     ds, lats, lons, u="10u", v="10v", normal=None, parallel="along"
    ... )
    """
    # the cheap checks come first: a bad name should not pay for the regridding
    _check_component_names(normal, parallel)
    if isinstance(data, xr.DataArray):
        raise TypeError(
            f"data must be a fieldlist or an xarray.Dataset with the two components '{u}' and '{v}', "
            "got an xarray.DataArray"
        )

    xs = cross_section(data, lats, lons, vertical_dim=vertical_dim, levels=levels, interpolation=interpolation)
    return _vector_components(xs, u=u, v=v, method=method, normal=normal, parallel=parallel)


def geometric_height(z):
    """Return the geometric height (m) from the geopotential.

    Uses :func:`earthkit.meteo.vertical.geometric_height_from_geopotential`.

    Parameters
    ----------
    z: xarray.DataArray
        Geopotential (m2 s-2), e.g. ``xs["z"]``.

    Returns
    -------
    xarray.DataArray
        Geometric height in m with the dimensions and coordinates of ``z``. Its
        attributes are ``standard_name="altitude"``, ``long_name="geometric height"``
        and ``units="m"``. ``z`` is not modified.
    """
    vertical = _require("earthkit.meteo.vertical", "earthkit-meteo")
    res = vertical.geometric_height_from_geopotential(z)
    res.attrs = dict(_HEIGHT_ATTRS)
    return res


def orography(zs):
    """Return the orography (m) from the surface geopotential.

    Parameters
    ----------
    zs: xarray.DataArray
        Surface geopotential (m2 s-2) on ``distance``, e.g. ``cross_section(fl_zs,
        lats, lons)["z"]``. The surface geopotential is usually at a different
        step than the other fields and must be converted in a separate
        :func:`cross_section` call.

    Returns
    -------
    xarray.DataArray
        Orography in m, named ``orography``, with the dimensions and coordinates
        of ``zs`` except the scalar time coordinates (``forecast_reference_time``,
        ``step`` and ``valid_time``), which are dropped. Its attributes are
        ``standard_name="surface_altitude"``, ``long_name="orography"`` and
        ``units="m"``. ``zs`` is not modified.
    """
    vertical = _require("earthkit.meteo.vertical", "earthkit-meteo")
    res = vertical.geometric_height_from_geopotential(zs)
    res = res.drop_vars([c for c in _TIME_COORDS if c in res.coords and res[c].ndim == 0])
    res.attrs = dict(_OROGRAPHY_ATTRS)
    return res.rename("orography")


def surface_pressure(xs, lnsp="lnsp"):
    """Return the surface pressure (Pa) from its logarithm.

    Parameters
    ----------
    xs: xarray.Dataset
        Cross-section as returned by :func:`cross_section`, with the logarithm of the
        surface pressure on ``distance``.
    lnsp: str, optional
        Name of the logarithm of the surface pressure in ``xs``.

    Returns
    -------
    xarray.DataArray
        ``exp(lnsp)`` named ``sp`` on ``distance``, with the coordinates of ``lnsp``
        and the attributes ``standard_name="surface_air_pressure"``,
        ``long_name="surface pressure"`` and ``units="Pa"``. ``xs`` is not modified.

    Raises
    ------
    ValueError
        If ``lnsp`` is missing or is not on ``distance`` only.
    """
    da = _get_variable(xs, lnsp)
    if da.dims != ("distance",):
        raise ValueError(f"variable '{lnsp}' must have the dimension ('distance',), got {da.dims}")
    res = np.exp(da)
    res.attrs = dict(_SURFACE_PRESSURE_ATTRS)
    return res.rename("sp")
