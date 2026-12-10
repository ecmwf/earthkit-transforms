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

"""Tools for selecting and reordering data on latitude-longitude grids.

The longitude arithmetic of the spatial module is kept here, in small private functions, so that it
can be replaced by equivalent functions from earthkit-geo once they are available.

This module must not import geopandas or any other optional dependency, so that it can be used
with the core installation of earthkit-transforms.
"""

import math
import typing as T

import numpy as np
import xarray as xr

from earthkit.transforms._tools import STANDARD_AXIS_KEYS, get_dim_key

_FULL_ANGLE = 360.0

#: Longitudes and latitudes closer than this, in degrees, are treated as equal. This absorbs rounding
#: errors in coordinate values and in the arithmetic below, without merging distinct grid points.
_TOLERANCE = 1e-6

_AREA_KEYS = ("north", "west", "south", "east")

#: Units of geographic longitude and latitude, lower case and without spaces or underscores. CF allows
#: degrees_east and degrees_north and their variants, and plain degrees is common in practice.
_LONGITUDE_UNITS = {"degreeseast", "degreeeast", "degreese", "degreee", "degrees", "degree", "deg", "°", "°e"}
_LATITUDE_UNITS = {"degreesnorth", "degreenorth", "degreesn", "degreen", "degrees", "degree", "deg", "°", "°n"}


def _longitude_offsets(longitudes: np.ndarray, west: float) -> np.ndarray:
    """Return how far east of ``west`` each longitude is, in degrees, in the range [0, 360).

    Longitudes within rounding error of ``west`` (or of ``west`` + 360) are given an offset of
    about zero, so that they start the window rather than end it.
    """
    offsets = np.mod(np.asarray(longitudes, dtype=float) - west, _FULL_ANGLE)
    return np.where(offsets > _FULL_ANGLE - _TOLERANCE, offsets - _FULL_ANGLE, offsets)


def _longitude_shifts(west: float, east: float, grid_west: float, grid_east: float) -> list[float]:
    """Return the multiples of 360 degrees by which a longitude range can be moved to overlap a grid.

    A geometry from ``west`` to ``east`` covers the same places as its copies moved by any multiple of
    360 degrees. The shifts returned are those whose copies overlap the longitudes of the grid, from
    ``grid_west`` to ``grid_east``, edges included. For example, a box from -10 to 10 overlaps a grid
    from 0 to 359 unmoved and moved by 360, so the shifts are 0 and 360. 0 is not returned if the
    unmoved range does not overlap the grid.
    """
    first = math.ceil((grid_west - east) / _FULL_ANGLE - _TOLERANCE)
    last = math.floor((grid_east - west) / _FULL_ANGLE + _TOLERANCE)
    return [shift * _FULL_ANGLE for shift in range(first, last + 1)]


def _normalised_units(units: T.Any) -> str:
    return str(units).strip().lower().replace(" ", "").replace("_", "")


def _is_geographic(coords: T.Mapping[T.Hashable, xr.DataArray], lat_key: str, lon_key: str) -> bool:
    """Return whether latitude and longitude coordinates are geographic, in degrees.

    Only geographic longitudes repeat every 360 degrees. Coordinates in a projection, which can have
    any values, e.g. metres, must not be treated as longitudes. The coordinates are geographic unless
    their metadata says otherwise or their values are out of range, and the longitude coordinate has at
    least one sign of being a longitude: a ``standard_name`` of ``longitude``, units of degrees, or a
    recognised name such as ``longitude`` or ``lon``.
    """
    for coord in coords.values():
        grid_mapping_name = coord.attrs.get("grid_mapping_name")
        if grid_mapping_name is not None and str(grid_mapping_name).strip().lower() != "latitude_longitude":
            return False
        crs_wkt = coord.attrs.get("crs_wkt") or coord.attrs.get("spatial_ref")
        if isinstance(crs_wkt, str) and crs_wkt.lstrip().upper().startswith(("PROJCRS", "PROJCS")):
            return False

    lon, lat = coords[lon_key], coords[lat_key]
    lon_standard_name = str(lon.attrs.get("standard_name", "")).strip().lower()
    lat_standard_name = str(lat.attrs.get("standard_name", "")).strip().lower()
    if lon_standard_name not in ("", "longitude") or lat_standard_name not in ("", "latitude"):
        return False
    lon_units = _normalised_units(lon.attrs.get("units", ""))
    lat_units = _normalised_units(lat.attrs.get("units", ""))
    if (lon_units and lon_units not in _LONGITUDE_UNITS) or (lat_units and lat_units not in _LATITUDE_UNITS):
        return False

    lon_values = np.asarray(lon.values, dtype=float)
    lat_values = np.asarray(lat.values, dtype=float)
    if lon_values.size == 0 or lat_values.size == 0 or np.isnan(lon_values).all() or np.isnan(lat_values).all():
        return False
    if np.nanmin(lon_values) < -_FULL_ANGLE or np.nanmax(lon_values) > _FULL_ANGLE:
        return False
    if np.nanmin(lat_values) < -90 - _TOLERANCE or np.nanmax(lat_values) > 90 + _TOLERANCE:
        return False

    return bool(lon_standard_name == "longitude" or lon_units or str(lon_key).lower() in STANDARD_AXIS_KEYS["x"])


def _is_descending(longitudes: np.ndarray) -> bool:
    """Return whether longitudes mostly decrease along their dimension.

    Steps are measured the short way round the globe, so data that has already been rolled
    (e.g. 350, 355, 0, 5) still counts as ascending.
    """
    if longitudes.size < 2:
        return False
    steps = np.mod(np.diff(np.asarray(longitudes, dtype=float)) + _FULL_ANGLE / 2, _FULL_ANGLE) - _FULL_ANGLE / 2
    return bool(np.median(steps) < 0)


def _roll_order(longitudes: np.ndarray, west: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the order of the longitudes that puts the wrap-around point of the data at ``west``.

    Ascending data starts at the first longitude at or east of ``west``. Descending data keeps its
    direction, and ends there instead. Also returns how far east of ``west`` each longitude is, in
    the new order: from 0 to 360 inclusive, as a copy of the meridian at ``west`` that ends the data
    is 360 degrees east of it.
    """
    offsets = _longitude_offsets(longitudes, west)
    order = np.argsort(offsets, kind="stable")
    order, sorted_offsets = _order_repeated_meridians(order, np.asarray(longitudes, dtype=float), offsets)
    if _is_descending(longitudes):
        return order[::-1], sorted_offsets[::-1]
    return order, sorted_offsets


def _order_repeated_meridians(
    order: np.ndarray, longitudes: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Order the copies of a meridian that the data holds more than once, e.g. both 0 and 360.

    Copies have the same offset, so sorting alone leaves them in their original order. Instead, each
    copy is put next to the longitude that it continues: 359, 360, 0, 1 rather than 359, 0, 360, 1.
    When the copies are at the start of the data, those that do not continue into the next longitude
    are moved to the end, so data with longitudes 0 to 360 rolled to start at 0 is unchanged.
    """
    sorted_offsets = offsets[order]
    starts = np.flatnonzero(np.abs(np.diff(sorted_offsets)) > _TOLERANCE) + 1
    groups = np.split(np.arange(order.size), starts)
    if all(group.size == 1 for group in groups):
        return order, sorted_offsets
    head: list[int] = []
    body: list[int] = []
    tail: list[int] = []
    for i, group in enumerate(groups):
        members = order[group]
        if group.size == 1:
            body.extend(members)
        elif i == 0:
            # The copy closest to the next longitude starts the data, the others end it
            following = longitudes[order[group[-1] + 1]] if group[-1] + 1 < order.size else longitudes[members[0]]
            members = members[np.argsort(np.abs(longitudes[members] - following), kind="stable")]
            head.append(members[0])
            tail.extend(members[1:])
        else:
            previous = longitudes[body[-1]] if body else longitudes[head[-1]]
            body.extend(members[np.argsort(np.abs(longitudes[members] - previous), kind="stable")])
    new_order = np.asarray(head + body + tail, dtype=order.dtype)
    new_offsets = offsets[new_order]
    if tail:
        new_offsets[new_order.size - len(tail) :] += _FULL_ANGLE
    return new_order, new_offsets


def _rotation(order: np.ndarray) -> int | None:
    """Return ``shift`` if ``order`` is ``range(size)`` rotated left by ``shift``, otherwise ``None``."""
    shift = int(order[0]) if order.size else 0
    if np.array_equal(order, np.roll(np.arange(order.size), -shift)):
        return shift
    return None


def _as_indexer(positions: np.ndarray) -> slice | np.ndarray:
    """Return a slice for a contiguous run of increasing positions, so that the selection is a view."""
    if positions.size and np.array_equal(positions, np.arange(positions[0], positions[0] + positions.size)):
        return slice(int(positions[0]), int(positions[0]) + positions.size)
    return positions


def _longitude_dim(data: xr.Dataset | xr.DataArray, lon_key: str) -> T.Hashable:
    """Return the dimension of a one-dimensional longitude coordinate."""
    if lon_key not in data.coords:
        raise KeyError(f"Longitude coordinate '{lon_key}' not found. Available coordinates: {list(data.coords)}")
    if data[lon_key].ndim != 1:
        raise NotImplementedError(
            f"Longitude coordinate '{lon_key}' has dimensions {data[lon_key].dims}; "
            "only one-dimensional longitude coordinates are supported."
        )
    return data[lon_key].dims[0]


def _area_to_dictionary(area: T.Mapping[str, float] | T.Sequence[float]) -> dict[str, float]:
    """Return ``area`` as a dictionary with ``north`` >= ``south``.

    ``area`` is a dictionary with keys ``north``, ``west``, ``south`` and ``east``, or a sequence in
    the MARS and CDS order ``[north, west, south, east]``.
    """
    if isinstance(area, T.Mapping):
        missing = set(_AREA_KEYS) - set(area)
        if missing:
            raise ValueError(f"area dictionary is missing required keys: {sorted(missing)}")
        values = {key: float(area[key]) for key in _AREA_KEYS}
    elif isinstance(area, (str, bytes)) or len(area) != 4:
        raise ValueError(f"area must be a dictionary or a sequence of [north, west, south, east], got: {area!r}")
    else:
        values = dict(zip(_AREA_KEYS, map(float, area)))
    if values["north"] < values["south"]:
        values["north"], values["south"] = values["south"], values["north"]
    return values


def roll_longitudes(
    data: xr.Dataset | xr.DataArray,
    west: float,
    lon_key: str | None = None,
) -> xr.Dataset | xr.DataArray:
    """Reorder data along longitude so that it starts at ``west`` and wraps round the globe from there.

    The longitude values are not changed, only their order. For example, data with longitudes
    0, 90, 180 and 270 rolled to start at ``west=-90`` has longitudes 270, 0, 90 and 180. Data that
    covers the whole globe can then be selected across its original wrap-around point with a
    single selection along longitude.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        Data with a one-dimensional longitude coordinate, in degrees.
    west : float
        Longitude, in degrees, at which the data should start. Any longitude convention can be used,
        e.g. ``-10`` and ``350`` give the same result.
    lon_key : str, optional
        Name of the longitude coordinate. If not provided, it is detected from the metadata of the
        data, as in the other spatial methods.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The data, starting at the first longitude at or east of ``west``. Data whose longitudes
        decrease along their dimension keeps that direction, and ends at that longitude instead.
        Data that already starts at ``west`` is returned unchanged.

    Raises
    ------
    NotImplementedError
        If the longitude coordinate is not one-dimensional, e.g. on curvilinear or unstructured grids.

    Notes
    -----
    Data that does not cover the whole globe is reordered in the same way, so it can be split in two
    with a gap between the parts, e.g. longitudes 10 to 40 and -20 to 9 for data covering -20 to 40
    rolled to start at ``west=10``.

    """
    lon_key = lon_key or get_dim_key(data, "x", check_coords=True)
    lon_dim = _longitude_dim(data, lon_key)
    order, _ = _roll_order(data[lon_key].values, west)
    shift = _rotation(order)
    if shift == 0:
        return data
    if shift is not None:
        # A rotation is two slices joined together, which is cheaper than indexing for lazily loaded data
        return data.roll({lon_dim: -shift}, roll_coords=True)
    return data.isel({lon_dim: order})


def select_area(
    data: xr.Dataset | xr.DataArray,
    area: T.Mapping[str, float] | T.Sequence[float],
    lat_key: str | None = None,
    lon_key: str | None = None,
) -> xr.Dataset | xr.DataArray:
    """Select the data inside a latitude-longitude bounding box.

    The box may cross the wrap-around point of the data's longitudes, e.g. a box from 10°W to 10°E on
    data with longitudes from 0 to 360, and it may cross the anti-meridian, e.g. from 170°E to 170°W.
    The longitude values of the data are not changed: the selected longitudes run east from the
    western edge of the box, wrapping round where needed, e.g. 350 to 359.75 followed by 0 to 10.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        Data with one-dimensional latitude and longitude coordinates on separate dimensions, in degrees.
    area : dict or sequence of float
        The bounding box, in degrees: a dictionary with keys ``"north"``, ``"west"``, ``"south"`` and
        ``"east"``, or a sequence in the MARS and CDS order ``[north, west, south, east]``. Any
        longitude convention can be used. If ``west`` is greater than ``east``, the box crosses the
        anti-meridian. If ``north`` is less than ``south``, they are swapped.
    lat_key : str, optional
        Name of the latitude coordinate. If not provided, it is detected from the metadata of the data.
    lon_key : str, optional
        Name of the longitude coordinate. If not provided, it is detected from the metadata of the data.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The points of the data inside the box, including those on its edges. Latitudes keep their
        order. Longitudes keep their direction, as in :func:`roll_longitudes`. A box that is 360
        degrees wide or more selects every longitude, starting at ``west``.

    Raises
    ------
    ValueError
        If ``area`` is not a valid bounding box, or if no point of the data is inside it.
    NotImplementedError
        If the latitude and longitude coordinates are not one-dimensional on separate dimensions,
        e.g. on curvilinear or unstructured grids.

    """
    bbox = _area_to_dictionary(area)
    lat_key = lat_key or get_dim_key(data, "y", check_coords=True)
    lon_key = lon_key or get_dim_key(data, "x", check_coords=True)
    lon_dim = _longitude_dim(data, lon_key)
    if lat_key not in data.coords:
        raise KeyError(f"Latitude coordinate '{lat_key}' not found. Available coordinates: {list(data.coords)}")
    if data[lat_key].ndim != 1 or data[lat_key].dims[0] == lon_dim:
        raise NotImplementedError(
            f"Latitude coordinate '{lat_key}' has dimensions {data[lat_key].dims} and longitude coordinate "
            f"'{lon_key}' has dimensions {data[lon_key].dims}; only one-dimensional latitude and longitude "
            "coordinates on separate dimensions are supported."
        )
    lat_dim = data[lat_key].dims[0]

    latitudes = np.asarray(data[lat_key].values, dtype=float)
    lat_positions = np.flatnonzero(
        (latitudes >= bbox["south"] - _TOLERANCE) & (latitudes <= bbox["north"] + _TOLERANCE)
    )
    if lat_positions.size == 0:
        raise ValueError(
            f"The area does not contain any latitude of the data: area from {bbox['south']} to {bbox['north']}, "
            f"data from {np.nanmin(latitudes)} to {np.nanmax(latitudes)}."
        )

    longitudes = np.asarray(data[lon_key].values, dtype=float)
    width = bbox["east"] - bbox["west"]
    if width < 0:
        # The box crosses the anti-meridian
        width += _FULL_ANGLE
    order, offsets = _roll_order(longitudes, bbox["west"])
    inside = offsets <= width + _TOLERANCE
    lon_positions, offsets = order[inside], offsets[inside]
    # A meridian that the data holds more than once, e.g. both 0 and 360, is selected once on the
    # eastern edge of the box: the copy that continues from the longitudes before it
    repeated_on_edge = np.r_[False, np.abs(np.diff(offsets)) <= _TOLERANCE] & (np.abs(offsets - width) <= _TOLERANCE)
    lon_positions = lon_positions[~repeated_on_edge]
    if lon_positions.size == 0:
        raise ValueError(
            f"The area does not contain any longitude of the data: area from {bbox['west']} east to "
            f"{bbox['east']}, data from {np.nanmin(longitudes)} to {np.nanmax(longitudes)}."
        )

    return data.isel({lat_dim: _as_indexer(lat_positions), lon_dim: _as_indexer(lon_positions)})
