Spatial aggregations and masking
--------------------------------

The :doc:`../autodocs/earthkit.transforms.spatial` module includes methods
for aggregating data in space. This includes masking and aggregating data with geometries.

To mask data you can use the :func:`mask` function. This function takes an xarray
data object and a geometry object and returns the data object with the values
outside the geometry masked.

.. dropdown:: Show API documentation for ``mask``

   .. autofunction:: earthkit.transforms.spatial.mask
      :no-index:


To calculate an aggregated value for the data within a geometry you can use the
:func:`reduce` function. This function takes an xarray data object and a geometry
object and returns the aggregated value of the data within the geometry. The `how`
parameter can be used to specify the aggregation method. The default is `mean`.

.. dropdown:: Show API documentation for ``reduce``

   .. autofunction:: earthkit.transforms.spatial.reduce
      :no-index:


Using a bounding box instead of a geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both :func:`mask` and :func:`reduce` accept an ``area`` keyword argument as an
alternative to providing a ``geodataframe``.  ``area`` is a dictionary with keys
``"north"``, ``"south"``, ``"east"`` and ``"west"`` that defines a simple
bounding box:

.. code-block:: python

    ekt.spatial.reduce(
        ds, area={"north": 60, "south": 30, "east": 40, "west": -10}, how="mean"
    )

The bounding box is converted internally to a single-polygon GeoDataFrame.
Providing both ``area`` and ``geodataframe`` raises a ``ValueError``.

The bounding box, like any geometry, can use a different longitude convention from the data, e.g.
``"west": -10`` on data with longitudes from 0 to 360.

If ``west`` is greater than ``east``, the box extends eastward from ``west`` around to ``east``.
This is how to define an area that crosses the anti-meridian:

.. code-block:: python

    ekt.spatial.reduce(
        ds, area={"north": 30, "south": -30, "east": -150, "west": 150}, how="mean"
    )


Longitude conventions
^^^^^^^^^^^^^^^^^^^^^

Geometries and data often use different longitude conventions: country and region shapes are
usually in -180 to 180, while GRIB on regular grids from MARS and the CDS is in 0 to 360.
:func:`mask` and :func:`reduce` handle this for you. A geometry covers the same places as its copies
moved east or west by 360 degrees, so each geometry is masked together with the copies that overlap
the longitudes of the data. A geometry that crosses the point where the longitudes of the data wrap
round, e.g. one crossing Greenwich on data from 0 to 360, is therefore masked on both sides of it,
and a grid that holds a meridian twice, e.g. both 0 and 360, has both copies of it masked. The data
and its coordinates are not changed.

This only applies to geographic longitudes and latitudes, in degrees. Coordinates in a projection,
e.g. ``projection_x_coordinate`` in metres, or data with a ``grid_mapping`` other than
``latitude_longitude``, are masked as they are.


Selecting an area and rolling longitudes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Data on a latitude-longitude grid can use longitudes from 0 to 360, as in GRIB from MARS and the
CDS, or from -180 to 180. A box that crosses the point where the longitudes wrap round, such as
10°W to 10°E on data from 0 to 360, cannot be selected with a single ``sel``.

:func:`select_area` selects the data inside a bounding box whatever the longitude convention of the
data and of the box. ``area`` is the same dictionary as above, or a list in the MARS and CDS order
``[north, west, south, east]``:

.. code-block:: python

    # Data with longitudes from 0 to 359.75
    ekt.spatial.select_area(ds, area=[60, -10, 30, 10])

The longitude values are not changed: the result above has longitudes 350 to 359.75 followed by
0 to 10. Points on the edges of the box are included, and boxes that cross the anti-meridian, where
``west`` is greater than ``east``, are supported. A ``ValueError`` is raised if no point of the data
is inside the box.

:func:`roll_longitudes` does the reordering on its own, without selecting: it rotates the data along
longitude so that it starts at a given longitude, again without changing the longitude values:

.. code-block:: python

    # Data with longitudes 0, 1, ..., 359 becomes 180, 181, ..., 359, 0, 1, ..., 179
    ekt.spatial.roll_longitudes(ds, west=-180)

:func:`roll_longitudes` needs a one-dimensional longitude coordinate, and :func:`select_area` needs
one-dimensional latitude and longitude coordinates on separate dimensions. Both raise
``NotImplementedError`` otherwise, e.g. for curvilinear and unstructured grids. Both accept ``lon_key``, and
:func:`select_area` also accepts ``lat_key``, as described below.


Selecting an area and rolling longitudes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Data on a latitude-longitude grid can use longitudes from 0 to 360, as in GRIB from MARS and the
CDS, or from -180 to 180. A box that crosses the point where the longitudes wrap round, such as
10°W to 10°E on data from 0 to 360, cannot be selected with a single ``sel``.

:func:`select_area` selects the data inside a bounding box whatever the longitude convention of the
data and of the box. ``area`` is the same dictionary as above, or a list in the MARS and CDS order
``[north, west, south, east]``:

.. code-block:: python

    # Data with longitudes from 0 to 359.75
    ekt.spatial.select_area(ds, area=[60, -10, 30, 10])

The longitude values are not changed: the result above has longitudes 350 to 359.75 followed by
0 to 10. Points on the edges of the box are included, and boxes that cross the anti-meridian, where
``west`` is greater than ``east``, are supported. A ``ValueError`` is raised if no point of the data
is inside the box.

:func:`roll_longitudes` does the reordering on its own, without selecting: it rotates the data along
longitude so that it starts at a given longitude, again without changing the longitude values:

.. code-block:: python

    # Data with longitudes 0, 1, ..., 359 becomes 180, 181, ..., 359, 0, 1, ..., 179
    ekt.spatial.roll_longitudes(ds, west=-180)

:func:`roll_longitudes` needs a one-dimensional longitude coordinate, and :func:`select_area` needs
one-dimensional latitude and longitude coordinates on separate dimensions. Both raise
``NotImplementedError`` otherwise, e.g. for curvilinear and unstructured grids. Both accept ``lon_key``, and
:func:`select_area` also accepts ``lat_key``, as described below.


Specifying the spatial variables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The spatial methods (:func:`mask` and :func:`reduce`) operate over the latitude and
longitude coordinates of the data object. By default these coordinates are detected
automatically from the metadata of the data object, so in most cases you do not need to
provide them explicitly. The detection looks, in order, for:

1. A coordinate whose ``axis`` attribute is ``"Y"`` (latitude) or ``"X"`` (longitude).
2. A coordinate whose ``standard_name`` attribute is a CF spatial name, e.g.
   ``"latitude"``/``"grid_latitude"`` or ``"longitude"``/``"grid_longitude"``.
3. A coordinate whose name matches one of the recognised names, i.e. ``"latitude"`` or
   ``"lat"`` for latitude, and ``"longitude"``, ``"long"`` or ``"lon"`` for longitude.

If the coordinates cannot be detected automatically - for example when your data uses
non-standard names - or if the automatic detection selects the wrong coordinate, you can
override it using the ``lat_key`` and ``lon_key`` keyword arguments:

.. code-block:: python

    ekt.spatial.reduce(
        ds,
        area={"north": 60, "south": 30, "east": 40, "west": -10},
        lat_key="y_coord",
        lon_key="x_coord",
    )

Both ``lat_key`` and ``lon_key`` are accepted by :func:`mask` and :func:`reduce`. A worked
example is available in the how-to guide
:doc:`../how-tos/spatial/howto_specify_lat_lon_keys`.


In addition to the above functions, the spatial module also includes several methods
for computing the intermedieate steps of the aggregation process. These methods are
documented in the API reference guide: :doc:`../autodocs/earthkit.transforms.spatial`
