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


Reusing polygon masks
^^^^^^^^^^^^^^^^^^^^^
For repeated reductions on the same grid and polygons, build the masks once with
:func:`shapes_to_masks` and pass them to :func:`reduce` with ``mask_arrays``.
The masks retain the GeoDataFrame index, or a column selected with ``mask_dim``:

.. code-block:: python

    masks = ekt.spatial.shapes_to_masks(
        regions, data, mask_dim="region_name", all_touched=True
    )
    daily_mean = ekt.spatial.reduce(today, mask_arrays=masks)
    next_daily_mean = ekt.spatial.reduce(tomorrow, mask_arrays=masks)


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

.. note::
   Areas that cross the anti-meridian (where ``west > east``) are not currently
   supported.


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
