Aggregating data in time with daily-agg, monthly-agg and yearly-agg
====================================================================

``earthkit daily-agg``, ``earthkit monthly-agg`` and ``earthkit yearly-agg``
reduce a source to daily, monthly or yearly values, and write the result to a
target. They are the command line counterparts of
:func:`earthkit.transforms.temporal.daily_reduce`,
:func:`earthkit.transforms.temporal.monthly_reduce` and
:func:`earthkit.transforms.temporal.yearly_reduce`.

Syntax
------

.. code-block:: bash

   earthkit daily-agg HOW SOURCE [SOURCE ...] TARGET [OPTIONS]
   earthkit monthly-agg HOW SOURCE [SOURCE ...] TARGET [OPTIONS]
   earthkit yearly-agg HOW SOURCE [SOURCE ...] TARGET [OPTIONS]

See :ref:`cli_sources_targets` for the forms of ``SOURCE`` and ``TARGET``.
Options can be given anywhere on the command line.

``HOW`` is the reduction applied to the data of each period:

* ``mean``, ``median``, ``min``, ``max`` or ``sum``
* ``std`` or ``var``, the standard deviation or variance
* ``count``, the number of values, or ``prod``, their product

Missing values are skipped. Other names are rejected, including reductions that
need more arguments, such as quantiles, which are not available on the command
line.

Options
-------

``-p/--profile PROFILE``
   The :ref:`profile <earthkit-data:xr_profile>` used by the earthkit-data Xarray
   engine to open GRIB data: the name of a built-in profile, e.g. ``earthkit``,
   ``mars`` or ``grib``, or the path of a YAML file holding a custom profile. The
   option can be repeated, in which case the profiles are layered in order, each
   overriding the options of the previous ones. The earthkit-data default profile
   is used when no profile is given. Profiles apply to GRIB data, and cannot be
   given with NetCDF input.

``--time-dim NAME``
   The name of the time dimension or coordinate to aggregate. It is detected from
   the data by default, see :doc:`../../concepts/dimension-detection`.

``--time-shift SHIFT``
   A time shift added to the times of the data before they are aggregated, e.g.
   to aggregate in local time rather than UTC. It is a time interval, such as
   ``3h`` or ``-30min``, or the name of a coordinate of the data holding an offset
   for each grid point, for time zones that vary in space.

``--extra-reduce-dims DIMS``
   Dimensions to reduce over in addition to time, with the same ``HOW``.
   Comma-separated or repeated, so ``--extra-reduce-dims latitude,longitude`` is
   the same as ``--extra-reduce-dims latitude --extra-reduce-dims longitude``.

Examples
--------

.. code-block:: bash

   earthkit daily-agg mean era5_t2m.grib daily.nc
   earthkit monthly-agg max era5_t2m.nc monthly.nc
   earthkit monthly-agg mean era5_t2m.grib monthly.grib
   earthkit yearly-agg sum era5_tp.nc yearly.nc
   earthkit monthly-agg mean 'data/era5_t2m_*.nc' monthly.nc
   earthkit monthly-agg mean era5_t2m_2019.grib era5_t2m_2020.grib monthly.nc

The source can be any earthkit-data source, such as a request to the CDS:

.. code-block:: bash

   earthkit monthly-agg mean \
       'cds:{"dataset": "reanalysis-era5-single-levels", "variable": "2m_temperature", "year": "2020"}' \
       monthly.nc

Each data variable is aggregated and keeps its name. Each output value is
labelled by the start of its period, e.g. ``2020-01-01`` for January 2020, and
the time dimension keeps its name, e.g. ``forecast_reference_time`` for GRIB
analyses opened with the default profile.

Area means
----------

``--extra-reduce-dims`` reduces over other dimensions at the same time, e.g. for
a time series of the monthly mean over the area of the data:

.. code-block:: bash

   earthkit monthly-agg mean era5_t2m.nc monthly_area_mean.nc --extra-reduce-dims latitude,longitude

The grid points are not weighted, so the mean of a regular latitude-longitude
grid gives the same weight to the small grid cells near the poles as to the
large ones near the equator.

Local time
----------

Days, months and years start at 00:00 in the time of the data, usually UTC. To
aggregate in another time zone, give its offset from the time of the data with
``--time-shift``, e.g. for the daily maximum in UTC+3:

.. code-block:: bash

   earthkit daily-agg max era5_t2m.nc daily_max_utc3.nc --time-shift 3h

``--time-shift -5h`` gives days in UTC-5. Shifted data no longer starts and ends
at midnight, so the first and last periods hold only part of their data. For
example, 60 days of hourly data shifted by 3 hours give 61 daily values: the
first day has 21 hours of data, and the last day 3 hours.

For time zones that vary in space, give the name of a coordinate of the data
holding the offset of each grid point, as time intervals:

.. code-block:: bash

   earthkit daily-agg mean era5_t2m_tz.nc daily_local.nc --time-shift utc_offset

Choosing the time dimension
---------------------------

The time dimension is detected from the data, but not every time dimension is
recognised. Forecasts, for example, are opened with a ``step`` dimension, the
time since the start of the forecast, which needs to be given with
``--time-dim``:

.. code-block:: bash

   earthkit daily-agg mean forecast.grib daily.nc --time-dim step

This aggregates the forecast by day of lead time: the steps from 0 up to 24
hours, then from 24 up to 48 hours, and so on.

Limitations
-----------

The commands cannot read data from stdin, see :ref:`cli_sources_targets`. The
Python-only arguments of the functions, such as callable ``how`` methods,
``how_args`` and ``how_kwargs``, ``weights`` or ``remove_partial_periods``, are
not exposed on the command line.
