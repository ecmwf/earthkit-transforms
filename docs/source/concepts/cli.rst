.. _cli:

Command line interface
======================

Installing earthkit-transforms makes a set of commands available through the
shared ``earthkit`` command line interface. This page describes the principles
these commands follow. For the commands available, their options and examples of
using them, see the :ref:`command line interface tutorials <cli_examples>`.

One entry point for all earthkit packages
-----------------------------------------

The ``earthkit`` command itself, and the ``earthkit info`` command listing the
installed earthkit packages and their commands, are provided by earthkit-utils.
Each earthkit package registers its own commands on it, so the commands of all
the installed packages are run as ``earthkit COMMAND``, and share the same
conventions for their arguments. Use ``earthkit COMMAND --help`` to display the
syntax and options of a command.

The commands read and write data with earthkit-data, which must be installed to
run them, e.g. with ``pip install earthkit-transforms[all]``.

Counterparts of the Python API
------------------------------

The commands are thin wrappers around the earthkit-transforms Python API, and
behave as the functions they mirror do. For example, ``earthkit daily-agg``
corresponds to :func:`earthkit.transforms.temporal.daily_reduce`,
``earthkit monthly-agg`` to :func:`earthkit.transforms.temporal.monthly_reduce`
and ``earthkit yearly-agg`` to :func:`earthkit.transforms.temporal.yearly_reduce`.

Each command:

#. reads the source with the same data sources as
   :func:`earthkit.data.from_source`,
#. converts it to an Xarray dataset with ``to_xarray()``, using the earthkit-data
   Xarray engine for GRIB data and the standard Xarray NetCDF engine for NetCDF
   data,
#. applies the earthkit-transforms function, and
#. writes the result to the target.

The dimensions the functions work on are detected from the data as for the
Python API, see :doc:`dimension-detection`, and options can override the
detection. Options take the names of the keyword arguments of the Python
functions, with dashes instead of underscores, e.g. ``--time-dim`` for
``time_dim``. Arguments that only make sense in Python, such as callables or
keyword-argument dictionaries, are not exposed on the command line.

.. _cli_sources_targets:

Sources and targets
-------------------

The commands take a ``SOURCE`` and a ``TARGET``, given in the same way as for
the other ``earthkit`` commands, as ``[NAME:]VALUE``:

* A file path, e.g. ``input.grib``, is the same as ``file:input.grib``. Glob
  patterns such as ``'data/*.grib'`` are allowed for the source.
* Any other earthkit-data source can be used, e.g.
  ``url:https://myhost.int/file.grib`` or a JSON request such as
  ``'mars:{"param": "2t", "levtype": "sfc"}'``. The ``dataset`` key of a JSON
  request, if any, names the dataset, e.g.
  ``'cds:{"dataset": "reanalysis-era5-single-levels", ...}'``.
* Several sources are merged, e.g.
  ``earthkit monthly-agg mean 2019.grib 2020.grib monthly.nc``.
* A target given as a JSON object is passed to the earthkit-data target as its
  keyword arguments, e.g. ``'file:{"file": "output.nc"}'``.

The target suffix determines the output format through the available
earthkit-data file encoders, e.g. ``.nc`` for NetCDF. GRIB sources can also be
written back to GRIB, e.g. ``output.grib``. An existing target file is
overwritten, so use a target different from the sources.

.. note::

   The commands of earthkit-transforms work on Xarray data, so they cannot read
   GRIB data from stdin with ``-``, which earthkit-data cannot convert to Xarray.

Composable commands
-------------------

Each command does one thing. As the commands cannot read from stdin, chain them,
and the commands of other earthkit packages, through intermediate files, e.g. to
select a parameter with earthkit-data before aggregating it:

.. code-block:: bash

   earthkit sel input.grib t2m.grib --parameter.variable 2t
   earthkit monthly-agg mean t2m.grib monthly.nc

See the :ref:`command line interface tutorials <cli_examples>` for each command
in detail, and the earthkit-data :ref:`command line interface <earthkit-data:cli>`
for its commands.
