# (C) Copyright 2025 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Helpers shared by the earthkit-transforms commands.

Only import click and light standard library modules at module level, see :mod:`earthkit.cli.transforms`.
"""

import click


def _reduce_file(reduce_func, how, source, target, profile=None, **kwargs):
    """Apply ``reduce_func`` to SOURCE and write the result to TARGET.

    ``source`` is the earthkit-data object opened by :func:`~earthkit.cli.standard_args.source_options`, and
    ``target`` the :class:`~earthkit.cli.standard_args.Target` of :func:`~earthkit.cli.standard_args.target_options`.
    """
    if profile is not None:
        from earthkit.data.data.netcdf import NetCDFData

        # NetCDF data is opened with the Xarray NetCDF engine, which takes no profile. The same error as
        # earthkit-data's `earthkit convert`, so that --profile behaves the same in all earthkit commands.
        if isinstance(source, NetCDFData):
            raise click.UsageError("--profile only applies to GRIB data, not to NetCDF input")

    # Fall back to the reduce function defaults, don't duplicate here
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    xarray_kwargs = {"profile": profile} if profile is not None else {}

    target.to_target(reduce_func(source.to_xarray(**xarray_kwargs), how=how, **kwargs))
