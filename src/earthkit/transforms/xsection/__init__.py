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

"""Vertical cross-sections.

The subpackage turns data (a fieldlist or xarray data) and the points sampled along a
line into an :class:`xarray.Dataset` that is ready to be plotted as a vertical
cross-section. Fieldlists are converted to xarray first; everything else is done with
xarray. The points of the line are typically produced by
:func:`earthkit.geo.polyline.sample_polyline`, which is part of earthkit-geo and is
*not* called by these functions.

Functions
---------
cross_section
    Build the cross-section (a CF-style :class:`xarray.Dataset`) from data and the
    points of a line.
vector_cross_section
    Build the cross-section and add the components of a vector normal to and parallel
    with it.
geometric_height
    Geometric height (m) from geopotential.
orography
    Orography (m) from the surface geopotential.
surface_pressure
    Surface pressure (Pa) from the logarithm of the surface pressure.

earthkit-geo (:func:`cross_section`, :func:`vector_cross_section`) and earthkit-meteo
(:func:`geometric_height`, :func:`orography`) are optional dependencies, imported when needed.
"""

from ._xsection import (
    cross_section,
    geometric_height,
    orography,
    surface_pressure,
    vector_cross_section,
)

__all__ = [
    "cross_section",
    "geometric_height",
    "orography",
    "surface_pressure",
    "vector_cross_section",
]
