Climatologies and anomalies
===========================

What is a climatology?
----------------------

A climatology is a long-term average of a variable, such as temperature or precipitation,
over a specific period of time.
Typically, climatologies are calculated over a 30-year period, but the specific period can vary depending
on the context and the data available.
Climatologies are often used to understand the typical conditions of a region
and to identify anomalies, which are deviations from the long-term average.
Often climatologies are calculated for a given frequency, such as daily or monthly,
to understand the typical seasonal conditions for each day of the year or each month.


Calculating climatologies and anomalies with **earthkit.transforms**
--------------------------------------------------------------------

The :doc:`../autodocs/earthkit.transforms.climatology` module includes methods
for aggregating climatologies and anomalies of data, including grouping the data in
the time dimension to produce climatological daily or monthly values.
The API follows a similar pattern to the temporal aggregation methods, where there is a generic
`climatology.reduce`` method which allows all parameters to be passed, and a series of
convenience methods which wrap the `climatology.reduce` method and set the `how` parameter
and/or the `frequency` parameter.

.. dropdown:: Show API documentation for ``reduce``

   .. autofunction:: earthkit.transforms.climatology.reduce
      :no-index:


**Daily climatologies and leap years**

A daily climatology groups the days by day of the year by default (``frequency="dayofyear"``).
The day of the year of a calendar date after February is one higher in a leap year, so each of
those groups mixes two neighbouring dates: day 61 is 2 March in most years and 1 March in leap
years. To group the days by calendar date instead, use ``frequency="calendarday"``, which numbers
each day as in a leap year: 29 February is day 60 and 1 March is day 61 in every year::

    climatology.daily_mean(dataarray, frequency="calendarday")

``calendarday`` does not support the ``360_day`` calendar; use ``dayofyear`` instead.

The climatology of 29 February is then calculated from a quarter as many days as the others. With
``leap_day="interpolate"`` it is the mean of the climatologies of 28 February and 1 March instead.
`climatology.anomaly` compares each day with the climatology of its calendar date when it is
given such a climatology.

The convenience methods are all documented in the API reference guide:
:doc:`../autodocs/earthkit.transforms.climatology`, and users are advised
to refer to the notebook examples.
