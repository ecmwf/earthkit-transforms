Fourier transforms (FFT)
------------------------

The :doc:`../autodocs/earthkit.transforms.fourier` module provides tools for computing the
discrete Fourier Transform of a data object, by means of a fast Fourier transform (FFT).

A Fourier transform decomposes a signal into the sinusoidal components that make it up,
re-expressing data sampled along a dimension (time, longitude, ...) as a spectrum indexed by
**frequency**. It is the standard tool for finding periodic structure in data — a diurnal or
seasonal cycle in a time series, or a zonal wavenumber in a field along longitude — and for
frequency-domain operations such as filtering. The inverse transform reconstructs the original
signal from its spectrum.

The array API ``fft`` extension
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**earthkit-transforms** exposes the full set of functions defined by the ``fft`` extension of the
`Python array API standard
<https://data-apis.org/array-api/latest/extensions/fourier_transform_functions.html>`_:

- **one-dimensional transforms**: `fft`/`ifft`, the real transforms `rfft`/`irfft`, and the
  Hermitian transforms `hfft`/`ihfft`;
- **n-dimensional transforms**: `fftn`/`ifftn` and their real counterparts `rfftn`/`irfftn`,
  for transforming over several dimensions at once (for example latitude and longitude together
  for a 2-D spatial spectrum);
- **sample-frequency helpers**: `fftfreq` and `rfftfreq`, which return the sample frequencies as
  ``xarray.DataArray`` objects;
- **spectrum shifts**: `fftshift` and `ifftshift`, which reorder a spectrum so that the
  zero-frequency component is centred.

Because the transforms call the corresponding methods of the array namespace of the input data,
the computation runs on the native backend of that data (for example NumPy or a GPU-backed array
library) and returns ``xarray.DataArray``/``xarray.Dataset`` objects. Dask-backed data stays
lazy, and the output keeps the precision of the input, so ``float32`` data gives a ``complex64``
spectrum.

The generic module operates along an explicitly named dimension, which makes it suited to
spatial or any other non-temporal analysis::

   import earthkit.transforms as ekt

   # Zonal wavenumber spectrum along longitude
   spectrum = ekt.fourier.rfft(dataarray, dim="longitude")
   restored = ekt.fourier.irfft(spectrum, dim="frequency")

   # 2-D spectrum over latitude and longitude
   spectrum2d = ekt.fourier.rfftn(dataarray, dims=["latitude", "longitude"])
   restored2d = ekt.fourier.irfftn(spectrum2d)

For transforms along the time dimension the :doc:`temporal` module offers the same 1-D transforms,
frequency helpers and spectrum shifts as thin wrappers that detect the time dimension
automatically and attach a convenience ``period`` coordinate — see
:ref:`temporal-spectral-analysis`.

Reading the results
^^^^^^^^^^^^^^^^^^^^

A few behaviours are shared by every transform and are worth knowing before reading the results.

A transform replaces the transformed dimension in place, so the **dimension order of the input is
maintained**: a ``(time, location)`` input comes back as ``(frequency, location)`` and an inverse
transform restores ``(time, location)``. When the input is a ``Dataset``, any variable that does
not have the transformed dimension — a land-sea mask or an orography field, say — is
**passed through untransformed** rather than causing an error.

The frequency coordinate is built from the sample spacing of the transformed dimension. That
spacing is in **seconds — and the frequencies therefore in Hz — only when it is inferred from a
datetime coordinate** (``numpy.datetime64`` or ``cftime``, so non-standard calendars such as
``360_day`` are included). For a numeric coordinate, or an explicit ``sample_spacing``, the
frequencies are in the reciprocal of whatever units that coordinate or value is in, and the
coordinate is left unlabelled unless ``sample_spacing_units`` says otherwise.

Each frequency coordinate also records the dimension and the transform length it was derived
from, so the inverse transforms restore both without being told. This is what allows `irfft`,
`hfft` and `irfftn` to recover a signal of odd length, which is otherwise ambiguous: a spectrum
of length ``m`` corresponds to a real signal of either ``2m - 2`` or ``2m - 1`` points. That
record is only trusted while it remains consistent with the size of the frequency dimension, so a
spectrum that has been sliced or filtered falls back to the conventional ``2m - 2``, and ``n``
(or ``s`` for the n-dimensional transforms) can always be used to state the output length
explicitly.

.. note::

   **NaN handling.** The FFT is not NaN-aware. Because every output point depends on every input
   point, a single missing value along the transformed dimension propagates to the **whole**
   transformed axis, turning the entire spectrum — or, for an inverse transform, the entire
   reconstructed signal — into ``NaN``. Fill or interpolate gaps before transforming, for example
   with :meth:`xarray.DataArray.interpolate_na`.

   **Chunking under dask.** The transform is taken along the whole of the transformed dimension,
   so that dimension must lie within a **single dask chunk**. A dask-backed array that is chunked
   along the transformed dimension raises a ``ValueError``; rechunk it so the dimension is
   contiguous first, for example ``dataarray.chunk({"time": -1})``. The other dimensions may be
   chunked freely and are transformed in parallel.

.. _fourier-amplitudes:

Getting physical amplitudes and avoiding leakage
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The transforms return the raw FFT coefficients, using ``norm="backward"`` by default (no scaling
on the forward transform); ``"ortho"`` and ``"forward"`` are also accepted. To recover the
physical amplitude of a component from a real signal of length ``N``, divide the magnitude of the
corresponding `rfft` coefficient by ``N`` and double every term except the zero-frequency (and
Nyquist) term, since the negative frequencies are folded onto the positive ones. A power spectrum
is then ``|coefficient| ** 2`` after that scaling, rather than the raw ``|FFT| ** 2``.

The FFT assumes the signal is periodic over the sampled window. Real records rarely are, so a
trend or a non-integer number of cycles leaks energy across neighbouring frequencies. Removing
the mean (or a linear trend) before transforming, and applying a window function such as a Hann
window to taper the ends of the record, both reduce this leakage at the cost of some frequency
resolution.

.. _fourier-filtering:

Filtering
^^^^^^^^^

Two functions filter a data object along one dimension. Both multiply its `rfft` spectrum by a
response and transform it back with `irfft`:

- `lowpass` is an ideal low-pass filter. It keeps the variations up to a cut-off frequency
  unchanged and removes the faster ones completely, and it treats the data as periodic along the
  dimension.
- `convolve` smooths with a window that you choose, such as a running mean or a Hann window, and
  the data can be zero-padded or periodic beyond its ends. The window sets which frequencies are
  damped, and by how much.

The two trade sharpness in frequency against spread in time. The sharp cut-off of `lowpass` is
the same as a periodic convolution with a window as long as the data, whose ripples spread a
sudden change or an isolated spike along the whole dimension. A short window only mixes nearby
points, but damps the frequencies gradually instead of cutting them off.

Both return the dimensions, coordinates and attributes of the input, and pass through the
variables of a ``Dataset`` that do not have the dimension. `temporal.lowpass` and
`temporal.convolve` do the same along the time dimension, which they detect automatically.

.. _fourier-lowpass:

Low-pass filtering
~~~~~~~~~~~~~~~~~~

`lowpass` sets every term of the spectrum above the cut-off to zero. The cut-off is in the units
of the frequency coordinate that `rfft` builds, so ``sample_spacing`` sets its units as it does
there. Its periodic treatment suits a daily climatology, whose last day is followed by its first.
For example, to keep the variations of up to 12 cycles per year, which is what
``cdo lowpass,12`` does, give the spacing in years::

   climatology = ekt.climatology.daily_mean(data, frequency="calendarday", leap_day="interpolate")
   n_days = climatology.sizes["calendarday"]
   smooth = ekt.fourier.lowpass(climatology, dim="calendarday", cutoff=12, sample_spacing=1 / n_days)

A spacing of ``1 / n_days`` works whether the climatology has 365 or 366 days. Two features of
daily climatologies (see :doc:`climatology`) need care before filtering:

- The last day of a ``dayofyear`` climatology, and 29 February of a ``calendarday`` one, are
  averaged from about a quarter as many years as the other days, so they are noisier, and an ideal
  filter spreads that noise over the whole year. With ``frequency="calendarday"``,
  ``leap_day="interpolate"`` replaces 29 February with the mean of 28 February and 1 March.
- A ``calendarday`` climatology of years without a leap year has no day 60, so its days are not
  evenly spaced. ``leap_day="interpolate"`` fills that day in too.

.. _fourier-convolution:

Convolution
~~~~~~~~~~~

:func:`earthkit.transforms.convolve` convolves a data object with a 1-D window (or kernel) along
one dimension, for example to smooth a time series with a running mean or a Hann window. The
output has the same dimensions, coordinates and attributes as the input, and each output point is
centred on its window: for a window of length ``k``, the point at index ``i`` combines the input
points from ``i + s - (k - 1)`` to ``i + s``, where ``s = (k - 1) // 2``. The window is applied in
reverse, which gives a true convolution. For a symmetric window this is the same as a weighted
moving average. :func:`earthkit.transforms.temporal.convolve` does the same along the time
dimension, which it detects automatically::

   import numpy as np
   import earthkit.transforms as ekt

   window = np.hanning(29)
   window /= window.sum()  # normalise, so the smoothed field keeps its mean

   smoothed = ekt.convolve(dataarray, window, dim="longitude", how_boundary="periodic")
   smoothed_series = ekt.temporal.convolve(dataarray, window, remove_partial_periods=True)

Where the window overhangs the ends of the data, ``how_boundary`` sets the values used:

- ``"zeropad"`` (default) treats the data as zero beyond its ends, so a normalised window gives
  values that are biased towards zero near the ends. With
  :func:`~earthkit.transforms.temporal.convolve`, ``remove_partial_periods=True`` drops those
  time steps.
- ``"periodic"`` wraps the data round, so the last point is followed by the first. This suits a
  dimension that is cyclic, such as longitude on a global grid or the days of a climatology. A
  window longer than the data wraps round too.

``how_method`` chooses how the convolution is evaluated:

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - Method
     - Boundaries
     - Behaviour
   * - ``"direct"``
     - ``"zeropad"``
     - A dot product of the window with each stretch of the data, using xarray's ``rolling``. The
       output dtype follows the type promotion of the inputs, so integer data with an integer
       window stays integer. A ``NaN`` only affects the output points whose window includes it.
       The cost grows with the length of the window.
   * - ``"fft"``
     - ``"zeropad"``, ``"periodic"``
     - Uses the convolution theorem: the window and the data are transformed with `rfft`,
       multiplied, and transformed back with `irfft`. The cost hardly depends on the length of the
       window, so this is faster for long windows. The result is always float, a ``NaN``
       anywhere along the dimension spreads to the whole of it (see the note on NaN handling
       above), and the dimension must lie within a single dask chunk.
   * - ``"auto"`` (default)
     - as selected
     - ``"fft"``, unless both inputs are non-float or the dimension is split over several dask
       chunks, in which case ``"direct"``. As ``"direct"`` has no periodic boundary, those inputs
       raise an error with ``how_boundary="periodic"``; rechunk the data, or cast it to float.

The FFT method ignores the coordinate values along the dimension, so it doesn't need them to be
regularly spaced, but it doesn't check the spacing either: a convolution only has a consistent
meaning when the data are sampled at regular intervals, so resample irregular data first.

API reference
^^^^^^^^^^^^^

The full signatures are documented in the API reference,
:doc:`../autodocs/earthkit.transforms.fourier`.

.. dropdown:: Show API documentation for ``lowpass``

   .. autofunction:: earthkit.transforms.fourier.lowpass
      :no-index:

.. dropdown:: Show API documentation for ``temporal.lowpass``

   .. autofunction:: earthkit.transforms.temporal.lowpass
      :no-index:

.. dropdown:: Show API documentation for ``convolve``

   .. autofunction:: earthkit.transforms.convolve
      :no-index:

.. dropdown:: Show API documentation for ``temporal.convolve``

   .. autofunction:: earthkit.transforms.temporal.convolve
      :no-index:

.. dropdown:: Show API documentation for ``fft``

   .. autofunction:: earthkit.transforms.fourier.fft
      :no-index:

.. dropdown:: Show API documentation for ``ifft``

   .. autofunction:: earthkit.transforms.fourier.ifft
      :no-index:

.. dropdown:: Show API documentation for ``rfft``

   .. autofunction:: earthkit.transforms.fourier.rfft
      :no-index:

.. dropdown:: Show API documentation for ``irfft``

   .. autofunction:: earthkit.transforms.fourier.irfft
      :no-index:

.. dropdown:: Show API documentation for ``hfft``

   .. autofunction:: earthkit.transforms.fourier.hfft
      :no-index:

.. dropdown:: Show API documentation for ``ihfft``

   .. autofunction:: earthkit.transforms.fourier.ihfft
      :no-index:

.. dropdown:: Show API documentation for ``fftn``

   .. autofunction:: earthkit.transforms.fourier.fftn
      :no-index:

.. dropdown:: Show API documentation for ``ifftn``

   .. autofunction:: earthkit.transforms.fourier.ifftn
      :no-index:

.. dropdown:: Show API documentation for ``rfftn``

   .. autofunction:: earthkit.transforms.fourier.rfftn
      :no-index:

.. dropdown:: Show API documentation for ``irfftn``

   .. autofunction:: earthkit.transforms.fourier.irfftn
      :no-index:

.. dropdown:: Show API documentation for ``fftfreq``

   .. autofunction:: earthkit.transforms.fourier.fftfreq
      :no-index:

.. dropdown:: Show API documentation for ``rfftfreq``

   .. autofunction:: earthkit.transforms.fourier.rfftfreq
      :no-index:

.. dropdown:: Show API documentation for ``fftshift``

   .. autofunction:: earthkit.transforms.fourier.fftshift
      :no-index:

.. dropdown:: Show API documentation for ``ifftshift``

   .. autofunction:: earthkit.transforms.fourier.ifftshift
      :no-index:
