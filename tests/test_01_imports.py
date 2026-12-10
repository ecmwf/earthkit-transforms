import subprocess
import sys
import textwrap


def test_import_without_spatial_dependencies():
    code = textwrap.dedent(
        """
        import sys

        for module in ("geopandas", "rasterio", "shapely", "affine", "earthkit.data"):
            sys.modules[module] = None

        import xarray as xr
        import earthkit.transforms as transforms
        from earthkit.transforms.aggregate import climatology, ensemble, spatial, temporal

        data = xr.DataArray(
            [[1, 2], [3, 4]],
            dims=["latitude", "longitude"],
            coords={"latitude": [0, 60], "longitude": [0, 90]},
        )
        assert transforms.spatial.reduce(data).item() == 2.5
        assert spatial.reduce(data).item() == 2.5
        mask = xr.ones_like(data)
        assert transforms.spatial.reduce(data, mask_arrays=mask).item() == 2.5
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
