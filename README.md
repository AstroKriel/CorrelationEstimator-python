# CorrelationEstimator-python (`loki`; trickster brother of Thor)

`loki` computes correlation statistics of a field by sampling sets of points, so the cost depends on how many sets you draw and not on the resolution of the field. It takes [jormi](https://github.com/AstroKriel/PythonHelpers) fields as input. So far it computes structure functions and autocorrelation functions of scalar and vector fields on periodic 3D uniform grids, from pairs of points; sets of more points will follow. It is the Python pilot for `thor`, the Julia version.

## Getting set up

```bash
git clone git@github.com:AstroKriel/CorrelationEstimator-python.git
cd CorrelationEstimator-python
uv sync
```

## Quick start

This computes the second-order structure function of a random field with a power-law spectrum:

```python
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, generate_fields
from jormi.ww_types import bounds_types
from loki import kernel_types, separation_bin_types
from loki.uniform_grid import compute_statistics

unit_bounds = bounds_types.StrictlyIncreasingBounds(lower=0.0, upper=1.0)
domain = domain_models.UniformGridDomain_3D(
    periodicity=(True, True, True),
    resolution=(64, 64, 64),
    domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
)
sfield_3d = generate_fields.generate_powerlaw_random_3d_sfield(
    uniform_grid_domain_3d=domain,
    spectrum_exponent=-5 / 3,
    field_name="q",
    latex_label="q",
)
binned_statistic = compute_statistics.compute_binned_statistic(
    field_3d=sfield_3d,
    kernel=kernel_types.StructureFunction(order=2.0),
    separation_bins=separation_bin_types.create_log_separation_bins(
        min_separation=1 / 64,
        max_separation=1 / 2,
        num_bins=10,
    ),
    num_pairs_per_bin=100_000,
    seed=1,
)
print(binned_statistic.mean_separations)
print(binned_statistic.values)
print(binned_statistic.standard_errors)
```

For a vector field, `StructureFunction` uses the magnitude of the difference vector, and `LongitudinalStructureFunction` uses its component along the separation:

```python
kernel_types.LongitudinalStructureFunction(order=3.0, keep_sign=True)
```

`keep_sign` only matters for odd orders: `True` lets positive and negative differences cancel, and `False` takes their absolute value.

`TransverseStructureFunction` uses one component perpendicular to the separation, averaged over every perpendicular direction:

```python
kernel_types.TransverseStructureFunction(order=2.0)
```

> **Note:** some papers use the magnitude of the whole perpendicular part instead. The two differ by a constant that depends only on the order; divide `values` and `standard_errors` by `component_factor` of the kernel to convert. It is `1/2` at second order.

`Autocorrelation` averages the product of the two values, or their dot product for a vector field:

```python
kernel_types.Autocorrelation()
```

> **Note:** the mean of the field is not removed, and a strong one makes the error bars much larger. Subtract it first, unless you want it included.

To compute several statistics of one field, pass their kernels together. The pairs are then drawn once and shared, which gives the same values as separate runs in less time:

```python
binned_statistics = compute_statistics.compute_binned_statistics(
    field_3d=sfield_3d,
    kernels=[
        kernel_types.StructureFunction(order=2.0),
        kernel_types.Autocorrelation(),
    ],
    separation_bins=separation_bin_types.create_log_separation_bins(
        min_separation=1 / 64,
        max_separation=1 / 2,
        num_bins=10,
    ),
    num_pairs_per_bin=100_000,
    seed=1,
)
```

> **Note:** statistics that share their pairs also share their sampling noise, so their errors are not independent.

Separations stop at half the shortest side of the box, because the domain is periodic. Bins that are too narrow to hold any separation between two cells are refused.

> **Note:** within a few cells, only a handful of directions exist on the grid, so a longitudinal structure function differs there from its average over every direction.

> **Note:** `standard_errors` is the error from sampling pairs instead of using all of them. It does not include how much the statistic varies between snapshots or realisations.

At high orders, or with few pairs, a handful of extreme pairs can hold most of the variance in a bin. Its error bar then depends on whether those pairs were drawn, and can be far too small. `loki` logs a warning when one pair holds more than 10 % of the variance of a bin; `binned_statistic.find_dominated_bins()` returns a mask of those bins, and `verbose=False` silences the warning.

## Running the tests

```bash
uv run pytest  # about 10 seconds
uv run vtests/run_all.py  # about 40 seconds; each script saves a figure next to itself
```

## Checking that it works

The tests compare `loki` with answers that are known exactly:

| What is checked | Compared with | Where |
|---|---|---|
| Every separation in a bin is equally likely to be drawn | a list of every separation on the grid | `utests/uniform_grid/test_draw_point_sets.py` |
| Every kernel, at orders between 1 and 3 | the average over every pair of cells on a small grid | `utests/uniform_grid/test_compute_statistics.py` |
| Error bars | the scatter between seeds | `utests/uniform_grid/test_compute_statistics.py` |
| Second order, at every separation | an FFT, which averages over every pair | `vtests/uniform_grid/test_fft_reference.py` |
| Orders up to 6 | the moments of a Gaussian field | `vtests/uniform_grid/test_gaussian_field_moments.py` |
| Total, longitudinal and transverse parts, and errors that fall with more pairs | sine waves | the other two scripts in `vtests/uniform_grid/` |

The most convincing check is on your own field. Save it as an array of shape `(3, N, N, N)` from a periodic cube, and compare it with the FFT:

```bash
uv run vtests/uniform_grid/test_fft_reference.py --varray-path <your-field>.npy
```

This saves `fft_reference.png` in the folder that you run it from. Then change `seed` and `num_pairs_per_bin` in your own script; the values should move by about their error bars.

What the tests do not cover:

- **High orders on intermittent fields:** the kernels are exact, but a few extreme pairs can hold most of the average. Compare several seeds, and take the warning seriously.
- **Boxes that are not cubes:** drawing the pairs is tested on them, the statistics are not.

## License

This project is licensed under the MIT License; see the [LICENSE.md](./LICENSE.md) file for details.
