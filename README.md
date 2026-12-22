# CorrelationSampler-python (`loki`; trickster brother of Thor)

`loki` computes correlation statistics of a field by sampling sets of points, so the cost depends on how many sets you draw and not on the resolution of the field. It takes [jormi](https://github.com/AstroKriel/PythonHelpers) fields as input. So far it computes structure functions of scalar fields on periodic 3D uniform grids, from pairs of points; vector fields and sets of more points will follow. It is the Python pilot for `thor`, the Julia version.

## Getting set up

`loki` is developed as a submodule of [sindri](https://github.com/AstroKriel/PythonRoutines), and expects `jormi` to sit next to it in `submodules/`:

```bash
cd Asgard/sindri/submodules/loki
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
    alpha_perp=5 / 3,
    field_name="q",
    latex_label="q",
)
binned_statistic = compute_statistics.compute_binned_statistic(
    sfield_3d=sfield_3d,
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

Separations stop at half the shortest side of the box, because the domain is periodic. Bins that are too narrow to hold any separation between two cells are refused.

> **Note:** `standard_errors` is the error from sampling pairs instead of using all of them. It does not include how much the statistic varies between snapshots or realisations.

## Running the tests

```bash
uv run pytest
uv run vtests/run_all.py
```

## License

This project is licensed under the MIT License; see the [LICENSE.md](./LICENSE.md) file for details.
