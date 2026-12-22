## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## personal (remote)
from jormi.ww_fields.uniform_grid.fields_3d import field_models
from jormi.ww_validation import validate_types

## local
from loki import binned_sum_types, kernel_types, separation_bin_types
from loki.uniform_grid import draw_point_sets, point_set_types

##
## === CONSTANTS
##

## most pairs held in memory at once, across all bins
_MAX_PAIRS_PER_BATCH: int = 2**20

##
## === DATA TYPES
##


@dataclass(frozen=True)
class BinnedStatistic:
    """
    A two-point statistic as a function of separation magnitude; every array has shape (num_bins,).

    Fields
    ---
    - `mean_separations`:
        Mean `|r|` of the pairs drawn in each bin; near the grid scale this can sit far from the bin center.

    - `standard_errors`:
        Sampling error on `values`: how far they are expected to be from the result of using every pair in this
        one field. It does not include the variation between different realisations of the field.
    """

    separation_bins: separation_bin_types.SeparationBins
    num_pairs: NDArray[Any]
    mean_separations: NDArray[Any]
    values: NDArray[Any]
    standard_errors: NDArray[Any]


##
## === INPUT VALIDATION
##


def _ensure_kernel_accepts_field(
    *,
    kernel: kernel_types.Kernel,
    field_3d: field_models.ScalarField_3D | field_models.VectorField_3D,
) -> None:
    validate_types.ensure_type(
        param=kernel,
        valid_types=kernel_types.Kernel,
        param_name="<kernel>",
    )
    validate_types.ensure_type(
        param=field_3d,
        valid_types=kernel.valid_field_types,
        param_name="<field_3d>",
    )
    if kernel.num_points != 2:
        raise ValueError(f"`<kernel>` must compare 2 points; got `{kernel.num_points}`.")


##
## === SAMPLED STATISTICS
##


def _compute_batch_binned_sums(
    *,
    field_3d: field_models.ScalarField_3D | field_models.VectorField_3D,
    kernel: kernel_types.Kernel,
    separation_bins: separation_bin_types.SeparationBins,
    point_sets_3d: point_set_types.PointSets_3D,
) -> tuple[binned_sum_types.BinnedSums, binned_sum_types.BinnedSums]:
    """Compute the sums of the kernel values and of the separation magnitudes, in that order."""
    ## promote here, where differences are taken; the field keeps its own precision
    point_values = point_set_types.extract_field_values(
        field_3d=field_3d,
        point_sets_3d=point_sets_3d,
    ).astype(numpy.float64)
    kernel_values = kernel.evaluate(
        point_values=point_values,
        separations=point_sets_3d.separations,
    )
    separation_magnitudes = point_sets_3d.separation_magnitudes[0]
    bin_indices = separation_bins.get_bin_indices(separation_magnitudes)
    kernel_binned_sums = binned_sum_types.compute_binned_sums(
        values=kernel_values,
        bin_indices=bin_indices,
        num_bins=separation_bins.num_bins,
    )
    separation_binned_sums = binned_sum_types.compute_binned_sums(
        values=separation_magnitudes,
        bin_indices=bin_indices,
        num_bins=separation_bins.num_bins,
    )
    return kernel_binned_sums, separation_binned_sums


def _split_into_batches(
    *,
    num_pairs_per_bin: int,
    num_bins: int,
) -> list[int]:
    """Split `num_pairs_per_bin` into batches that hold at most `_MAX_PAIRS_PER_BATCH` pairs across all bins."""
    max_batch_size = max(_MAX_PAIRS_PER_BATCH // num_bins, 1)
    num_full_batches, num_leftover = divmod(num_pairs_per_bin, max_batch_size)
    batch_sizes = [max_batch_size] * num_full_batches
    if num_leftover > 0:
        batch_sizes.append(num_leftover)
    return batch_sizes


def compute_binned_statistic(
    *,
    field_3d: field_models.ScalarField_3D | field_models.VectorField_3D,
    kernel: kernel_types.Kernel,
    separation_bins: separation_bin_types.SeparationBins,
    num_pairs_per_bin: int,
    seed: int,
) -> BinnedStatistic:
    """
    Compute the mean of `kernel` over pairs of points, as a function of their separation.

    The same `seed` gives the same result. The cost depends on the number of pairs, not on the resolution.
    """
    _ensure_kernel_accepts_field(
        kernel=kernel,
        field_3d=field_3d,
    )
    validate_types.ensure_type(
        param=separation_bins,
        valid_types=separation_bin_types.SeparationBins,
        param_name="<separation_bins>",
    )
    validate_types.ensure_finite_int(
        param=num_pairs_per_bin,
        param_name="<num_pairs_per_bin>",
        require_positive=True,
        allow_zero=False,
    )
    if num_pairs_per_bin < 2:
        raise ValueError(f"`<num_pairs_per_bin>` must be at least 2; got `{num_pairs_per_bin}`.")
    validate_types.ensure_finite_int(
        param=seed,
        param_name="<seed>",
    )
    random_generator = numpy.random.default_rng(seed)
    empty_binned_sums = binned_sum_types.BinnedSums(
        counts=numpy.zeros(separation_bins.num_bins, dtype=numpy.int64),
        sums=numpy.zeros(separation_bins.num_bins),
        sums_of_squares=numpy.zeros(separation_bins.num_bins),
    )
    kernel_binned_sums = empty_binned_sums
    separation_binned_sums = empty_binned_sums
    batch_sizes = _split_into_batches(
        num_pairs_per_bin=num_pairs_per_bin,
        num_bins=separation_bins.num_bins,
    )
    for batch_size in batch_sizes:
        point_sets_3d = draw_point_sets.draw_pairs(
            uniform_grid_domain_3d=field_3d.domain,
            separation_bins=separation_bins,
            num_pairs_per_bin=batch_size,
            random_generator=random_generator,
        )
        batch_kernel_binned_sums, batch_separation_binned_sums = _compute_batch_binned_sums(
            field_3d=field_3d,
            kernel=kernel,
            separation_bins=separation_bins,
            point_sets_3d=point_sets_3d,
        )
        kernel_binned_sums = kernel_binned_sums.merge(batch_kernel_binned_sums)
        separation_binned_sums = separation_binned_sums.merge(batch_separation_binned_sums)
    return BinnedStatistic(
        separation_bins=separation_bins,
        num_pairs=kernel_binned_sums.counts,
        mean_separations=separation_binned_sums.compute_means(),
        values=kernel_binned_sums.compute_means(),
        standard_errors=kernel_binned_sums.compute_standard_errors(),
    )


## } MODULE
