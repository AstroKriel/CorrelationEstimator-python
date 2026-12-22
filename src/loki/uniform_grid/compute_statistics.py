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
from huginn import manage_log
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

## calibrated on distributions with a known mean, from 100 to 100,000 pairs: it flags most runs of the cases where
## the mean is missed by over 3 standard errors too often, and few runs of the others
DEFAULT_MAX_VARIANCE_SHARE: float = 0.1

##
## === DATA TYPES
##


@dataclass(frozen=True)
class BinnedStatistic:
    """
    A two-point statistic as a function of separation magnitude; every array has shape (num_bins,).

    Fields
    ---
    - `kernel`:
        The kernel that `values` are the mean of.

    - `mean_separations`:
        Mean `|r|` of the pairs drawn in each bin; near the grid scale this can sit far from the bin center.

    - `standard_errors`:
        Sampling error on `values`: how far they are expected to be from the result of using every pair in this
        one field. It does not include the variation between different realisations of the field. In a bin that
        one pair dominates, it can be far too small; see `find_dominated_bins`.

    - `largest_variance_shares`:
        Share of the variance of each bin that comes from its most extreme pair.
    """

    kernel: kernel_types.Kernel
    separation_bins: separation_bin_types.SeparationBins
    num_pairs: NDArray[Any]
    mean_separations: NDArray[Any]
    values: NDArray[Any]
    standard_errors: NDArray[Any]
    largest_variance_shares: NDArray[Any]

    def find_dominated_bins(
        self,
        max_variance_share: float = DEFAULT_MAX_VARIANCE_SHARE,
    ) -> NDArray[numpy.bool_]:
        """
        Return a mask of the bins where one pair holds more than `max_variance_share` of the variance.

        The value and standard error of such a bin depend on whether its few extreme pairs were drawn.
        """
        return self.largest_variance_shares > max_variance_share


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


def _ensure_kernels_accept_field(
    *,
    kernels: list[kernel_types.Kernel],
    field_3d: field_models.ScalarField_3D | field_models.VectorField_3D,
) -> None:
    validate_types.ensure_type(
        param=kernels,
        valid_types=list,
        param_name="<kernels>",
    )
    if kernels == []:
        raise ValueError("`<kernels>` must hold at least one kernel.")
    for kernel in kernels:
        _ensure_kernel_accepts_field(
            kernel=kernel,
            field_3d=field_3d,
        )


##
## === SAMPLED STATISTICS
##


def _compute_batch_binned_sums(
    *,
    field_3d: field_models.ScalarField_3D | field_models.VectorField_3D,
    kernels: list[kernel_types.Kernel],
    separation_bins: separation_bin_types.SeparationBins,
    point_sets_3d: point_set_types.PointSets_3D,
) -> tuple[list[binned_sum_types.BinnedSums], binned_sum_types.BinnedSums]:
    """Compute the sums of the values of each kernel, and of the separation magnitudes, in that order."""
    ## promote here, where differences are taken; the field keeps its own precision
    point_values = point_set_types.extract_field_values(
        field_3d=field_3d,
        point_sets_3d=point_sets_3d,
    ).astype(numpy.float64)
    separation_magnitudes = point_sets_3d.separation_magnitudes[0]
    bin_indices = separation_bins.get_bin_indices(separation_magnitudes)
    binned_sums_per_kernel: list[binned_sum_types.BinnedSums] = []
    for kernel in kernels:
        kernel_values = kernel.evaluate(
            point_values=point_values,
            separations=point_sets_3d.separations,
        )
        binned_sums_per_kernel.append(
            binned_sum_types.compute_binned_sums(
                values=kernel_values,
                bin_indices=bin_indices,
                num_bins=separation_bins.num_bins,
            ),
        )
    separation_binned_sums = binned_sum_types.compute_binned_sums(
        values=separation_magnitudes,
        bin_indices=bin_indices,
        num_bins=separation_bins.num_bins,
    )
    return binned_sums_per_kernel, separation_binned_sums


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


def _warn_about_dominated_bins(
    binned_statistic: BinnedStatistic,
) -> None:
    is_dominated = binned_statistic.find_dominated_bins()
    num_dominated_bins = int(numpy.sum(is_dominated))
    if num_dominated_bins > 0:
        dominated_separations = binned_statistic.mean_separations[is_dominated]
        manage_log.log_outcome(
            f"{num_dominated_bins} of {is_dominated.size} bins depend on a few extreme pairs, so their error bars"
            " may be far too small; draw more pairs, or compare several seeds.",
            status=manage_log.OutcomeStatus.WARNING,
            items={
                "kernel":
                repr(binned_statistic.kernel),
                "separations":
                f"{dominated_separations[0]:.4g} to {dominated_separations[-1]:.4g}",
                "largest share of the variance from one pair":
                f"{numpy.max(binned_statistic.largest_variance_shares):.2f}",
            },
        )


def compute_binned_statistics(
    *,
    field_3d: field_models.ScalarField_3D | field_models.VectorField_3D,
    kernels: list[kernel_types.Kernel],
    separation_bins: separation_bin_types.SeparationBins,
    num_pairs_per_bin: int,
    seed: int,
    verbose: bool = True,
) -> list[BinnedStatistic]:
    """
    Compute the mean of each of `kernels` over the same pairs of points, as a function of their separation.

    The statistics come in the order of `kernels`, and each equals what `compute_binned_statistic` gives for the
    same `seed`. Since they share their pairs, their sampling errors are correlated. With `verbose`, a warning
    names the bins that a few extreme pairs dominate.
    """
    _ensure_kernels_accept_field(
        kernels=kernels,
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
    empty_binned_sums = binned_sum_types.create_empty_binned_sums(separation_bins.num_bins)
    binned_sums_per_kernel = [empty_binned_sums for _ in kernels]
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
        batch_binned_sums_per_kernel, batch_separation_binned_sums = _compute_batch_binned_sums(
            field_3d=field_3d,
            kernels=kernels,
            separation_bins=separation_bins,
            point_sets_3d=point_sets_3d,
        )
        binned_sums_per_kernel = [
            _binned_sums.merge(_batch_binned_sums) for _binned_sums, _batch_binned_sums in zip(
                binned_sums_per_kernel,
                batch_binned_sums_per_kernel,
            )
        ]
        separation_binned_sums = separation_binned_sums.merge(batch_separation_binned_sums)
    binned_statistics = [
        BinnedStatistic(
            kernel=_kernel,
            separation_bins=separation_bins,
            num_pairs=_binned_sums.counts,
            mean_separations=separation_binned_sums.compute_means(),
            values=_binned_sums.compute_means(),
            standard_errors=_binned_sums.compute_standard_errors(),
            largest_variance_shares=_binned_sums.compute_largest_variance_shares(),
        ) for _kernel, _binned_sums in zip(
            kernels,
            binned_sums_per_kernel,
        )
    ]
    if verbose:
        for binned_statistic in binned_statistics:
            _warn_about_dominated_bins(binned_statistic)
    return binned_statistics


def compute_binned_statistic(
    *,
    field_3d: field_models.ScalarField_3D | field_models.VectorField_3D,
    kernel: kernel_types.Kernel,
    separation_bins: separation_bin_types.SeparationBins,
    num_pairs_per_bin: int,
    seed: int,
    verbose: bool = True,
) -> BinnedStatistic:
    """
    Compute the mean of `kernel` over pairs of points, as a function of their separation.

    The same `seed` gives the same result. The cost depends on the number of pairs, not on the resolution. For
    several kernels on one field, `compute_binned_statistics` draws the pairs only once. With `verbose`, a warning
    names the bins that a few extreme pairs dominate.
    """
    binned_statistics = compute_binned_statistics(
        field_3d=field_3d,
        kernels=[kernel],
        separation_bins=separation_bins,
        num_pairs_per_bin=num_pairs_per_bin,
        seed=seed,
        verbose=verbose,
    )
    return binned_statistics[0]


## } MODULE
