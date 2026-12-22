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
from jormi.ww_validation import validate_arrays

##
## === DATA TYPES
##


@dataclass(frozen=True)
class BinnedSums:
    """
    Running sums of the values in each bin; sums from different batches merge by addition.

    Fields
    ---
    - `counts`:
        Number of values per bin; shape (num_bins,), as are the other two.
    """

    counts: NDArray[Any]
    sums: NDArray[Any]
    sums_of_squares: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        validate_arrays.ensure_1d(
            array=self.counts,
            param_name="<counts>",
        )
        validate_arrays.ensure_same_shape(
            array_a=self.counts,
            array_b=self.sums,
            param_name_a="<counts>",
            param_name_b="<sums>",
        )
        validate_arrays.ensure_same_shape(
            array_a=self.counts,
            array_b=self.sums_of_squares,
            param_name_a="<counts>",
            param_name_b="<sums_of_squares>",
        )

    def merge(
        self,
        other: "BinnedSums",
    ) -> "BinnedSums":
        """Return the sums over both sets of values."""
        validate_arrays.ensure_same_shape(
            array_a=self.counts,
            array_b=other.counts,
            param_name_a="<self.counts>",
            param_name_b="<other.counts>",
        )
        return BinnedSums(
            counts=self.counts + other.counts,
            sums=self.sums + other.sums,
            sums_of_squares=self.sums_of_squares + other.sums_of_squares,
        )

    def compute_means(
        self,
    ) -> NDArray[Any]:
        """Compute the mean of each bin; raises if a bin is empty."""
        has_empty_bins = bool(numpy.any(self.counts < 1))
        if has_empty_bins:
            raise ValueError("every bin must hold at least one value to compute a mean.")
        return self.sums / self.counts

    def compute_standard_errors(
        self,
    ) -> NDArray[Any]:
        """Compute the standard error on the mean of each bin, for independent values; raises below two values."""
        has_sparse_bins = bool(numpy.any(self.counts < 2))
        if has_sparse_bins:
            raise ValueError("every bin must hold at least two values to compute a standard error.")
        means = self.compute_means()
        ## round-off can take the variance of near-identical values just below zero
        variances = numpy.maximum(self.sums_of_squares / self.counts - means**2, 0.0)
        return numpy.sqrt(variances / (self.counts - 1))


##
## === ACCUMULATION
##


def compute_binned_sums(
    *,
    values: NDArray[Any],
    bin_indices: NDArray[Any],
    num_bins: int,
) -> BinnedSums:
    """Compute the count, sum, and sum of squares of `values` in each bin; raises on a value outside every bin."""
    validate_arrays.ensure_1d(
        array=values,
        param_name="<values>",
    )
    validate_arrays.ensure_same_shape(
        array_a=values,
        array_b=bin_indices,
        param_name_a="<values>",
        param_name_b="<bin_indices>",
    )
    validate_arrays.ensure_finite_array(
        array=values,
        param_name="<values>",
    )
    validate_arrays.ensure_in_bounds_array(
        array=bin_indices,
        min_value=0,
        max_value=num_bins - 1,
        param_name="<bin_indices>",
    )
    values = values.astype(numpy.float64)
    return BinnedSums(
        counts=numpy.bincount(
            bin_indices,
            minlength=num_bins,
        ),
        sums=numpy.bincount(
            bin_indices,
            weights=values,
            minlength=num_bins,
        ),
        sums_of_squares=numpy.bincount(
            bin_indices,
            weights=values**2,
            minlength=num_bins,
        ),
    )


## } MODULE
