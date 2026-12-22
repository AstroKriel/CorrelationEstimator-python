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
## === CONSTANTS
##

## variance below this fraction of the mean square is round-off, so the values count as equal
_MIN_RELATIVE_VARIANCE: float = 1e-12

##
## === DATA TYPES
##


@dataclass(frozen=True)
class BinnedSums:
    """
    Running sums and extremes of the values in each bin, which merge across batches.

    Fields
    ---
    - `counts`:
        Number of values per bin; shape (num_bins,), as are all the others.

    - `minima`, `maxima`:
        Smallest and largest value per bin; `inf` and `-inf` for an empty bin.
    """

    counts: NDArray[Any]
    sums: NDArray[Any]
    sums_of_squares: NDArray[Any]
    minima: NDArray[Any]
    maxima: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        validate_arrays.ensure_1d(
            array=self.counts,
            param_name="<counts>",
        )
        for param_name in ("sums", "sums_of_squares", "minima", "maxima"):
            validate_arrays.ensure_same_shape(
                array_a=self.counts,
                array_b=getattr(self, param_name),
                param_name_a="<counts>",
                param_name_b=f"<{param_name}>",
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
            minima=numpy.minimum(self.minima, other.minima),
            maxima=numpy.maximum(self.maxima, other.maxima),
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

    def compute_largest_variance_shares(
        self,
    ) -> NDArray[Any]:
        """
        Compute the share of the variance of each bin that comes from its most extreme value.

        It is `0` when all values are equal, and `1` when a single value differs from the others.
        """
        means = self.compute_means()
        ## the value furthest from the mean is always the smallest or the largest
        largest_squared_deviations = numpy.maximum((self.maxima - means)**2, (means - self.minima)**2)
        sums_of_squared_deviations = self.sums_of_squares - self.counts * means**2
        values_are_equal = sums_of_squared_deviations <= _MIN_RELATIVE_VARIANCE * self.sums_of_squares
        largest_variance_shares = numpy.divide(
            largest_squared_deviations,
            sums_of_squared_deviations,
            out=numpy.zeros_like(means),
            where=~values_are_equal,
        )
        ## round-off can take the share just above one
        return numpy.minimum(largest_variance_shares, 1.0)


##
## === ACCUMULATION
##


def compute_binned_sums(
    *,
    values: NDArray[Any],
    bin_indices: NDArray[Any],
    num_bins: int,
) -> BinnedSums:
    """Compute the count, sums, and extremes of `values` in each bin; raises on a value outside every bin."""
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
    minima = numpy.full(num_bins, numpy.inf)
    maxima = numpy.full(num_bins, -numpy.inf)
    numpy.minimum.at(minima, bin_indices, values)
    numpy.maximum.at(maxima, bin_indices, values)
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
        minima=minima,
        maxima=maxima,
    )


def create_empty_binned_sums(
    num_bins: int,
) -> BinnedSums:
    """Create the sums of no values, to merge batches into."""
    return compute_binned_sums(
        values=numpy.zeros(0),
        bin_indices=numpy.zeros(0, dtype=numpy.int64),
        num_bins=num_bins,
    )


## } MODULE
