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
from jormi.ww_validation import validate_arrays, validate_types

##
## === DATA TYPES
##


@dataclass(frozen=True)
class SeparationBins:
    """
    Contiguous bins of separation magnitude `|r|`.

    Fields
    ---
    - `bin_edges`:
        Positive and strictly increasing, in the units of the domain. Each bin includes its lower edge and
        excludes its upper edge, except the last bin, which includes both.
    """

    bin_edges: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        bin_edges = validate_arrays.as_1d_float64_array(
            array_like=self.bin_edges,
            param_name="<bin_edges>",
            check_finite=True,
        ).copy()
        if bin_edges.size < 2:
            raise ValueError(f"`<bin_edges>` must hold at least two values; got {bin_edges.size}.")
        validate_arrays.ensure_strictly_increasing_array(
            array=bin_edges,
            param_name="<bin_edges>",
        )
        min_separation = bin_edges[0]
        if min_separation <= 0.0:
            raise ValueError(f"`<bin_edges>` must be positive; got `{min_separation}`.")
        ## `frozen` stops reassignment, but not edits to the array
        bin_edges.setflags(write=False)
        object.__setattr__(self, "bin_edges", bin_edges)

    @property
    def num_bins(
        self,
    ) -> int:
        return int(self.bin_edges.size - 1)

    def get_bin_indices(
        self,
        separation_magnitudes: NDArray[Any],
    ) -> NDArray[numpy.int64]:
        """Return the bin index of each magnitude; `-1` below the first bin and `num_bins` above the last."""
        bin_indices = numpy.searchsorted(self.bin_edges, separation_magnitudes, side="right") - 1
        bin_indices[separation_magnitudes == self.bin_edges[-1]] = self.num_bins - 1
        return bin_indices


##
## === CONSTRUCTION
##


def create_log_separation_bins(
    *,
    min_separation: float,
    max_separation: float,
    num_bins: int,
) -> SeparationBins:
    """Create `num_bins` bins evenly spaced in `log(|r|)`."""
    validate_types.ensure_finite_float(
        param=min_separation,
        param_name="<min_separation>",
        require_positive=True,
        allow_zero=False,
    )
    validate_types.ensure_finite_float(
        param=max_separation,
        param_name="<max_separation>",
        require_positive=True,
        allow_zero=False,
    )
    validate_types.ensure_finite_int(
        param=num_bins,
        param_name="<num_bins>",
        require_positive=True,
        allow_zero=False,
    )
    return SeparationBins(
        bin_edges=numpy.geomspace(
            start=min_separation,
            stop=max_separation,
            num=num_bins + 1,
        ),
    )


## } MODULE
