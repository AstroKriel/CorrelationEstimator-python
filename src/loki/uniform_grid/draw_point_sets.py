## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## personal (remote)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models
from jormi.ww_validation import validate_types

## local
from loki import separation_bin_types
from loki.uniform_grid import point_set_types

##
## === CONSTANTS
##

## candidates drawn per round, at least; keeps the number of rounds small when few pairs are missing
_MIN_NUM_CANDIDATES: int = 1024

##
## === INPUT VALIDATION
##


def _compute_offset_magnitudes(
    *,
    cell_offsets: NDArray[Any],
    cell_widths: NDArray[Any],
) -> NDArray[Any]:
    return numpy.sqrt(
        numpy.sum(
            (cell_offsets * cell_widths[:, None])**2,
            axis=0,
        ),
    )


def _ensure_bins_fit_in_domain(
    *,
    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
    separation_bins: separation_bin_types.SeparationBins,
) -> None:
    """Beyond half the shortest side, a separation is not the shortest one between its two points."""
    max_separation = 0.5 * min(uniform_grid_domain_3d.domain_lengths)
    last_bin_edge = separation_bins.bin_edges[-1]
    if last_bin_edge > max_separation:
        raise ValueError(
            f"`<separation_bins>` must not extend past half the shortest side of the domain, {max_separation};"
            f" got `{last_bin_edge}`.",
        )


def _check_bin_has_offsets(
    *,
    separation_bins: separation_bin_types.SeparationBins,
    bin_index: int,
    cell_widths: NDArray[Any],
) -> bool:
    """`True` iff the separation of at least one pair of cells falls in the bin."""
    lower_edge = separation_bins.bin_edges[bin_index]
    upper_edge = separation_bins.bin_edges[bin_index + 1]
    ## a bin wider than a cell always holds an offset along that axis
    bin_width = upper_edge - lower_edge
    min_cell_width = numpy.min(cell_widths)
    if bin_width > min_cell_width:
        return True
    else:
        ## for each offset in the x0-x1 plane, only the x2 offsets nearest the lower edge need checking
        x0_offsets, x1_offsets = numpy.meshgrid(
            numpy.arange(int(upper_edge / cell_widths[0]) + 2),
            numpy.arange(int(upper_edge / cell_widths[1]) + 2),
            indexing="ij",
        )
        planar_squares = (x0_offsets * cell_widths[0])**2 + (x1_offsets * cell_widths[1])**2
        x2_distances = numpy.sqrt(
            numpy.maximum(
                lower_edge**2 - planar_squares,
                0.0,
            ),
        )
        nearest_x2_offsets = numpy.ceil(x2_distances / cell_widths[2])
        for x2_shift in (-1, 0, 1):
            x2_offsets = numpy.maximum(nearest_x2_offsets + x2_shift, 0.0)
            magnitudes = _compute_offset_magnitudes(
                cell_offsets=numpy.stack([
                    x0_offsets.ravel(),
                    x1_offsets.ravel(),
                    x2_offsets.ravel(),
                ]),
                cell_widths=cell_widths,
            )
            bin_has_offsets = bool(numpy.any(separation_bins.get_bin_indices(magnitudes) == bin_index))
            if bin_has_offsets:
                return True
        return False


def _ensure_bins_have_offsets(
    *,
    separation_bins: separation_bin_types.SeparationBins,
    cell_widths: NDArray[Any],
) -> None:
    empty_bin_ranges: list[str] = []
    for bin_index in range(separation_bins.num_bins):
        bin_has_offsets = _check_bin_has_offsets(
            separation_bins=separation_bins,
            bin_index=bin_index,
            cell_widths=cell_widths,
        )
        if not bin_has_offsets:
            empty_bin_ranges.append(
                f"[{separation_bins.bin_edges[bin_index]:.4g}, {separation_bins.bin_edges[bin_index + 1]:.4g})",
            )
    if empty_bin_ranges != []:
        raise ValueError(
            "no two cells are separated by a distance in the following bin(s):"
            f" {', '.join(empty_bin_ranges)}; use fewer bins, or start them at a larger separation.",
        )


##
## === DRAWING PAIRS
##


def _draw_cell_offsets_in_bin(
    *,
    separation_bins: separation_bin_types.SeparationBins,
    bin_index: int,
    cell_widths: NDArray[Any],
    num_offsets: int,
    random_generator: numpy.random.Generator,
) -> NDArray[numpy.int64]:
    """
    Draw offsets, in whole cells, uniformly from all those whose magnitude falls in the bin.

    Points are drawn uniformly from a spherical shell, rounded to the nearest offset, and kept if that offset
    is in the bin. The shell is half a cell diagonal wider than the bin on both sides, so it contains every
    point that rounds to an offset in the bin, which makes each of those offsets equally likely.
    """
    half_cell_diagonal = 0.5 * numpy.sqrt(numpy.sum(cell_widths**2))
    inner_radius = max(separation_bins.bin_edges[bin_index] - half_cell_diagonal, 0.0)
    outer_radius = separation_bins.bin_edges[bin_index + 1] + half_cell_diagonal
    accepted_batches: list[NDArray[numpy.int64]] = []
    num_missing = num_offsets
    while num_missing > 0:
        num_candidates = max(2 * num_missing, _MIN_NUM_CANDIDATES)
        directions = random_generator.standard_normal(size=(3, num_candidates))
        directions /= numpy.sqrt(
            numpy.sum(
                directions**2,
                axis=0,
            ),
        )
        ## uniform in volume: r^3 is uniform between the cubes of the two radii
        radii = numpy.cbrt(
            random_generator.uniform(
                low=inner_radius**3,
                high=outer_radius**3,
                size=num_candidates,
            ),
        )
        candidate_offsets = numpy.rint(radii * directions / cell_widths[:, None]).astype(numpy.int64)
        candidate_magnitudes = _compute_offset_magnitudes(
            cell_offsets=candidate_offsets,
            cell_widths=cell_widths,
        )
        is_in_bin = separation_bins.get_bin_indices(candidate_magnitudes) == bin_index
        accepted_offsets = candidate_offsets[:, is_in_bin][:, :num_missing]
        accepted_batches.append(accepted_offsets)
        num_missing -= accepted_offsets.shape[1]
    return numpy.concatenate(accepted_batches, axis=1)


def draw_pairs(
    *,
    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
    separation_bins: separation_bin_types.SeparationBins,
    num_pairs_per_bin: int,
    random_generator: numpy.random.Generator,
) -> point_set_types.PointSets_3D:
    """
    Draw the same number of pairs of cells for every bin of separation magnitude, bin after bin.

    Pairs are independent. Base cells are uniform over the domain, and separations are uniform over all those
    in the bin. Raises if a bin holds no separation between two cells, which happens for narrow bins near the
    grid scale.
    """
    domain_models.ensure_3d_periodic_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name="<uniform_grid_domain_3d>",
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
    validate_types.ensure_type(
        param=random_generator,
        valid_types=numpy.random.Generator,
        param_name="<random_generator>",
    )
    cell_widths = numpy.array(uniform_grid_domain_3d.cell_widths)
    _ensure_bins_fit_in_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        separation_bins=separation_bins,
    )
    _ensure_bins_have_offsets(
        separation_bins=separation_bins,
        cell_widths=cell_widths,
    )
    offsets_per_bin: list[NDArray[numpy.int64]] = []
    for bin_index in range(separation_bins.num_bins):
        offsets_per_bin.append(
            _draw_cell_offsets_in_bin(
                separation_bins=separation_bins,
                bin_index=bin_index,
                cell_widths=cell_widths,
                num_offsets=num_pairs_per_bin,
                random_generator=random_generator,
            ),
        )
    cell_offsets = numpy.concatenate(offsets_per_bin, axis=1)
    base_cells = random_generator.integers(
        low=0,
        high=numpy.array(uniform_grid_domain_3d.resolution)[:, None],
        size=cell_offsets.shape,
    )
    return point_set_types.PointSets_3D(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        base_cells=base_cells,
        cell_offsets=cell_offsets[None, :, :],
    )


## } MODULE
