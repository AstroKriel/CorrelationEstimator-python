## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from functools import cached_property
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## personal (remote)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_validation import validate_arrays

##
## === DATA TYPES
##


@dataclass(frozen=True)
class PointSets_3D:
    """
    Sets of `num_points` cells on a periodic 3D uniform grid; a pair is a set with `num_points == 2`.

    Fields
    ---
    - `base_cells`:
        Cell indices of the first point of each set; shape (3, num_sets).

    - `cell_offsets`:
        Offsets, in whole cells, from the base point to each other point; shape (num_points - 1, 3, num_sets).
    """

    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D
    base_cells: NDArray[Any]
    cell_offsets: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        domain_models.ensure_3d_periodic_uniform_grid_domain(
            uniform_grid_domain_3d=self.uniform_grid_domain_3d,
            param_name="<uniform_grid_domain_3d>",
        )
        validate_arrays.ensure_dims(
            array=self.base_cells,
            num_dims=2,
            param_name="<base_cells>",
        )
        validate_arrays.ensure_dims(
            array=self.cell_offsets,
            num_dims=3,
            param_name="<cell_offsets>",
        )
        validate_arrays.ensure_shape(
            array=self.base_cells,
            expected_shape=(3, self.num_sets),
            param_name="<base_cells>",
        )
        validate_arrays.ensure_shape(
            array=self.cell_offsets,
            expected_shape=(self.num_points - 1, 3, self.num_sets),
            param_name="<cell_offsets>",
        )

    @property
    def num_points(
        self,
    ) -> int:
        return int(self.cell_offsets.shape[0] + 1)

    @property
    def num_sets(
        self,
    ) -> int:
        return int(self.base_cells.shape[1])

    @cached_property
    def separations(
        self,
    ) -> NDArray[Any]:
        """Separation vectors in the units of the domain; shape (num_points - 1, 3, num_sets)."""
        cell_widths = numpy.array(self.uniform_grid_domain_3d.cell_widths)
        return self.cell_offsets * cell_widths[None, :, None]

    @cached_property
    def separation_magnitudes(
        self,
    ) -> NDArray[Any]:
        """Magnitude of each separation vector; shape (num_points - 1, num_sets)."""
        return numpy.sqrt(
            numpy.sum(
                self.separations**2,
                axis=1,
            ),
        )


##
## === FIELD VALUES
##


def extract_sfield_values(
    *,
    sfield_3d: field_models.ScalarField_3D,
    point_sets_3d: PointSets_3D,
) -> NDArray[Any]:
    """Extract the value of `sfield_3d` at every point of every set; shape (num_points, num_sets)."""
    sarray_3d = field_models.extract_3d_sarray(
        sfield_3d=sfield_3d,
        param_name="<sfield_3d>",
    )
    if sfield_3d.domain != point_sets_3d.uniform_grid_domain_3d:
        raise ValueError("`<sfield_3d>.domain` must match the domain that `<point_sets_3d>` were drawn on.")
    resolution = numpy.array(sfield_3d.domain.resolution)
    base_values = sarray_3d[tuple(point_sets_3d.base_cells)]
    values_per_point = [base_values]
    for cell_offset in point_sets_3d.cell_offsets:
        ## wrap across the periodic faces
        point_cells = (point_sets_3d.base_cells + cell_offset) % resolution[:, None]
        values_per_point.append(sarray_3d[tuple(point_cells)])
    return numpy.stack(values_per_point)


## } MODULE
