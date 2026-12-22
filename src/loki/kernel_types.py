## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

## third-party
import numpy
from numpy.typing import NDArray

## personal (remote)
from jormi.ww_fields.uniform_grid.fields_3d import field_models
from jormi.ww_validation import validate_types

##
## === ABSTRACT BASE
##


@dataclass(frozen=True)
class Kernel(ABC):
    """
    A function of the field values at a set of points, returning one value per set.

    Each kernel declares `num_points`, the number of points it compares, and `valid_field_types`, the fields
    it is defined for.
    """

    num_points: ClassVar[int]
    valid_field_types: ClassVar[tuple[type, ...]]

    @abstractmethod
    def evaluate(
        self,
        *,
        point_values: NDArray[Any],
        separations: NDArray[Any],
    ) -> NDArray[Any]:
        """
        Evaluate the kernel on every set.

        Parameters
        ---
        - `point_values`:
            Shape (num_points, num_sets) for a scalar field; the base point comes first.

        - `separations`:
            Vectors from the base point to each other point; shape (num_points - 1, 3, num_sets).
        """
        ...


##
## === TWO-POINT KERNELS
##


@dataclass(frozen=True)
class StructureFunction(Kernel):
    """
    `|f(x + r) - f(x)|^order`.

    Fields
    ---
    - `order`:
        Positive; need not be an integer.
    """

    num_points: ClassVar[int] = 2
    valid_field_types: ClassVar[tuple[type, ...]] = (field_models.ScalarField_3D, )
    order: float

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_float(
            param=self.order,
            param_name="<order>",
            require_positive=True,
            allow_zero=False,
        )

    def evaluate(
        self,
        *,
        point_values: NDArray[Any],
        separations: NDArray[Any],
    ) -> NDArray[Any]:
        _ = separations  # only needed by kernels that depend on direction
        return numpy.abs(point_values[1] - point_values[0])**self.order


## } MODULE
