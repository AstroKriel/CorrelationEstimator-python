## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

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
            Shape (num_points, num_sets) for a scalar field and (num_points, 3, num_sets) for a vector field; the
            base point comes first.

        - `separations`:
            Vectors from the base point to each other point; shape (num_points - 1, 3, num_sets).
        """
        ...


##
## === INPUT VALIDATION
##


def _ensure_positive_order(
    order: float,
) -> None:
    validate_types.ensure_finite_float(
        param=order,
        param_name="<order>",
        require_positive=True,
        allow_zero=False,
    )


##
## === INTERNAL HELPERS
##


def _compute_unit_vectors(
    separation_vectors: NDArray[Any],
) -> NDArray[Any]:
    """Compute `r_i / |r|`; shape (3, num_sets), as is `separation_vectors`."""
    separation_magnitudes = numpy.sqrt(
        numpy.sum(
            separation_vectors**2,
            axis=0,
        ),
    )
    return separation_vectors / separation_magnitudes


##
## === TWO-POINT KERNELS
##


@dataclass(frozen=True)
class StructureFunction(Kernel):
    """
    `|f(x + r) - f(x)|^order`; for a vector field, `|.|` is the magnitude of the difference vector.

    Fields
    ---
    - `order`:
        Positive; need not be an integer.
    """

    num_points: ClassVar[int] = 2
    valid_field_types: ClassVar[tuple[type, ...]] = (
        field_models.ScalarField_3D,
        field_models.VectorField_3D,
    )
    order: float

    def __post_init__(
        self,
    ) -> None:
        _ensure_positive_order(self.order)

    def evaluate(
        self,
        *,
        point_values: NDArray[Any],
        separations: NDArray[Any],
    ) -> NDArray[Any]:
        _ = separations  # only needed by kernels that depend on direction
        differences = point_values[1] - point_values[0]
        if differences.ndim == 1:
            difference_magnitudes = numpy.abs(differences)
        else:
            difference_magnitudes = numpy.sqrt(
                numpy.sum(
                    differences**2,
                    axis=0,
                ),
            )
        return difference_magnitudes**self.order


@dataclass(frozen=True)
class LongitudinalStructureFunction(Kernel):
    """
    `(df_r)^order` or `|df_r|^order`, with `df_r = (f_i(x + r) - f_i(x)) r_i / |r|` the difference along `r_i`.

    Fields
    ---
    - `order`:
        Positive; must be an integer when `keep_sign` is `True`.

    - `keep_sign`:
        Whether to raise `df_r` itself to the power, instead of `|df_r|`. The two only differ for odd orders,
        where keeping the sign lets compression and expansion cancel, as in the 4/5 law of Kolmogorov.
    """

    num_points: ClassVar[int] = 2
    valid_field_types: ClassVar[tuple[type, ...]] = (field_models.VectorField_3D, )
    order: float
    keep_sign: bool

    def __post_init__(
        self,
    ) -> None:
        _ensure_positive_order(self.order)
        validate_types.ensure_type(
            param=self.keep_sign,
            valid_types=bool,
            param_name="<keep_sign>",
        )
        order_is_integer = float(self.order).is_integer()
        if self.keep_sign and not order_is_integer:
            raise ValueError(
                f"`<order>` must be an integer when `<keep_sign>` is `True`; got `{self.order}`.",
            )

    def evaluate(
        self,
        *,
        point_values: NDArray[Any],
        separations: NDArray[Any],
    ) -> NDArray[Any]:
        differences = point_values[1] - point_values[0]
        unit_vectors = _compute_unit_vectors(separations[0])
        ## df_r = df_i r_i / |r|
        longitudinal_differences = numpy.sum(
            differences * unit_vectors,
            axis=0,
        )
        if self.keep_sign:
            return longitudinal_differences**int(self.order)
        else:
            return numpy.abs(longitudinal_differences)**self.order


@dataclass(frozen=True)
class TransverseStructureFunction(Kernel):
    """
    `|df_t|^order`, with `df_t` the difference along one direction perpendicular to `r_i`.

    No perpendicular direction is special, so the result is the average over all of them, which is exact for each
    pair: `|df_perp|^order` times the average of `|cos(phi)|^order` over a circle, with `df_perp` the whole
    perpendicular part of the difference vector. That average is `component_factor`; divide by it to get the
    statistic of `|df_perp|`, which some papers call the transverse structure function instead.

    At second order, the total is the longitudinal plus twice the transverse structure function. There is no
    version that keeps the sign, since opposite directions cancel.

    Fields
    ---
    - `order`:
        Positive; need not be an integer.
    """

    num_points: ClassVar[int] = 2
    valid_field_types: ClassVar[tuple[type, ...]] = (field_models.VectorField_3D, )
    order: float

    def __post_init__(
        self,
    ) -> None:
        _ensure_positive_order(self.order)

    @property
    def component_factor(
        self,
    ) -> float:
        """Average of `|cos(phi)|^order` over a circle; `1/2` at second order."""
        ## Gamma((p + 1) / 2) / (sqrt(pi) Gamma(p / 2 + 1)); the logarithms do not overflow at high orders
        log_gamma_ratio = math.lgamma(0.5 * (self.order + 1.0)) - math.lgamma(0.5 * self.order + 1.0)
        return math.exp(log_gamma_ratio) / math.sqrt(math.pi)

    def evaluate(
        self,
        *,
        point_values: NDArray[Any],
        separations: NDArray[Any],
    ) -> NDArray[Any]:
        differences = point_values[1] - point_values[0]
        unit_vectors = _compute_unit_vectors(separations[0])
        longitudinal_differences = numpy.sum(
            differences * unit_vectors,
            axis=0,
        )
        perpendicular_differences = differences - longitudinal_differences * unit_vectors
        perpendicular_magnitudes = numpy.sqrt(
            numpy.sum(
                perpendicular_differences**2,
                axis=0,
            ),
        )
        return self.component_factor * perpendicular_magnitudes**self.order


@dataclass(frozen=True)
class Autocorrelation(Kernel):
    """
    `f(x) f(x + r)`; for a vector field, the dot product `f_i(x) f_i(x + r)`.

    The mean of the field is not removed. Where the field has one, its square is added to every value, so subtract
    the mean first to get the correlation of the fluctuations.
    """

    num_points: ClassVar[int] = 2
    valid_field_types: ClassVar[tuple[type, ...]] = (
        field_models.ScalarField_3D,
        field_models.VectorField_3D,
    )

    def evaluate(
        self,
        *,
        point_values: NDArray[Any],
        separations: NDArray[Any],
    ) -> NDArray[Any]:
        _ = separations  # only needed by kernels that depend on direction
        products = point_values[0] * point_values[1]
        if products.ndim == 1:
            return products
        else:
            return numpy.sum(
                products,
                axis=0,
            )


## } MODULE
