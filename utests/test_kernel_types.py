## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from loki import kernel_types

##
## === TEST SUITE
##


class TestStructureFunction_Evaluation(unittest.TestCase):

    def test_is_the_absolute_difference_to_the_power_of_the_order(
        self,
    ):
        point_values = numpy.array([[1.0, 5.0], [4.0, 3.0]])
        separations = numpy.ones((1, 3, 2))
        for order, expected_values in ((1.0, [3.0, 2.0]), (2.0, [9.0, 4.0]), (3.0, [27.0, 8.0])):
            with self.subTest(order=order):
                structure_function = kernel_types.StructureFunction(order=order)
                kernel_values = structure_function.evaluate(
                    point_values=point_values,
                    separations=separations,
                )
                numpy.testing.assert_allclose(
                    kernel_values,
                    expected_values,
                )

    def test_vector_difference_is_measured_by_its_magnitude(
        self,
    ):
        point_values = numpy.zeros((2, 3, 1))
        point_values[1, :, 0] = [1.0, -2.0, 2.0]
        structure_function = kernel_types.StructureFunction(order=2.0)
        kernel_values = structure_function.evaluate(
            point_values=point_values,
            separations=numpy.ones((1, 3, 1)),
        )
        numpy.testing.assert_allclose(kernel_values, [9.0])


class TestLongitudinalStructureFunction_Evaluation(unittest.TestCase):

    def _evaluate(
        self,
        *,
        difference: list[float],
        separation: list[float],
        order: float,
        keep_sign: bool,
    ) -> float:
        point_values = numpy.zeros((2, 3, 1))
        point_values[1, :, 0] = difference
        longitudinal_structure_function = kernel_types.LongitudinalStructureFunction(
            order=order,
            keep_sign=keep_sign,
        )
        kernel_values = longitudinal_structure_function.evaluate(
            point_values=point_values,
            separations=numpy.array(separation)[None, :, None],
        )
        return float(kernel_values[0])

    def test_only_the_component_along_the_separation_counts(
        self,
    ):
        for separation, expected_value in (
            ([0.5, 0.0, 0.0], 9.0),
            ([0.0, 7.0, 0.0], 16.0),
            (
                [
                    0.0,
                    0.0,
                    2.0,
                ],
                0.0,
            ),
        ):
            with self.subTest(separation=separation):
                kernel_value = self._evaluate(
                    difference=[3.0, 4.0, 0.0],
                    separation=separation,
                    order=2.0,
                    keep_sign=False,
                )
                self.assertAlmostEqual(kernel_value, expected_value)

    def test_sign_is_kept_only_when_asked(
        self,
    ):
        for keep_sign, expected_value in ((True, -8.0), (False, 8.0)):
            with self.subTest(keep_sign=keep_sign):
                kernel_value = self._evaluate(
                    difference=[-2.0, 5.0, 0.0],
                    separation=[1.0, 0.0, 0.0],
                    order=3.0,
                    keep_sign=keep_sign,
                )
                self.assertAlmostEqual(kernel_value, expected_value)

    def test_swapping_the_two_points_changes_nothing(
        self,
    ):
        kernel_value = self._evaluate(
            difference=[-2.0, 5.0, 1.0],
            separation=[1.0, 2.0, 0.5],
            order=3.0,
            keep_sign=True,
        )
        swapped_kernel_value = self._evaluate(
            difference=[2.0, -5.0, -1.0],
            separation=[-1.0, -2.0, -0.5],
            order=3.0,
            keep_sign=True,
        )
        self.assertAlmostEqual(kernel_value, swapped_kernel_value)


class TestTransverseStructureFunction_Evaluation(unittest.TestCase):

    def _evaluate(
        self,
        *,
        kernel: kernel_types.Kernel,
        difference: list[float],
        separation: list[float],
    ) -> float:
        point_values = numpy.zeros((2, 3, 1))
        point_values[1, :, 0] = difference
        kernel_values = kernel.evaluate(
            point_values=point_values,
            separations=numpy.array(separation)[None, :, None],
        )
        return float(kernel_values[0])

    def test_is_the_average_over_every_perpendicular_direction(
        self,
    ):
        ## the separation is along x_2, so the perpendicular directions are (cos(phi), sin(phi), 0)
        angles = numpy.linspace(
            start=0.0,
            stop=2.0 * numpy.pi,
            num=100_000,
            endpoint=False,
        )
        component_differences = 3.0 * numpy.cos(angles) - 4.0 * numpy.sin(angles)
        for order in (1.0, 2.0, 2.5, 3.0, 6.0):
            with self.subTest(order=order):
                kernel_value = self._evaluate(
                    kernel=kernel_types.TransverseStructureFunction(order=order),
                    difference=[3.0, -4.0, 7.0],
                    separation=[0.0, 0.0, 2.0],
                )
                expected_value = float(numpy.mean(numpy.abs(component_differences)**order))
                self.assertAlmostEqual(kernel_value / expected_value, 1.0, places=6)

    def test_total_is_longitudinal_plus_twice_transverse_at_second_order(
        self,
    ):
        kernel_values = [
            self._evaluate(
                kernel=_kernel,
                difference=[-2.0, 5.0, 1.0],
                separation=[1.0, 2.0, 0.5],
            ) for _kernel in (
                kernel_types.StructureFunction(order=2.0),
                kernel_types.LongitudinalStructureFunction(
                    order=2.0,
                    keep_sign=False,
                ),
                kernel_types.TransverseStructureFunction(order=2.0),
            )
        ]
        total_value, longitudinal_value, transverse_value = kernel_values
        self.assertAlmostEqual(total_value, longitudinal_value + 2.0 * transverse_value)

    def test_difference_along_the_separation_gives_zero(
        self,
    ):
        kernel_value = self._evaluate(
            kernel=kernel_types.TransverseStructureFunction(order=2.0),
            difference=[2.0, 4.0, 1.0],
            separation=[1.0, 2.0, 0.5],
        )
        self.assertAlmostEqual(kernel_value, 0.0)


class TestAutocorrelation_Evaluation(unittest.TestCase):

    def test_scalar_values_are_multiplied_and_keep_their_sign(
        self,
    ):
        autocorrelation = kernel_types.Autocorrelation()
        kernel_values = autocorrelation.evaluate(
            point_values=numpy.array([[2.0, -1.0], [-3.0, -4.0]]),
            separations=numpy.ones((1, 3, 2)),
        )
        numpy.testing.assert_allclose(kernel_values, [-6.0, 4.0])

    def test_vector_values_give_their_dot_product(
        self,
    ):
        point_values = numpy.zeros((2, 3, 1))
        point_values[0, :, 0] = [1.0, 2.0, 3.0]
        point_values[1, :, 0] = [4.0, -5.0, 1.0]
        autocorrelation = kernel_types.Autocorrelation()
        kernel_values = autocorrelation.evaluate(
            point_values=point_values,
            separations=numpy.ones((1, 3, 1)),
        )
        numpy.testing.assert_allclose(kernel_values, [-3.0])


class TestStructureFunction_Validation(unittest.TestCase):

    def test_rejects_an_order_that_is_not_positive(
        self,
    ):
        for order in (0.0, -1.0, numpy.nan):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    kernel_types.StructureFunction(order=order)
                with self.assertRaises(ValueError):
                    kernel_types.TransverseStructureFunction(order=order)


class TestLongitudinalStructureFunction_Validation(unittest.TestCase):

    def test_keeping_the_sign_needs_an_integer_order(
        self,
    ):
        with self.assertRaises(ValueError):
            kernel_types.LongitudinalStructureFunction(
                order=2.5,
                keep_sign=True,
            )
        kernel_types.LongitudinalStructureFunction(
            order=2.5,
            keep_sign=False,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
