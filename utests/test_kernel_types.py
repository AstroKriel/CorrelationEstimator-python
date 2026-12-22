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


class TestStructureFunction_Validation(unittest.TestCase):

    def test_rejects_an_order_that_is_not_positive(
        self,
    ):
        for order in (0.0, -1.0, numpy.nan):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    kernel_types.StructureFunction(order=order)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
