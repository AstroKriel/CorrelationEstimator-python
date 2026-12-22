## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from loki import separation_bin_types

##
## === TEST SUITE
##


class TestSeparationBins_Validation(unittest.TestCase):

    def test_rejects_invalid_edges(
        self,
    ):
        for bin_edges in ([1.0], [0.0, 1.0], [2.0, 1.0], [1.0, 1.0], [1.0, numpy.nan]):
            with self.subTest(bin_edges=bin_edges):
                with self.assertRaises(ValueError):
                    separation_bin_types.SeparationBins(bin_edges=numpy.array(bin_edges))

    def test_edges_are_a_read_only_copy(
        self,
    ):
        bin_edges = numpy.array([1.0, 2.0])
        separation_bins = separation_bin_types.SeparationBins(bin_edges=bin_edges)
        bin_edges[0] = 5.0
        self.assertEqual(separation_bins.bin_edges[0], 1.0)
        with self.assertRaises(ValueError):
            separation_bins.bin_edges[0] = 5.0


class TestSeparationBins_Indices(unittest.TestCase):

    def test_edges_belong_to_the_bin_above_except_the_last(
        self,
    ):
        separation_bins = separation_bin_types.SeparationBins(bin_edges=numpy.array([1.0, 2.0, 4.0]))
        bin_indices = separation_bins.get_bin_indices(numpy.array([0.5, 1.0, 1.5, 2.0, 4.0, 4.1]))
        self.assertEqual(bin_indices.tolist(), [-1, 0, 0, 1, 1, 2])

    def test_log_bins_have_a_constant_edge_ratio(
        self,
    ):
        separation_bins = separation_bin_types.create_log_separation_bins(
            min_separation=1.0,
            max_separation=16.0,
            num_bins=4,
        )
        numpy.testing.assert_allclose(separation_bins.bin_edges, [1.0, 2.0, 4.0, 8.0, 16.0])


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
