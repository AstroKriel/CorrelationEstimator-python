## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from loki import binned_sum_types

##
## === TEST SUITE
##


class TestBinnedSums_Statistics(unittest.TestCase):

    def setUp(
        self,
    ):
        random_generator = numpy.random.default_rng(1)
        self.values = random_generator.normal(size=1000)
        self.bin_indices = random_generator.integers(
            low=0,
            high=3,
            size=1000,
        )

    def _compute_binned_sums(
        self,
        selection: slice,
    ) -> binned_sum_types.BinnedSums:
        return binned_sum_types.compute_binned_sums(
            values=self.values[selection],
            bin_indices=self.bin_indices[selection],
            num_bins=3,
        )

    def test_matches_statistics_computed_bin_by_bin(
        self,
    ):
        binned_sums = self._compute_binned_sums(slice(None))
        means = binned_sums.compute_means()
        standard_errors = binned_sums.compute_standard_errors()
        for bin_index in range(3):
            bin_values = self.values[self.bin_indices == bin_index]
            self.assertAlmostEqual(means[bin_index], numpy.mean(bin_values))
            self.assertAlmostEqual(
                standard_errors[bin_index],
                numpy.std(bin_values, ddof=1) / numpy.sqrt(bin_values.size),
            )

    def test_merging_two_parts_matches_one_pass(
        self,
    ):
        merged_binned_sums = self._compute_binned_sums(
            slice(
                0,
                300,
            ),
        ).merge(
            self._compute_binned_sums(
                slice(
                    300,
                    None,
                ),
            ),
        )
        binned_sums = self._compute_binned_sums(slice(None))
        numpy.testing.assert_array_equal(merged_binned_sums.counts, binned_sums.counts)
        numpy.testing.assert_allclose(merged_binned_sums.sums, binned_sums.sums)
        numpy.testing.assert_allclose(merged_binned_sums.sums_of_squares, binned_sums.sums_of_squares)


class TestBinnedSums_Validation(unittest.TestCase):

    def test_rejects_values_outside_every_bin(
        self,
    ):
        for bin_index in (-1, 2):
            with self.subTest(bin_index=bin_index):
                with self.assertRaises(ValueError):
                    binned_sum_types.compute_binned_sums(
                        values=numpy.array([1.0]),
                        bin_indices=numpy.array([bin_index]),
                        num_bins=2,
                    )

    def test_rejects_nonfinite_values(
        self,
    ):
        with self.assertRaises(ValueError):
            binned_sum_types.compute_binned_sums(
                values=numpy.array([numpy.nan]),
                bin_indices=numpy.array([0]),
                num_bins=1,
            )

    def test_mean_of_an_empty_bin_raises(
        self,
    ):
        binned_sums = binned_sum_types.compute_binned_sums(
            values=numpy.array([1.0]),
            bin_indices=numpy.array([0]),
            num_bins=2,
        )
        with self.assertRaises(ValueError):
            binned_sums.compute_means()


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
