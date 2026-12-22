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

    def test_largest_variance_share_matches_the_values(
        self,
    ):
        largest_variance_shares = self._compute_binned_sums(slice(None)).compute_largest_variance_shares()
        for bin_index in range(3):
            bin_values = self.values[self.bin_indices == bin_index]
            squared_deviations = (bin_values - numpy.mean(bin_values))**2
            self.assertAlmostEqual(
                largest_variance_shares[bin_index],
                numpy.max(squared_deviations) / numpy.sum(squared_deviations),
            )

    def test_largest_variance_share_of_simple_bins(
        self,
    ):
        for name, values, expected_share, tolerance in (
            ("equal values", numpy.full(100, 0.1), 0.0, 0.0),
            ("one large value", numpy.array([0.0] * 9999 + [1.0]), 1.0, 1e-3),
            ("one small value", numpy.array([0.0] * 9999 + [-1.0]), 1.0, 1e-3),
            ("two opposite values", numpy.array([-1.0, 1.0]), 0.5, 1e-12),
        ):
            with self.subTest(name=name):
                binned_sums = binned_sum_types.compute_binned_sums(
                    values=values,
                    bin_indices=numpy.zeros(values.size, dtype=numpy.int64),
                    num_bins=1,
                )
                share = float(binned_sums.compute_largest_variance_shares()[0])
                self.assertAlmostEqual(share, expected_share, delta=tolerance)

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
        numpy.testing.assert_array_equal(merged_binned_sums.minima, binned_sums.minima)
        numpy.testing.assert_array_equal(merged_binned_sums.maxima, binned_sums.maxima)

    def test_merging_into_empty_sums_changes_nothing(
        self,
    ):
        binned_sums = self._compute_binned_sums(slice(None))
        merged_binned_sums = binned_sum_types.create_empty_binned_sums(3).merge(binned_sums)
        for array_name in ("counts", "sums", "sums_of_squares", "minima", "maxima"):
            numpy.testing.assert_array_equal(
                getattr(merged_binned_sums, array_name),
                getattr(binned_sums, array_name),
            )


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
