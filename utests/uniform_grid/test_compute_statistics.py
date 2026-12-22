## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest
from unittest import mock

## third-party
import numpy

## personal (remote)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_types import bounds_types

## local
from loki import kernel_types, separation_bin_types
from loki.uniform_grid import compute_statistics

##
## === CONSTANTS
##

_NUM_CELLS: int = 12
_BINS = separation_bin_types.SeparationBins(bin_edges=numpy.array([1.0, 2.0, 3.5, 6.0]))

##
## === HELPERS
##


def _make_domain() -> domain_models.UniformGridDomain_3D:
    bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=float(_NUM_CELLS),
    )
    return domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=(_NUM_CELLS, _NUM_CELLS, _NUM_CELLS),
        domain_bounds=(bounds, bounds, bounds),
    )


def _make_random_sfield() -> field_models.ScalarField_3D:
    ## uneven along each axis, so a swapped or misdirected axis changes the result
    white_noise = numpy.random.default_rng(3).normal(size=(_NUM_CELLS, _NUM_CELLS, _NUM_CELLS))
    sarray_3d = numpy.cumsum(white_noise, axis=0) + 0.3 * numpy.cumsum(white_noise, axis=1)
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=_make_domain(),
        field_name="q",
        latex_label="q",
    )


def _compute_exact_structure_function(
    *,
    sfield_3d: field_models.ScalarField_3D,
    order: float,
) -> list[float]:
    """Average over every pair of cells, one offset at a time."""
    sarray_3d = field_models.extract_3d_sarray(sfield_3d)
    means_per_bin: list[list[float]] = [[] for _ in range(_BINS.num_bins)]
    offsets = range(-_NUM_CELLS // 2, _NUM_CELLS // 2 + 1)
    for x0_offset in offsets:
        for x1_offset in offsets:
            for x2_offset in offsets:
                magnitude = numpy.sqrt(x0_offset**2 + x1_offset**2 + x2_offset**2)
                if (magnitude >= 1.0) and (magnitude <= 6.0):
                    shifted_sarray_3d = numpy.roll(
                        sarray_3d,
                        shift=(-x0_offset, -x1_offset, -x2_offset),
                        axis=(0, 1, 2),
                    )
                    bin_index = int(numpy.sum(magnitude >= _BINS.bin_edges[1:-1]))
                    means_per_bin[bin_index].append(
                        float(numpy.mean(numpy.abs(shifted_sarray_3d - sarray_3d)**order)),
                    )
    return [float(numpy.mean(_means)) for _means in means_per_bin]


##
## === TEST SUITE
##


class TestComputeBinnedStatistic_StructureFunction(unittest.TestCase):

    def test_matches_average_over_every_pair(
        self,
    ):
        sfield_3d = _make_random_sfield()
        for order in (1.0, 2.0, 3.0):
            with self.subTest(order=order):
                binned_statistic = compute_statistics.compute_binned_statistic(
                    sfield_3d=sfield_3d,
                    kernel=kernel_types.StructureFunction(order=order),
                    separation_bins=_BINS,
                    num_pairs_per_bin=200_000,
                    seed=1,
                )
                exact_values = _compute_exact_structure_function(
                    sfield_3d=sfield_3d,
                    order=order,
                )
                normalised_errors = (
                    binned_statistic.values - exact_values
                ) / binned_statistic.standard_errors
                self.assertLess(numpy.max(numpy.abs(normalised_errors)), 4.0)
                self.assertLess(
                    numpy.max(binned_statistic.standard_errors / binned_statistic.values),
                    0.01,
                )

    def test_uniform_field_gives_zero(
        self,
    ):
        sfield_3d = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=numpy.full((_NUM_CELLS, _NUM_CELLS, _NUM_CELLS), 7.0),
            uniform_grid_domain_3d=_make_domain(),
            field_name="q",
            latex_label="q",
        )
        binned_statistic = compute_statistics.compute_binned_statistic(
            sfield_3d=sfield_3d,
            kernel=kernel_types.StructureFunction(order=2.0),
            separation_bins=_BINS,
            num_pairs_per_bin=100,
            seed=1,
        )
        numpy.testing.assert_array_equal(binned_statistic.values, 0.0)
        numpy.testing.assert_array_equal(binned_statistic.standard_errors, 0.0)

    def test_standard_error_matches_scatter_between_seeds(
        self,
    ):
        sfield_3d = _make_random_sfield()
        binned_statistics = [
            compute_statistics.compute_binned_statistic(
                sfield_3d=sfield_3d,
                kernel=kernel_types.StructureFunction(order=2.0),
                separation_bins=_BINS,
                num_pairs_per_bin=1000,
                seed=_seed,
            ) for _seed in range(300)
        ]
        scatter = numpy.std(
            [_binned_statistic.values for _binned_statistic in binned_statistics],
            axis=0,
            ddof=1,
        )
        mean_standard_errors = numpy.mean(
            [_binned_statistic.standard_errors for _binned_statistic in binned_statistics],
            axis=0,
        )
        numpy.testing.assert_allclose(mean_standard_errors, scatter, rtol=0.15)


class TestComputeBinnedStatistic_Batches(unittest.TestCase):

    def test_split_covers_every_pair_within_the_limit(
        self,
    ):
        with mock.patch.object(compute_statistics, "_MAX_PAIRS_PER_BATCH", 30):
            batch_sizes = compute_statistics._split_into_batches(
                num_pairs_per_bin=25,
                num_bins=3,
            )
        self.assertEqual(batch_sizes, [10, 10, 5])

    def test_every_bin_gets_the_requested_number_of_pairs(
        self,
    ):
        with mock.patch.object(compute_statistics, "_MAX_PAIRS_PER_BATCH", 300):
            binned_statistic = compute_statistics.compute_binned_statistic(
                sfield_3d=_make_random_sfield(),
                kernel=kernel_types.StructureFunction(order=2.0),
                separation_bins=_BINS,
                num_pairs_per_bin=1234,
                seed=1,
            )
        self.assertEqual(binned_statistic.num_pairs.tolist(), [1234, 1234, 1234])


class TestComputeBinnedStatistic_Validation(unittest.TestCase):

    def test_vector_field_raises(
        self,
    ):
        vfield_3d = field_models.VectorField_3D.from_3d_varray(
            varray_3d=numpy.zeros((3, _NUM_CELLS, _NUM_CELLS, _NUM_CELLS)),
            uniform_grid_domain_3d=_make_domain(),
            field_name="v",
            latex_label="v",
        )
        with self.assertRaises(TypeError):
            compute_statistics.compute_binned_statistic(
                sfield_3d=vfield_3d,  # pyright: ignore[reportArgumentType]
                kernel=kernel_types.StructureFunction(order=2.0),
                separation_bins=_BINS,
                num_pairs_per_bin=10,
                seed=1,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
