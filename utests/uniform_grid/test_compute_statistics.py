## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import itertools
import unittest

from collections.abc import Callable
from typing import Any
from unittest import mock

## third-party
import numpy

from numpy.typing import NDArray

## personal (remote)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_types import bounds_types

## local
from loki import kernel_types, separation_bin_types
from loki.uniform_grid import compute_statistics, draw_point_sets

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


def _make_random_vfield() -> field_models.VectorField_3D:
    ## a ramp that jumps back down at the periodic face, like a shock, so odd orders that keep the sign are negative
    ramp = numpy.linspace(
        start=-2.0,
        stop=2.0,
        num=_NUM_CELLS,
    )
    varray_3d = numpy.random.default_rng(4).normal(size=(3, _NUM_CELLS, _NUM_CELLS, _NUM_CELLS))
    varray_3d[0] += ramp[:, None, None]
    varray_3d[1] += 0.5 * ramp[None, :, None]
    return field_models.VectorField_3D.from_3d_varray(
        varray_3d=varray_3d,
        uniform_grid_domain_3d=_make_domain(),
        field_name="v",
        latex_label="v",
    )


def _evaluate_longitudinal(
    *,
    differences: NDArray[Any],
    direction: NDArray[Any],
    order: int,
    keep_sign: bool,
) -> NDArray[Any]:
    longitudinal_differences = numpy.einsum("i...,i->...", differences, direction)
    if keep_sign:
        return longitudinal_differences**order
    else:
        return numpy.abs(longitudinal_differences)**order


def _compute_perpendicular_magnitudes(
    *,
    differences: NDArray[Any],
    direction: NDArray[Any],
) -> NDArray[Any]:
    """Compute `|df_i x r_i| / |r|`, a different route from the projection in `loki`."""
    cross_products = numpy.cross(
        differences,
        direction,
        axisa=0,
        axisb=0,
        axisc=0,
    )
    return numpy.linalg.norm(cross_products, axis=0)


def _compute_exact_averages(
    *,
    farray_3d: NDArray[Any],
    evaluate_pairs_fn: Callable[[NDArray[Any], NDArray[Any], NDArray[Any]], NDArray[Any]],
) -> list[float]:
    """
    Average over every pair of cells, one offset at a time.

    `evaluate_pairs_fn` takes the values at the first and second points, and the unit vector along the separation.
    """
    means_per_bin: list[list[float]] = [[] for _ in range(_BINS.num_bins)]
    offsets = range(-_NUM_CELLS // 2, _NUM_CELLS // 2 + 1)
    for cell_offset in itertools.product(offsets, offsets, offsets):
        magnitude = float(numpy.linalg.norm(cell_offset))
        if (magnitude >= 1.0) and (magnitude <= 6.0):
            shifted_farray_3d = numpy.roll(
                farray_3d,
                shift=tuple(-_offset for _offset in cell_offset),
                axis=(-3, -2, -1),
            )
            bin_index = int(numpy.sum(magnitude >= _BINS.bin_edges[1:-1]))
            values = evaluate_pairs_fn(
                farray_3d,
                shifted_farray_3d,
                numpy.array(cell_offset) / magnitude,
            )
            means_per_bin[bin_index].append(float(numpy.mean(values)))
    return [float(numpy.mean(_means)) for _means in means_per_bin]


def _get_max_error_in_sigma(
    *,
    binned_statistic: compute_statistics.BinnedStatistic,
    exact_averages: list[float],
) -> float:
    normalised_errors = (binned_statistic.values - exact_averages) / binned_statistic.standard_errors
    return float(numpy.max(numpy.abs(normalised_errors)))


##
## === TEST SUITE
##


class TestComputeBinnedStatistic_StructureFunction(unittest.TestCase):

    def test_scalar_field_matches_average_over_every_pair(
        self,
    ):
        sfield_3d = _make_random_sfield()
        for order in (1.0, 2.0, 3.0):
            with self.subTest(order=order):
                binned_statistic = compute_statistics.compute_binned_statistic(
                    field_3d=sfield_3d,
                    kernel=kernel_types.StructureFunction(order=order),
                    separation_bins=_BINS,
                    num_pairs_per_bin=200_000,
                    seed=1,
                )
                max_error_in_sigma = _get_max_error_in_sigma(
                    binned_statistic=binned_statistic,
                    exact_averages=_compute_exact_averages(
                        farray_3d=field_models.extract_3d_sarray(sfield_3d),
                        evaluate_pairs_fn=lambda _values,
                        _shifted_values,
                        _: numpy.abs(_shifted_values - _values)**order,
                    ),
                )
                self.assertLess(max_error_in_sigma, 4.0)

    def test_vector_field_matches_average_over_every_pair(
        self,
    ):
        vfield_3d = _make_random_vfield()
        for order in (1.0, 2.0, 3.0):
            with self.subTest(order=order):
                binned_statistic = compute_statistics.compute_binned_statistic(
                    field_3d=vfield_3d,
                    kernel=kernel_types.StructureFunction(order=order),
                    separation_bins=_BINS,
                    num_pairs_per_bin=200_000,
                    seed=1,
                )
                max_error_in_sigma = _get_max_error_in_sigma(
                    binned_statistic=binned_statistic,
                    exact_averages=_compute_exact_averages(
                        farray_3d=field_models.extract_3d_varray(vfield_3d),
                        evaluate_pairs_fn=lambda _values,
                        _shifted_values,
                        _: numpy.linalg.norm(_shifted_values - _values, axis=0)**order,
                    ),
                )
                self.assertLess(max_error_in_sigma, 4.0)

    def test_longitudinal_matches_average_over_every_pair(
        self,
    ):
        vfield_3d = _make_random_vfield()
        for order, keep_sign in ((2.0, False), (3.0, False), (3.0, True)):
            with self.subTest(
                    order=order,
                    keep_sign=keep_sign,
            ):
                binned_statistic = compute_statistics.compute_binned_statistic(
                    field_3d=vfield_3d,
                    kernel=kernel_types.LongitudinalStructureFunction(
                        order=order,
                        keep_sign=keep_sign,
                    ),
                    separation_bins=_BINS,
                    num_pairs_per_bin=200_000,
                    seed=1,
                )
                max_error_in_sigma = _get_max_error_in_sigma(
                    binned_statistic=binned_statistic,
                    exact_averages=_compute_exact_averages(
                        farray_3d=field_models.extract_3d_varray(vfield_3d),
                        evaluate_pairs_fn=lambda _values,
                        _shifted_values,
                        _direction: _evaluate_longitudinal(
                            differences=_shifted_values - _values,
                            direction=_direction,
                            order=int(order),
                            keep_sign=keep_sign,
                        ),
                    ),
                )
                self.assertLess(max_error_in_sigma, 4.0)

    def test_transverse_matches_average_over_every_pair(
        self,
    ):
        vfield_3d = _make_random_vfield()
        ## averages of |cos(phi)|^order over a circle
        for order, component_factor in (
            (1.0, 2.0 / numpy.pi),
            (2.0, 1.0 / 2.0),
            (3.0, 4.0 / (3.0 * numpy.pi)),
        ):
            with self.subTest(order=order):
                binned_statistic = compute_statistics.compute_binned_statistic(
                    field_3d=vfield_3d,
                    kernel=kernel_types.TransverseStructureFunction(order=order),
                    separation_bins=_BINS,
                    num_pairs_per_bin=200_000,
                    seed=1,
                )
                max_error_in_sigma = _get_max_error_in_sigma(
                    binned_statistic=binned_statistic,
                    exact_averages=_compute_exact_averages(
                        farray_3d=field_models.extract_3d_varray(vfield_3d),
                        evaluate_pairs_fn=lambda _values,
                        _shifted_values,
                        _direction: component_factor * _compute_perpendicular_magnitudes(
                            differences=_shifted_values - _values,
                            direction=_direction,
                        )**order,
                    ),
                )
                self.assertLess(max_error_in_sigma, 4.0)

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
            field_3d=sfield_3d,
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
                field_3d=sfield_3d,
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


class TestComputeBinnedStatistic_Autocorrelation(unittest.TestCase):

    def test_scalar_field_matches_average_over_every_pair(
        self,
    ):
        sfield_3d = _make_random_sfield()
        binned_statistic = compute_statistics.compute_binned_statistic(
            field_3d=sfield_3d,
            kernel=kernel_types.Autocorrelation(),
            separation_bins=_BINS,
            num_pairs_per_bin=200_000,
            seed=1,
        )
        max_error_in_sigma = _get_max_error_in_sigma(
            binned_statistic=binned_statistic,
            exact_averages=_compute_exact_averages(
                farray_3d=field_models.extract_3d_sarray(sfield_3d),
                evaluate_pairs_fn=lambda _values,
                _shifted_values,
                _: _values * _shifted_values,
            ),
        )
        self.assertLess(max_error_in_sigma, 4.0)

    def test_vector_field_matches_average_over_every_pair(
        self,
    ):
        vfield_3d = _make_random_vfield()
        binned_statistic = compute_statistics.compute_binned_statistic(
            field_3d=vfield_3d,
            kernel=kernel_types.Autocorrelation(),
            separation_bins=_BINS,
            num_pairs_per_bin=200_000,
            seed=1,
        )
        max_error_in_sigma = _get_max_error_in_sigma(
            binned_statistic=binned_statistic,
            exact_averages=_compute_exact_averages(
                farray_3d=field_models.extract_3d_varray(vfield_3d),
                evaluate_pairs_fn=lambda _values,
                _shifted_values,
                _: numpy.sum(_values * _shifted_values, axis=0),
            ),
        )
        self.assertLess(max_error_in_sigma, 4.0)


class TestComputeBinnedStatistics_SharedPairs(unittest.TestCase):

    def test_each_kernel_matches_its_own_run(
        self,
    ):
        vfield_3d = _make_random_vfield()
        kernels: list[kernel_types.Kernel] = [
            kernel_types.StructureFunction(order=2.0),
            kernel_types.LongitudinalStructureFunction(
                order=3.0,
                keep_sign=True,
            ),
            kernel_types.StructureFunction(order=4.0),
        ]
        ## small enough to need several batches
        with mock.patch.object(compute_statistics, "_MAX_PAIRS_PER_BATCH", 3000):
            binned_statistics = compute_statistics.compute_binned_statistics(
                field_3d=vfield_3d,
                kernels=kernels,
                separation_bins=_BINS,
                num_pairs_per_bin=2500,
                seed=1,
            )
            self.assertEqual([_binned_statistic.kernel for _binned_statistic in binned_statistics], kernels)
            for kernel, binned_statistic in zip(kernels, binned_statistics):
                expected_binned_statistic = compute_statistics.compute_binned_statistic(
                    field_3d=vfield_3d,
                    kernel=kernel,
                    separation_bins=_BINS,
                    num_pairs_per_bin=2500,
                    seed=1,
                )
                for array_name in (
                        "num_pairs",
                        "mean_separations",
                        "values",
                        "standard_errors",
                        "largest_variance_shares",
                ):
                    with self.subTest(
                            kernel=kernel,
                            array_name=array_name,
                    ):
                        numpy.testing.assert_array_equal(
                            getattr(binned_statistic, array_name),
                            getattr(expected_binned_statistic, array_name),
                        )

    def test_pairs_are_drawn_once_for_every_kernel(
        self,
    ):
        with mock.patch.object(
                draw_point_sets,
                "draw_pairs",
                wraps=draw_point_sets.draw_pairs,
        ) as draw_pairs_spy:
            compute_statistics.compute_binned_statistics(
                field_3d=_make_random_sfield(),
                kernels=[kernel_types.StructureFunction(order=float(_order)) for _order in range(1, 7)],
                separation_bins=_BINS,
                num_pairs_per_bin=100,
                seed=1,
            )
        self.assertEqual(draw_pairs_spy.call_count, 1)

    def test_no_kernels_raises(
        self,
    ):
        with self.assertRaises(ValueError):
            compute_statistics.compute_binned_statistics(
                field_3d=_make_random_sfield(),
                kernels=[],
                separation_bins=_BINS,
                num_pairs_per_bin=100,
                seed=1,
            )

    def test_one_kernel_that_refuses_the_field_raises(
        self,
    ):
        with self.assertRaises(TypeError):
            compute_statistics.compute_binned_statistics(
                field_3d=_make_random_sfield(),
                kernels=[
                    kernel_types.StructureFunction(order=2.0),
                    kernel_types.LongitudinalStructureFunction(
                        order=2.0,
                        keep_sign=False,
                    ),
                ],
                separation_bins=_BINS,
                num_pairs_per_bin=100,
                seed=1,
            )


class TestComputeBinnedStatistic_DominatedBins(unittest.TestCase):

    def _compute_structure_function(
        self,
        *,
        field_is_intermittent: bool,
        verbose: bool,
    ) -> compute_statistics.BinnedStatistic:
        """Compute the sixth order of an intermittent field from few pairs, or the second of a Gaussian field from many."""
        sarray_3d = numpy.random.default_rng(5).normal(size=(_NUM_CELLS, _NUM_CELLS, _NUM_CELLS))
        order = 2.0
        num_pairs_per_bin = 20_000
        if field_is_intermittent:
            ## the exponential makes a few values very large
            sarray_3d = numpy.exp(2.0 * sarray_3d)
            order = 6.0
            num_pairs_per_bin = 500
        return compute_statistics.compute_binned_statistic(
            field_3d=field_models.ScalarField_3D.from_3d_sarray(
                sarray_3d=sarray_3d,
                uniform_grid_domain_3d=_make_domain(),
                field_name="q",
                latex_label="q",
            ),
            kernel=kernel_types.StructureFunction(order=order),
            separation_bins=_BINS,
            num_pairs_per_bin=num_pairs_per_bin,
            seed=1,
            verbose=verbose,
        )

    def test_only_the_intermittent_field_is_flagged(
        self,
    ):
        for field_is_intermittent in (False, True):
            with self.subTest(field_is_intermittent=field_is_intermittent):
                binned_statistic = self._compute_structure_function(
                    field_is_intermittent=field_is_intermittent,
                    verbose=False,
                )
                numpy.testing.assert_array_equal(
                    binned_statistic.find_dominated_bins(),
                    field_is_intermittent,
                )

    def test_cutoff_can_be_changed(
        self,
    ):
        binned_statistic = self._compute_structure_function(
            field_is_intermittent=True,
            verbose=False,
        )
        self.assertFalse(numpy.any(binned_statistic.find_dominated_bins(max_variance_share=1.0)))

    def test_warning_is_logged_only_when_bins_are_dominated_and_verbose(
        self,
    ):
        for field_is_intermittent, verbose, num_expected_warnings in (
            (True, True, 1),
            (True, False, 0),
            (False, True, 0),
        ):
            with self.subTest(
                    field_is_intermittent=field_is_intermittent,
                    verbose=verbose,
            ):
                with mock.patch(
                        "loki.uniform_grid.compute_statistics.manage_log.log_outcome", ) as log_outcome_mock:
                    self._compute_structure_function(
                        field_is_intermittent=field_is_intermittent,
                        verbose=verbose,
                    )
                self.assertEqual(log_outcome_mock.call_count, num_expected_warnings)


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
                field_3d=_make_random_sfield(),
                kernel=kernel_types.StructureFunction(order=2.0),
                separation_bins=_BINS,
                num_pairs_per_bin=1234,
                seed=1,
            )
        self.assertEqual(binned_statistic.num_pairs.tolist(), [1234, 1234, 1234])


class TestComputeBinnedStatistic_Validation(unittest.TestCase):

    def test_directional_kernels_refuse_a_scalar_field(
        self,
    ):
        for kernel in (
                kernel_types.LongitudinalStructureFunction(
                    order=2.0,
                    keep_sign=False,
                ),
                kernel_types.TransverseStructureFunction(order=2.0),
        ):
            with self.subTest(kernel=kernel):
                with self.assertRaises(TypeError):
                    compute_statistics.compute_binned_statistic(
                        field_3d=_make_random_sfield(),
                        kernel=kernel,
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
