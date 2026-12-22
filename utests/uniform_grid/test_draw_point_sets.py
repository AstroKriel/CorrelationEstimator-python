## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## personal (remote)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models
from jormi.ww_types import bounds_types

## local
from loki import separation_bin_types
from loki.uniform_grid import draw_point_sets, point_set_types

##
## === HELPERS
##


def _make_domain(
    *,
    resolution: tuple[int, int, int],
    domain_lengths: tuple[float, float, float],
    is_periodic: bool = True,
) -> domain_models.UniformGridDomain_3D:
    x0_length, x1_length, x2_length = domain_lengths
    return domain_models.UniformGridDomain_3D(
        periodicity=(is_periodic, is_periodic, is_periodic),
        resolution=resolution,
        domain_bounds=(
            bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=x0_length,
            ),
            bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=x1_length,
            ),
            bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=x2_length,
            ),
        ),
    )


def _draw(
    *,
    domain: domain_models.UniformGridDomain_3D,
    bin_edges: list[float],
    num_pairs_per_bin: int,
    seed: int = 1,
) -> point_set_types.PointSets_3D:
    return draw_point_sets.draw_pairs(
        uniform_grid_domain_3d=domain,
        separation_bins=separation_bin_types.SeparationBins(bin_edges=numpy.array(bin_edges)),
        num_pairs_per_bin=num_pairs_per_bin,
        random_generator=numpy.random.default_rng(seed),
    )


##
## === TEST SUITE
##


class TestDrawPairs_Separations(unittest.TestCase):

    def setUp(
        self,
    ):
        ## cells of width 1 along every axis, so separations are in cells
        self.cubic_domain = _make_domain(
            resolution=(16, 16, 16),
            domain_lengths=(16.0, 16.0, 16.0),
        )
        ## cells of width (1, 0.5, 2)
        self.stretched_domain = _make_domain(
            resolution=(16, 32, 8),
            domain_lengths=(16.0, 16.0, 16.0),
        )

    def test_every_separation_falls_in_its_bin(
        self,
    ):
        bin_edges = [1.0, 2.0, 4.0, 8.0]
        for domain in (self.cubic_domain, self.stretched_domain):
            point_sets_3d = _draw(
                domain=domain,
                bin_edges=bin_edges,
                num_pairs_per_bin=500,
            )
            self.assertEqual(point_sets_3d.num_sets, 1500)
            self.assertEqual(point_sets_3d.num_points, 2)
            bin_indices = numpy.digitize(point_sets_3d.separation_magnitudes[0], bin_edges[:-1]) - 1
            numpy.testing.assert_array_equal(bin_indices, numpy.repeat([0, 1, 2], 500))
            self.assertLessEqual(numpy.max(point_sets_3d.separation_magnitudes), 8.0)

    def test_every_offset_in_a_bin_is_equally_likely(
        self,
    ):
        num_pairs = 200_000
        for domain in (self.cubic_domain, self.stretched_domain):
            point_sets_3d = _draw(
                domain=domain,
                bin_edges=[1.0, 2.5],
                num_pairs_per_bin=num_pairs,
            )
            ## list every offset in the bin directly
            axis_offsets = numpy.arange(-8, 9)
            all_offsets = numpy.stack(
                numpy.meshgrid(
                    axis_offsets,
                    axis_offsets,
                    axis_offsets,
                    indexing="ij",
                ),
            ).reshape(3, -1)
            magnitudes = numpy.linalg.norm(all_offsets * numpy.array(domain.cell_widths)[:, None], axis=0)
            expected_offsets = all_offsets[:, (magnitudes >= 1.0) & (magnitudes <= 2.5)]
            drawn_offsets, num_draws = numpy.unique(
                point_sets_3d.cell_offsets[0],
                axis=1,
                return_counts=True,
            )
            self.assertEqual(
                {tuple(_offset)
                 for _offset in drawn_offsets.T},
                {tuple(_offset)
                 for _offset in expected_offsets.T},
            )
            ## chi^2 has a mean of dof and a standard deviation of sqrt(2 dof)
            expected_draws = num_pairs / expected_offsets.shape[1]
            chi_squared = numpy.sum((num_draws - expected_draws)**2 / expected_draws)
            num_degrees_of_freedom = expected_offsets.shape[1] - 1
            self.assertLess(
                abs(chi_squared - num_degrees_of_freedom),
                5 * numpy.sqrt(2 * num_degrees_of_freedom),
            )

    def test_base_cells_cover_the_grid(
        self,
    ):
        point_sets_3d = _draw(
            domain=self.stretched_domain,
            bin_edges=[1.0, 8.0],
            num_pairs_per_bin=20_000,
        )
        self.assertEqual(numpy.min(point_sets_3d.base_cells, axis=1).tolist(), [0, 0, 0])
        self.assertEqual(numpy.max(point_sets_3d.base_cells, axis=1).tolist(), [15, 31, 7])

    def test_seed_sets_the_pairs(
        self,
    ):
        pairs_a, pairs_b, pairs_c = [
            _draw(
                domain=self.cubic_domain,
                bin_edges=[1.0, 8.0],
                num_pairs_per_bin=100,
                seed=_seed,
            ) for _seed in (1, 1, 2)
        ]
        numpy.testing.assert_array_equal(pairs_a.base_cells, pairs_b.base_cells)
        numpy.testing.assert_array_equal(pairs_a.cell_offsets, pairs_b.cell_offsets)
        self.assertFalse(
            numpy.array_equal(
                pairs_a.cell_offsets,
                pairs_c.cell_offsets,
            ),
        )


class TestDrawPairs_Validation(unittest.TestCase):

    def setUp(
        self,
    ):
        self.domain = _make_domain(
            resolution=(16, 16, 16),
            domain_lengths=(16.0, 16.0, 16.0),
        )

    def test_bin_between_grid_separations_raises(
        self,
    ):
        ## no two cells are between sqrt(2) and sqrt(3) apart
        with self.assertRaisesRegex(ValueError, "no two cells"):
            _draw(
                domain=self.domain,
                bin_edges=[1.0, 1.5, 1.7, 4.0],
                num_pairs_per_bin=10,
            )

    def test_narrow_bin_around_a_grid_separation_is_accepted(
        self,
    ):
        point_sets_3d = _draw(
            domain=self.domain,
            bin_edges=[1.73, 1.74],
            num_pairs_per_bin=10,
        )
        numpy.testing.assert_array_equal(numpy.abs(point_sets_3d.cell_offsets), 1)

    def test_bins_past_half_the_domain_raise(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "half the shortest side"):
            _draw(
                domain=self.domain,
                bin_edges=[1.0, 8.1],
                num_pairs_per_bin=10,
            )

    def test_nonperiodic_domain_raises(
        self,
    ):
        domain = _make_domain(
            resolution=(16, 16, 16),
            domain_lengths=(16.0, 16.0, 16.0),
            is_periodic=False,
        )
        with self.assertRaisesRegex(ValueError, "periodic"):
            _draw(
                domain=domain,
                bin_edges=[1.0, 4.0],
                num_pairs_per_bin=10,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
