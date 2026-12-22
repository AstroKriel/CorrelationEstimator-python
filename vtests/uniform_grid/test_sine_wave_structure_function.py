## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path
from typing import Any

## third-party
import numpy
from matplotlib import ticker as mpl_ticker
from numpy.typing import NDArray

## personal (remote)
from huginn import manage_log
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_plots import manage_figure, style_figure
from jormi.ww_types import bounds_types

## local
from loki import kernel_types, separation_bin_types
from loki.uniform_grid import compute_statistics

##
## === HELPER FUNCTIONS
##


def create_sine_wave(
    *,
    num_cells: int,
    wavenumber: float,
) -> field_models.ScalarField_3D:
    """Create `sin(k x_0)` on a unit box."""
    bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    domain = domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=(num_cells, num_cells, num_cells),
        domain_bounds=(bounds, bounds, bounds),
    )
    x0_centers = domain.cell_centers[0]
    sarray_3d = numpy.broadcast_to(
        numpy.sin(wavenumber * x0_centers)[:, None, None],
        domain.resolution,
    ).copy()
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=domain,
        field_name="sine_wave",
        latex_label=r"\sin(k x_0)",
    )


def evaluate_isotropic_solution(
    *,
    separations: NDArray[Any],
    wavenumber: float,
) -> NDArray[Any]:
    """`1 - cos(k r_0)` averaged over every direction of `r_i`."""
    return 1.0 - numpy.sin(wavenumber * separations) / (wavenumber * separations)


def compute_exact_values(
    *,
    separation_bins: separation_bin_types.SeparationBins,
    num_cells: int,
    wavenumber: float,
) -> NDArray[Any]:
    """Average `1 - cos(k r_0)` over every separation in each bin that exists on the grid."""
    axis_separations = numpy.arange(-num_cells // 2, num_cells // 2 + 1) / num_cells
    x0_separations, x1_separations, x2_separations = numpy.meshgrid(
        axis_separations,
        axis_separations,
        axis_separations,
        indexing="ij",
    )
    magnitudes = numpy.sqrt(x0_separations**2 + x1_separations**2 + x2_separations**2)
    values = 1.0 - numpy.cos(wavenumber * x0_separations)
    exact_values: list[float] = []
    for bin_index in range(separation_bins.num_bins):
        is_in_bin = separation_bins.get_bin_indices(magnitudes) == bin_index
        exact_values.append(float(numpy.mean(values[is_in_bin])))
    return numpy.array(exact_values)


##
## === SINE WAVE TEST
##


class TestSineWaveStructureFunction:

    def __init__(
        self,
    ):
        self.num_cells: int = 64
        self.num_waves: int = 3
        self.num_bins: int = 10
        self.num_pairs_to_test: list[int] = [100, 1_000, 10_000, 100_000, 1_000_000]
        self.seed: int = 1
        self.max_sigma: float = 4.0

    def run(
        self,
    ) -> None:
        wavenumber = 2.0 * numpy.pi * self.num_waves
        sfield_3d = create_sine_wave(
            num_cells=self.num_cells,
            wavenumber=wavenumber,
        )
        separation_bins = separation_bin_types.create_log_separation_bins(
            min_separation=1.0 / self.num_cells,
            max_separation=0.5,
            num_bins=self.num_bins,
        )
        exact_values = compute_exact_values(
            separation_bins=separation_bins,
            num_cells=self.num_cells,
            wavenumber=wavenumber,
        )
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=2,
            panel_col_gap_pt=60.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=style_figure.FigureWidth(max_width_cm=20.0),
            ),
        )
        failed: list[str] = []
        rms_errors: list[float] = []
        rms_standard_errors: list[float] = []
        binned_statistic = None
        for num_pairs in self.num_pairs_to_test:
            binned_statistic = compute_statistics.compute_binned_statistic(
                field_3d=sfield_3d,
                kernel=kernel_types.StructureFunction(order=2.0),
                separation_bins=separation_bins,
                num_pairs_per_bin=num_pairs,
                seed=self.seed,
            )
            errors = binned_statistic.values - exact_values
            max_error_in_sigma = float(numpy.max(numpy.abs(errors) / binned_statistic.standard_errors))
            if max_error_in_sigma > self.max_sigma:
                failed.append(f"{num_pairs} pairs: {max_error_in_sigma:.1f} sigma")
                outcome_status = manage_log.OutcomeStatus.FAILURE
            else:
                outcome_status = manage_log.OutcomeStatus.SUCCESS
            rms_errors.append(float(numpy.sqrt(numpy.mean(errors**2))))
            rms_standard_errors.append(
                float(numpy.sqrt(numpy.mean(binned_statistic.standard_errors**2))),
            )
            manage_log.log_outcome(
                f"{num_pairs} pairs per bin: largest error is {max_error_in_sigma:.1f} sigma",
                status=outcome_status,
            )
        assert binned_statistic is not None
        self._plot_structure_function(
            panel=panel_grid[0, 0],
            binned_statistic=binned_statistic,
            exact_values=exact_values,
            wavenumber=wavenumber,
        )
        self._plot_convergence(
            panel=panel_grid[0, 1],
            rms_errors=rms_errors,
            rms_standard_errors=rms_standard_errors,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=Path(__file__).parent / "sine_wave_structure_function.png",
        )
        assert not failed, f"failed: {failed}"
        manage_log.log_outcome(
            "Sine wave structure function: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _plot_structure_function(
        self,
        *,
        panel: manage_figure.Panel,
        binned_statistic: compute_statistics.BinnedStatistic,
        exact_values: NDArray[Any],
        wavenumber: float,
    ) -> None:
        separations = numpy.geomspace(
            start=1.0 / self.num_cells,
            stop=0.5,
            num=500,
        )
        panel.plot(
            separations,
            evaluate_isotropic_solution(
                separations=separations,
                wavenumber=wavenumber,
            ),
            color="black",
            ls="-",
            label=r"$1 - \sin(kr) / (kr)$",
        )
        panel.plot(
            binned_statistic.mean_separations,
            exact_values,
            color="black",
            marker="s",
            markersize=9,
            markerfacecolor="none",
            ls="",
            label="every pair in the bin",
        )
        panel.errorbar(
            binned_statistic.mean_separations,
            binned_statistic.values,
            yerr=binned_statistic.standard_errors,
            color="red",
            marker="o",
            markersize=4,
            ls="",
            label="sampled pairs",
        )
        panel.set_xscale("log")
        panel.set_yscale("log")
        panel.set_xlim(0.009, 0.7)
        panel.set_xlabel(r"$r / L$")
        panel.set_ylabel(r"$S_2(r)$")
        ## the range spans under two decades, where the default minor labels overlap
        panel.xaxis.set_minor_formatter(mpl_ticker.NullFormatter())
        panel.legend(loc="lower right")

    def _plot_convergence(
        self,
        *,
        panel: manage_figure.Panel,
        rms_errors: list[float],
        rms_standard_errors: list[float],
    ) -> None:
        panel.plot(
            self.num_pairs_to_test,
            rms_errors,
            color="red",
            marker="o",
            ls="",
            label="measured error",
        )
        panel.plot(
            self.num_pairs_to_test,
            rms_standard_errors,
            color="black",
            ls="--",
            label="reported standard error",
        )
        panel.set_xscale("log")
        panel.set_yscale("log")
        panel.set_xlabel("pairs per bin")
        panel.set_ylabel("rms error over bins")
        panel.legend(loc="upper right")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    ## plain text, so that the figure does not need LaTeX
    style_figure.set_figure_params(
        figure_params=style_figure.FigureParams(latex_params=style_figure.LatexParams(use_tex=False)),
    )
    test = TestSineWaveStructureFunction()
    test.run()

## } V-TEST
