## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Callable
from dataclasses import dataclass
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
## === DATA TYPES
##


@dataclass(frozen=True)
class Wave:
    """
    A wave `sin(k x_0)` in one component of a vector field.

    Fields
    ---
    - `evaluate_longitudinal_solution_fn`:
        Exact second-order longitudinal structure function, averaged over every direction, against `k |r|`.
    """

    name: str
    comp_index: int
    evaluate_longitudinal_solution_fn: Callable[[NDArray[Any]], NDArray[Any]]


##
## === EXACT SOLUTIONS
##


def evaluate_total_solution(
    phases: NDArray[Any],
) -> NDArray[Any]:
    """Average `1 - cos(k r_0)` over every direction; the same for both waves."""
    return 1.0 - numpy.sin(phases) / phases


def evaluate_transverse_wave_solution(
    phases: NDArray[Any],
) -> NDArray[Any]:
    """Average `(r_1 / |r|)^2 (1 - cos(k r_0))` over every direction."""
    return 1.0 / 3.0 - (numpy.sin(phases) - phases * numpy.cos(phases)) / phases**3


def evaluate_compressive_wave_solution(
    phases: NDArray[Any],
) -> NDArray[Any]:
    """Average `(r_0 / |r|)^2 (1 - cos(k r_0))` over every direction."""
    return evaluate_total_solution(phases) - 2.0 * evaluate_transverse_wave_solution(phases)


##
## === HELPER FUNCTIONS
##


def create_wave_vfield(
    *,
    num_cells: int,
    wavenumber: float,
    comp_index: int,
) -> field_models.VectorField_3D:
    bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    domain = domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=(num_cells, num_cells, num_cells),
        domain_bounds=(bounds, bounds, bounds),
    )
    varray_3d = numpy.zeros((3, *domain.resolution))
    varray_3d[comp_index] = numpy.sin(wavenumber * domain.cell_centers[0])[:, None, None]
    return field_models.VectorField_3D.from_3d_varray(
        varray_3d=varray_3d,
        uniform_grid_domain_3d=domain,
        field_name="wave",
        latex_label=r"\vec{v}",
    )


def compute_exact_values(
    *,
    separation_bins: separation_bin_types.SeparationBins,
    num_cells: int,
    wavenumber: float,
    comp_index: int,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Average the total and the longitudinal kernel over every separation in each bin that exists on the grid."""
    axis_separations = numpy.arange(-num_cells // 2, num_cells // 2 + 1) / num_cells
    separations = numpy.stack(
        numpy.meshgrid(
            axis_separations,
            axis_separations,
            axis_separations,
            indexing="ij",
        ),
    ).reshape(3, -1)
    magnitudes = numpy.sqrt(
        numpy.sum(
            separations**2,
            axis=0,
        ),
    )
    bin_indices = separation_bins.get_bin_indices(magnitudes)
    total_values = 1.0 - numpy.cos(wavenumber * separations[0])
    exact_total_values: list[float] = []
    exact_longitudinal_values: list[float] = []
    for bin_index in range(separation_bins.num_bins):
        is_in_bin = bin_indices == bin_index
        direction_cosines = separations[comp_index, is_in_bin] / magnitudes[is_in_bin]
        exact_total_values.append(float(numpy.mean(total_values[is_in_bin])))
        exact_longitudinal_values.append(float(numpy.mean(direction_cosines**2 * total_values[is_in_bin])))
    return numpy.array(exact_total_values), numpy.array(exact_longitudinal_values)


def compute_max_error_in_sigma(
    *,
    binned_statistic: compute_statistics.BinnedStatistic,
    exact_values: NDArray[Any],
) -> float:
    errors = binned_statistic.values - exact_values
    return float(numpy.max(numpy.abs(errors) / binned_statistic.standard_errors))


def plot_structure_function(
    *,
    panel: manage_figure.Panel,
    binned_statistic: compute_statistics.BinnedStatistic,
    exact_values: NDArray[Any],
    evaluate_solution_fn: Callable[[NDArray[Any]], NDArray[Any]],
    wavenumber: float,
    color: str,
    label: str,
) -> None:
    separations = numpy.geomspace(
        start=binned_statistic.separation_bins.bin_edges[0],
        stop=binned_statistic.separation_bins.bin_edges[-1],
        num=500,
    )
    panel.plot(
        separations,
        evaluate_solution_fn(wavenumber * separations),
        color=color,
        ls="-",
    )
    ## near the grid scale, few directions exist, so the exact average on the grid leaves the curve
    panel.plot(
        binned_statistic.mean_separations,
        exact_values,
        color=color,
        marker="s",
        markersize=9,
        markerfacecolor="none",
        ls="",
    )
    panel.errorbar(
        binned_statistic.mean_separations,
        binned_statistic.values,
        yerr=binned_statistic.standard_errors,
        color=color,
        marker="o",
        markersize=4,
        ls="",
        label=label,
    )


##
## === VECTOR WAVE TEST
##


class TestVectorWaveStructureFunctions:

    def __init__(
        self,
    ):
        self.num_cells: int = 64
        self.num_waves: int = 3
        self.num_bins: int = 10
        self.num_pairs_per_bin: int = 200_000
        self.seed: int = 1
        self.max_sigma: float = 4.0
        self.waves: list[Wave] = [
            Wave(
                name="transverse wave",
                comp_index=1,
                evaluate_longitudinal_solution_fn=evaluate_transverse_wave_solution,
            ),
            Wave(
                name="compressive wave",
                comp_index=0,
                evaluate_longitudinal_solution_fn=evaluate_compressive_wave_solution,
            ),
        ]

    def run(
        self,
    ) -> None:
        wavenumber = 2.0 * numpy.pi * self.num_waves
        separation_bins = separation_bin_types.create_log_separation_bins(
            min_separation=1.0 / self.num_cells,
            max_separation=0.5,
            num_bins=self.num_bins,
        )
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=2,
            share_y_axis=True,
            figure_layout=style_figure.FigureLayout(
                figure_width=style_figure.FigureWidth(max_width_cm=20.0),
            ),
        )
        failed: list[str] = []
        for wave_index, wave in enumerate(self.waves):
            vfield_3d = create_wave_vfield(
                num_cells=self.num_cells,
                wavenumber=wavenumber,
                comp_index=wave.comp_index,
            )
            exact_total_values, exact_longitudinal_values = compute_exact_values(
                separation_bins=separation_bins,
                num_cells=self.num_cells,
                wavenumber=wavenumber,
                comp_index=wave.comp_index,
            )
            total_binned_statistic = self._compute_binned_statistic(
                vfield_3d=vfield_3d,
                kernel=kernel_types.StructureFunction(order=2.0),
                separation_bins=separation_bins,
            )
            longitudinal_binned_statistic = self._compute_binned_statistic(
                vfield_3d=vfield_3d,
                kernel=kernel_types.LongitudinalStructureFunction(
                    order=2.0,
                    keep_sign=False,
                ),
                separation_bins=separation_bins,
            )
            panel = panel_grid[0, wave_index]
            plot_structure_function(
                panel=panel,
                binned_statistic=total_binned_statistic,
                exact_values=exact_total_values,
                evaluate_solution_fn=evaluate_total_solution,
                wavenumber=wavenumber,
                color="black",
                label="total",
            )
            plot_structure_function(
                panel=panel,
                binned_statistic=longitudinal_binned_statistic,
                exact_values=exact_longitudinal_values,
                evaluate_solution_fn=wave.evaluate_longitudinal_solution_fn,
                wavenumber=wavenumber,
                color="red",
                label="longitudinal",
            )
            transverse_binned_statistic = self._compute_binned_statistic(
                vfield_3d=vfield_3d,
                kernel=kernel_types.TransverseStructureFunction(order=2.0),
                separation_bins=separation_bins,
            )
            ## total = longitudinal + 2 transverse, on the grid and in the solution
            exact_transverse_values = 0.5 * (exact_total_values - exact_longitudinal_values)
            plot_structure_function(
                panel=panel,
                binned_statistic=transverse_binned_statistic,
                exact_values=exact_transverse_values,
                evaluate_solution_fn=lambda _phases: 0.5 *
                (evaluate_total_solution(_phases) - wave.evaluate_longitudinal_solution_fn(_phases)),
                wavenumber=wavenumber,
                color="blue",
                label="transverse",
            )
            panel.set_title(wave.name)
            for kernel_name, binned_statistic, exact_values in (
                ("total", total_binned_statistic, exact_total_values),
                ("longitudinal", longitudinal_binned_statistic, exact_longitudinal_values),
                ("transverse", transverse_binned_statistic, exact_transverse_values),
            ):
                max_error_in_sigma = compute_max_error_in_sigma(
                    binned_statistic=binned_statistic,
                    exact_values=exact_values,
                )
                if max_error_in_sigma > self.max_sigma:
                    failed.append(f"{wave.name}, {kernel_name}: {max_error_in_sigma:.1f} sigma")
                    outcome_status = manage_log.OutcomeStatus.FAILURE
                else:
                    outcome_status = manage_log.OutcomeStatus.SUCCESS
                manage_log.log_outcome(
                    f"{wave.name}, {kernel_name}: largest error is {max_error_in_sigma:.1f} sigma",
                    status=outcome_status,
                )
        for panel in panel_grid[0]:
            panel.set_xscale("log")
            panel.set_yscale("log")
            panel.set_xlim(0.009, 0.7)
            ## the range spans under two decades, where the default minor labels overlap
            panel.xaxis.set_minor_formatter(mpl_ticker.NullFormatter())
            panel.set_xlabel(r"$r / L$")
        panel_grid[0, 0].set_ylabel(r"$S_2(r)$")
        panel_grid[0, 0].legend(loc="lower right")
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=Path(__file__).parent / "vector_wave_structure_functions.png",
        )
        assert not failed, f"failed: {failed}"
        manage_log.log_outcome(
            "Vector wave structure functions: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _compute_binned_statistic(
        self,
        *,
        vfield_3d: field_models.VectorField_3D,
        kernel: kernel_types.Kernel,
        separation_bins: separation_bin_types.SeparationBins,
    ) -> compute_statistics.BinnedStatistic:
        return compute_statistics.compute_binned_statistic(
            field_3d=vfield_3d,
            kernel=kernel,
            separation_bins=separation_bins,
            num_pairs_per_bin=self.num_pairs_per_bin,
            seed=self.seed,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    ## plain text, so that the figure does not need LaTeX
    style_figure.set_figure_params(
        figure_params=style_figure.FigureParams(latex_params=style_figure.LatexParams(use_tex=False)),
    )
    test = TestVectorWaveStructureFunctions()
    test.run()

## } V-TEST
