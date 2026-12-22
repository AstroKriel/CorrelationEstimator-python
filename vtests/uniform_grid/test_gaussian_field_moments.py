## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
from pathlib import Path

## third-party
import numpy
from matplotlib import ticker as mpl_ticker

## personal (remote)
from huginn import manage_log
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_plots import manage_figure, style_figure
from jormi.ww_types import bounds_types

## local
from loki import kernel_types, separation_bin_types
from loki.uniform_grid import compute_statistics

##
## === EXACT SOLUTIONS
##

## every cell is an independent draw of unit variance, so a difference has a variance of 2 at every separation
DIFFERENCE_VARIANCE = 2.0


def compute_component_moment(
    order: float,
) -> float:
    """Compute the average of `|df|^order` for one component."""
    normalised_moment = 2.0**(0.5 * order) * math.gamma(0.5 * (order + 1.0)) / math.gamma(0.5)
    return normalised_moment * DIFFERENCE_VARIANCE**(0.5 * order)


def compute_magnitude_moment(
    order: float,
) -> float:
    """Compute the average of `|df_i|^order` for the magnitude of three independent components."""
    normalised_moment = 2.0**(0.5 * order) * math.gamma(0.5 * (order + 3.0)) / math.gamma(1.5)
    return normalised_moment * DIFFERENCE_VARIANCE**(0.5 * order)


##
## === HELPER FUNCTIONS
##


def create_gaussian_vfield(
    *,
    num_cells: int,
    seed: int,
) -> field_models.VectorField_3D:
    unit_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    domain = domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=(num_cells, num_cells, num_cells),
        domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
    )
    return field_models.VectorField_3D.from_3d_varray(
        varray_3d=numpy.random.default_rng(seed).normal(size=(3, *domain.resolution)),
        uniform_grid_domain_3d=domain,
        field_name="noise",
        latex_label=r"\vec{f}",
    )


def create_kernels(
    order: float,
) -> dict[str, kernel_types.Kernel]:
    return {
        "total": kernel_types.StructureFunction(order=order),
        "longitudinal": kernel_types.LongitudinalStructureFunction(
            order=order,
            keep_sign=False,
        ),
        "transverse": kernel_types.TransverseStructureFunction(order=order),
    }


##
## === GAUSSIAN FIELD TEST
##


class TestGaussianFieldMoments:

    def __init__(
        self,
    ):
        self.num_cells: int = 128
        self.num_bins: int = 10
        self.num_pairs_per_bin: int = 200_000
        self.seed: int = 1
        self.max_sigma: float = 4.0
        self.colors_by_order: dict[float, str] = {
            1.0: "black",
            2.5: "blue",
            4.0: "green",
            6.0: "red",
        }

    def run(
        self,
    ) -> None:
        vfield_3d = create_gaussian_vfield(
            num_cells=self.num_cells,
            seed=self.seed,
        )
        separation_bins = separation_bin_types.create_log_separation_bins(
            min_separation=1.0 / self.num_cells,
            max_separation=0.49,
            num_bins=self.num_bins,
        )
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=3,
            share_y_axis=True,
            figure_layout=style_figure.FigureLayout(
                figure_width=style_figure.FigureWidth(max_width_cm=30.0),
            ),
        )
        failed: list[str] = []
        for order, color in self.colors_by_order.items():
            kernels = create_kernels(order)
            exact_values = {
                "total": compute_magnitude_moment(order),
                "longitudinal": compute_component_moment(order),
                "transverse": compute_component_moment(order),
            }
            binned_statistics = compute_statistics.compute_binned_statistics(
                field_3d=vfield_3d,
                kernels=list(kernels.values()),
                separation_bins=separation_bins,
                num_pairs_per_bin=self.num_pairs_per_bin,
                seed=self.seed,
            )
            for panel, name, binned_statistic in zip(panel_grid[0], kernels, binned_statistics):
                self._plot_ratios(
                    panel=panel,
                    binned_statistic=binned_statistic,
                    exact_value=exact_values[name],
                    color=color,
                    label=f"order {order:g}",
                )
                errors_in_sigma = (
                    binned_statistic.values - exact_values[name]
                ) / binned_statistic.standard_errors
                max_error_in_sigma = float(numpy.max(numpy.abs(errors_in_sigma)))
                if max_error_in_sigma > self.max_sigma:
                    failed.append(f"{name}, order {order:g}: {max_error_in_sigma:.1f} sigma")
                    outcome_status = manage_log.OutcomeStatus.FAILURE
                else:
                    outcome_status = manage_log.OutcomeStatus.SUCCESS
                manage_log.log_outcome(
                    f"{name}, order {order:g}: largest error is {max_error_in_sigma:.1f} sigma",
                    status=outcome_status,
                )
        for panel, name in zip(panel_grid[0], create_kernels(1.0)):
            panel.axhline(
                1.0,
                color="black",
                ls="--",
            )
            panel.set_xscale("log")
            panel.xaxis.set_minor_formatter(mpl_ticker.NullFormatter())
            panel.set_xlabel("separation [cells]")
            panel.set_title(name)
        panel_grid[0, 0].set_ylabel("sampled / exact")
        panel_grid[0, 0].legend(loc="best")
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=Path(__file__).parent / "gaussian_field_moments.png",
        )
        assert not failed, f"failed: {failed}"
        manage_log.log_outcome(
            "Gaussian field moments: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _plot_ratios(
        self,
        *,
        panel: manage_figure.Panel,
        binned_statistic: compute_statistics.BinnedStatistic,
        exact_value: float,
        color: str,
        label: str,
    ) -> None:
        panel.errorbar(
            binned_statistic.mean_separations * self.num_cells,
            binned_statistic.values / exact_value,
            yerr=binned_statistic.standard_errors / exact_value,
            color=color,
            marker="o",
            ls="",
            label=label,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    ## plain text, so that the figure does not need LaTeX
    style_figure.set_figure_params(
        figure_params=style_figure.FigureParams(latex_params=style_figure.LatexParams(use_tex=False)),
    )
    test = TestGaussianFieldMoments()
    test.run()

## } V-TEST
