## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
import argparse
from pathlib import Path
from typing import Any

## third-party
import numpy
from matplotlib import ticker as mpl_ticker
from numpy.typing import NDArray

## personal (remote)
from huginn import manage_log
from jormi.ww_arrays.uniform_grid.farrays_3d import generate_farrays
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_plots import manage_figure, style_figure
from jormi.ww_types import bounds_types

## local
from loki import kernel_types, separation_bin_types
from loki.uniform_grid import compute_statistics

##
## === INPUT FIELD
##


def generate_varray(
    *,
    num_cells: int,
    seed: int,
) -> NDArray[Any]:
    """Generate a power-law random field whose first component is stronger, so that direction matters."""
    ## jormi draws from the global numpy generator
    numpy.random.seed(seed)
    component_sarrays_3d = [
        generate_farrays.generate_powerlaw_random_3d_sarray(
            resolution=(num_cells, num_cells, num_cells),
            spectrum_exponent=-5.0 / 3.0,
        ) for _ in range(3)
    ]
    component_sarrays_3d[0] = 2.0 * component_sarrays_3d[0]
    varray_3d = numpy.stack(component_sarrays_3d)
    return varray_3d / numpy.std(varray_3d)


def load_varray(
    varray_path: Path,
) -> NDArray[Any]:
    varray_3d = numpy.load(varray_path)
    num_cells = varray_3d.shape[-1]
    if varray_3d.shape != (3, num_cells, num_cells, num_cells):
        raise ValueError(f"`varray_path` must hold an array of shape (3, N, N, N); got {varray_3d.shape}.")
    return varray_3d


def create_vfield_on_unit_box(
    varray_3d: NDArray[Any],
) -> field_models.VectorField_3D:
    num_cells = varray_3d.shape[-1]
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
        varray_3d=varray_3d,
        uniform_grid_domain_3d=domain,
        field_name="field",
        latex_label=r"\vec{f}",
    )


##
## === EXACT REFERENCE
##


def compute_exact_values(
    *,
    varray_3d: NDArray[Any],
    separation_bins: separation_bin_types.SeparationBins,
) -> dict[str, NDArray[Any]]:
    """
    Average each second-order statistic over every pair of cells in each bin.

    With `R_ij(r)` the average of `f_i(x) f_j(x + r)` over every cell, which one FFT gives for all `r`:

        - autocorrelation: `R_ii(r)`
        - total: `2 [R_ii(0) - R_ii(r)]`
        - longitudinal: `2 [R_ij(0) - R_ij(r)] r_i r_j / |r|^2`
        - transverse: half of what the longitudinal part leaves of the total
    """
    num_cells = varray_3d.shape[-1]
    axis_separations = numpy.fft.fftfreq(num_cells)
    component_separations = (
        axis_separations[:, None, None],
        axis_separations[None, :, None],
        axis_separations[None, None, :],
    )
    magnitudes = numpy.sqrt(sum(_separations**2 for _separations in component_separations))
    bin_indices = separation_bins.get_bin_indices(magnitudes.ravel())
    is_in_bin = (bin_indices >= 0) & (bin_indices < separation_bins.num_bins)
    counts = numpy.bincount(
        bin_indices[is_in_bin],
        minlength=separation_bins.num_bins,
    )
    ## the zero separation is in no bin
    magnitudes[0, 0, 0] = 1.0

    def _average_over_bins(
        _sarray_3d: NDArray[Any],
    ) -> NDArray[Any]:
        sums = numpy.bincount(
            bin_indices[is_in_bin],
            weights=_sarray_3d.ravel()[is_in_bin],
            minlength=separation_bins.num_bins,
        )
        return sums / counts

    transformed_components = [
        numpy.fft.rfftn(
            _sarray_3d.astype(numpy.float64),
            norm="forward",
        ) for _sarray_3d in varray_3d
    ]
    autocorrelation_values = numpy.zeros(separation_bins.num_bins)
    total_values = numpy.zeros(separation_bins.num_bins)
    longitudinal_values = numpy.zeros(separation_bins.num_bins)
    for comp_i in range(3):
        for comp_j in range(comp_i, 3):
            correlation = numpy.fft.irfftn(
                numpy.conj(transformed_components[comp_i]) * transformed_components[comp_j],
                s=magnitudes.shape,
                axes=(0, 1, 2),
                norm="forward",
            )
            if comp_i == comp_j:
                autocorrelation_values += _average_over_bins(correlation)
                total_values += 2.0 * _average_over_bins(correlation[0, 0, 0] - correlation)
                num_terms = 1.0
            else:
                ## a bin holds r and -r, and R_ij(-r) = R_ji(r), so ij and ji have the same average
                num_terms = 2.0
            direction_products = component_separations[comp_i] * component_separations[comp_j] / magnitudes**2
            longitudinal_values += num_terms * 2.0 * _average_over_bins(
                (correlation[0, 0, 0] - correlation) * direction_products,
            )
    return {
        "total": total_values,
        "longitudinal": longitudinal_values,
        "transverse": 0.5 * (total_values - longitudinal_values),
        "autocorrelation": autocorrelation_values,
    }


##
## === FFT REFERENCE TEST
##


class TestFFTReference:

    def __init__(
        self,
        *,
        varray_path: Path | None = None,
    ):
        self.varray_path: Path | None = varray_path
        self.num_cells: int = 128
        self.num_bins: int = 12
        self.num_pairs_per_bin: int = 1_000_000
        self.seed: int = 1
        self.max_sigma: float = 4.0
        self.kernels: dict[str, kernel_types.Kernel] = {
            "total": kernel_types.StructureFunction(order=2.0),
            "longitudinal": kernel_types.LongitudinalStructureFunction(
                order=2.0,
                keep_sign=False,
            ),
            "transverse": kernel_types.TransverseStructureFunction(order=2.0),
            "autocorrelation": kernel_types.Autocorrelation(),
        }
        self.colors: dict[str, str] = {
            "total": "black",
            "longitudinal": "red",
            "transverse": "blue",
            "autocorrelation": "green",
        }

    def run(
        self,
    ) -> None:
        if self.varray_path is None:
            varray_3d = generate_varray(
                num_cells=self.num_cells,
                seed=self.seed,
            )
            figure_directory = Path(__file__).parent
        else:
            varray_3d = load_varray(self.varray_path)
            figure_directory = Path.cwd()
        num_cells = varray_3d.shape[-1]
        ## stop short of half the box, where a separation and its periodic image are equally long
        separation_bins = separation_bin_types.create_log_separation_bins(
            min_separation=1.0 / num_cells,
            max_separation=0.49,
            num_bins=self.num_bins,
        )
        binned_statistics = compute_statistics.compute_binned_statistics(
            field_3d=create_vfield_on_unit_box(varray_3d),
            kernels=list(self.kernels.values()),
            separation_bins=separation_bins,
            num_pairs_per_bin=self.num_pairs_per_bin,
            seed=self.seed,
        )
        all_exact_values = compute_exact_values(
            varray_3d=varray_3d,
            separation_bins=separation_bins,
        )
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=3,
            figure_layout=style_figure.FigureLayout(
                figure_width=style_figure.FigureWidth(max_width_cm=30.0),
            ),
        )
        field_panel, value_panel, miss_panel = panel_grid[0]
        field_panel.imshow(
            varray_3d[0, :, :, 0].T,
            origin="lower",
            extent=(0.0, 1.0, 0.0, 1.0),
        )
        field_panel.set_title("input: first component, one slice")
        field_panel.set_xlabel(r"$x_0 / L$")
        field_panel.set_ylabel(r"$x_1 / L$")
        failed: list[str] = []
        for (name, exact_values), binned_statistic in zip(all_exact_values.items(), binned_statistics):
            separations_in_cells = binned_statistic.mean_separations * num_cells
            errors_in_sigma = (binned_statistic.values - exact_values) / binned_statistic.standard_errors
            value_panel.plot(
                separations_in_cells,
                exact_values,
                color=self.colors[name],
                ls="-",
            )
            value_panel.plot(
                separations_in_cells,
                binned_statistic.values,
                color=self.colors[name],
                marker="o",
                ls="",
                label=name,
            )
            miss_panel.plot(
                separations_in_cells,
                errors_in_sigma,
                color=self.colors[name],
                marker="o",
                ls="",
            )
            max_error_in_sigma = float(numpy.max(numpy.abs(errors_in_sigma)))
            if max_error_in_sigma > self.max_sigma:
                failed.append(f"{name}: {max_error_in_sigma:.1f} sigma")
                outcome_status = manage_log.OutcomeStatus.FAILURE
            else:
                outcome_status = manage_log.OutcomeStatus.SUCCESS
            manage_log.log_outcome(
                f"{name}: largest error is {max_error_in_sigma:.1f} sigma",
                status=outcome_status,
            )
        value_panel.set_title("lines: exact; points: sampled")
        value_panel.set_ylabel("second-order statistic")
        value_panel.legend(loc="best")
        for level in (-self.max_sigma, self.max_sigma):
            miss_panel.axhline(
                level,
                color="black",
                ls="--",
            )
        miss_panel.set_title("(sampled - exact) / standard error")
        for panel in (value_panel, miss_panel):
            panel.set_xscale("log")
            panel.xaxis.set_minor_formatter(mpl_ticker.NullFormatter())
            panel.set_xlabel("separation [cells]")
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_directory / "fft_reference.png",
        )
        assert not failed, f"failed: {failed}"
        manage_log.log_outcome(
            "FFT reference: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--varray-path",
        type=Path,
        default=None,
        help="`.npy` file of shape (3, N, N, N) from a periodic cube; without it, a random field is generated",
    )
    args = parser.parse_args()
    ## plain text, so that the figure does not need LaTeX
    style_figure.set_figure_params(
        figure_params=style_figure.FigureParams(latex_params=style_figure.LatexParams(use_tex=False)),
    )
    test = TestFFTReference(varray_path=args.varray_path)
    test.run()

## } V-TEST
