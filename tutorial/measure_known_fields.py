## { SCRIPT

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
## === PARAMETERS TO CHANGE
## the exercises in `two-point-statistics.tex` say which one, and what to expect.
##

NUM_PAIRS_PER_BIN: int = 100_000
SCALAR_BACKGROUND: float = 0.0
VECTOR_WAVE_COMP_INDEX: int = 1

##
## === FIXED SETUP
##

NUM_CELLS: int = 128
WAVENUMBER: float = 2.0 * numpy.pi * 3
CORRELATION_LENGTH: float = 3.0 / NUM_CELLS
SEED: int = 1
FIGURE_PATH: Path = Path(__file__).parent / "figures" / "known-fields.pdf"

##
## === EXACT SOLUTIONS
##


def evaluate_wave_total(
    phases: NDArray[Any],
) -> NDArray[Any]:
    """Average `1 - cos(k r_0)` over every direction of the separation, against `k r`."""
    return 1.0 - numpy.sin(phases) / phases


def evaluate_solenoidal_wave_longitudinal(
    phases: NDArray[Any],
) -> NDArray[Any]:
    """Average `(r_1 / r)^2 (1 - cos(k r_0))` over every direction of the separation, against `k r`."""
    return 1.0 / 3.0 - (numpy.sin(phases) - phases * numpy.cos(phases)) / phases**3


def evaluate_solenoidal_wave_transverse(
    phases: NDArray[Any],
) -> NDArray[Any]:
    """Half of what the longitudinal part leaves of the total."""
    return 0.5 * (evaluate_wave_total(phases) - evaluate_solenoidal_wave_longitudinal(phases))


##
## === FIELDS
##


def create_domain() -> domain_models.UniformGridDomain_3D:
    bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    return domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=(NUM_CELLS, NUM_CELLS, NUM_CELLS),
        domain_bounds=(bounds, bounds, bounds),
    )


def create_scalar_wave(
    domain: domain_models.UniformGridDomain_3D,
) -> field_models.ScalarField_3D:
    """Create `sin(k x_0)` plus a uniform background."""
    wave = numpy.sin(WAVENUMBER * domain.cell_centers[0])
    sarray_3d = numpy.broadcast_to(
        SCALAR_BACKGROUND + wave[:, None, None],
        domain.resolution,
    ).copy()
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=domain,
        field_name="scalar_wave",
        latex_label=r"\varphi",
    )


def create_vector_wave(
    domain: domain_models.UniformGridDomain_3D,
) -> field_models.VectorField_3D:
    """Create `sin(k x_0)` in one component: divergence-free in components 1 and 2, and curl-free in 0."""
    varray_3d = numpy.zeros((3, *domain.resolution))
    varray_3d[VECTOR_WAVE_COMP_INDEX] = numpy.sin(WAVENUMBER * domain.cell_centers[0])[:, None, None]
    return field_models.VectorField_3D.from_3d_varray(
        varray_3d=varray_3d,
        uniform_grid_domain_3d=domain,
        field_name="vector_wave",
        latex_label=r"\boldsymbol{\psi}",
    )


def create_gaussian_field(
    domain: domain_models.UniformGridDomain_3D,
) -> field_models.ScalarField_3D:
    """Create a Gaussian random field with zero mean, unit variance and correlation `exp(-r^2 / (4 l^2))`."""
    random_generator = numpy.random.default_rng(SEED)
    white_noise = random_generator.standard_normal(size=domain.resolution)
    wavenumbers = 2.0 * numpy.pi * numpy.fft.fftfreq(NUM_CELLS, d=1.0 / NUM_CELLS)
    squared_wavenumbers = (
        wavenumbers[:, None, None]**2 + wavenumbers[None, :, None]**2 + wavenumbers[None, None, :]**2
    )
    amplitudes = numpy.exp(-0.5 * squared_wavenumbers * CORRELATION_LENGTH**2)
    sarray_3d = numpy.fft.ifftn(amplitudes * numpy.fft.fftn(white_noise)).real
    sarray_3d -= numpy.mean(sarray_3d)
    sarray_3d /= numpy.std(sarray_3d)
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=domain,
        field_name="gaussian_field",
        latex_label=r"\varphi",
    )


##
## === MEASUREMENTS
##


def measure(
    *,
    field_3d: field_models.ScalarField_3D | field_models.VectorField_3D,
    kernels: list[kernel_types.Kernel],
) -> list[compute_statistics.BinnedStatistic]:
    separation_bins = separation_bin_types.create_log_separation_bins(
        min_separation=1.0 / NUM_CELLS,
        max_separation=0.5,
        num_bins=16,
    )
    return compute_statistics.compute_binned_statistics(
        field_3d=field_3d,
        kernels=kernels,
        separation_bins=separation_bins,
        num_pairs_per_bin=NUM_PAIRS_PER_BIN,
        seed=SEED,
    )


def log_values(
    *,
    title: str,
    names: list[str],
    binned_statistics: list[compute_statistics.BinnedStatistic],
) -> None:
    """Log each statistic, with its standard error, in the smallest, a middle, and the largest bin."""
    items: dict[str, str] = {}
    for name, binned_statistic in zip(names, binned_statistics):
        for bin_index in (0, 10, 15):
            separation = binned_statistic.mean_separations[bin_index]
            value = binned_statistic.values[bin_index]
            standard_error = binned_statistic.standard_errors[bin_index]
            items[f"{name} at r = {separation:.4f}"] = f"{value:.5f} +/- {standard_error:.5f}"
    manage_log.log_note(
        title,
        items=items,
    )


##
## === FIGURE
##


def plot_measured(
    *,
    panel: manage_figure.Panel,
    binned_statistic: compute_statistics.BinnedStatistic,
    color: str,
    label: str,
) -> None:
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


def plot_scalar_wave(
    *,
    panel: manage_figure.Panel,
    binned_statistics: list[compute_statistics.BinnedStatistic],
    separations: NDArray[Any],
) -> None:
    total = evaluate_wave_total(WAVENUMBER * separations)
    panel.plot(separations, total, color="black", ls="-")
    panel.plot(separations, 0.5 * (1.0 - total), color="black", ls="--")
    plot_measured(
        panel=panel,
        binned_statistic=binned_statistics[0],
        color="dodgerblue",
        label=r"$S[\varphi, r, 2]$",
    )
    plot_measured(
        panel=panel,
        binned_statistic=binned_statistics[1],
        color="orangered",
        label=r"$R[\varphi, r]$",
    )
    panel.set_ylabel("scalar wave")
    panel.legend(loc="upper left")


def plot_vector_wave(
    *,
    panel: manage_figure.Panel,
    binned_statistics: list[compute_statistics.BinnedStatistic],
    separations: NDArray[Any],
) -> None:
    phases = WAVENUMBER * separations
    panel.plot(separations, evaluate_wave_total(phases), color="black", ls="-")
    panel.plot(separations, evaluate_solenoidal_wave_longitudinal(phases), color="black", ls="--")
    panel.plot(separations, evaluate_solenoidal_wave_transverse(phases), color="black", ls=":")
    colors = ("dodgerblue", "orangered", "forestgreen")
    labels = (
        r"$S[\boldsymbol{\psi}, r, 2]$",
        r"$S_\mathrm{L}[\boldsymbol{\psi}, r, 2]$",
        r"$S_\mathrm{T}[\boldsymbol{\psi}, r, 2]$",
    )
    for binned_statistic, color, label in zip(binned_statistics, colors, labels):
        plot_measured(
            panel=panel,
            binned_statistic=binned_statistic,
            color=color,
            label=label,
        )
    panel.set_yscale("log")
    panel.set_ylabel("vector wave")
    panel.legend(loc="lower right")


def plot_sampling_noise(
    *,
    panel: manage_figure.Panel,
    binned_statistics: list[compute_statistics.BinnedStatistic],
    separations: NDArray[Any],
) -> None:
    correlation = numpy.exp(-separations**2 / (4.0 * CORRELATION_LENGTH**2))
    error_scale = 1.0 / numpy.sqrt(NUM_PAIRS_PER_BIN)
    panel.plot(
        separations,
        error_scale * 2.0 * numpy.sqrt(2.0) * (1.0 - correlation),
        color="black",
        ls="-",
    )
    panel.plot(
        separations,
        error_scale * 2.0 * numpy.sqrt(1.0 + correlation**2),
        color="black",
        ls="--",
    )
    panel.plot(
        binned_statistics[0].mean_separations,
        binned_statistics[0].standard_errors,
        color="dodgerblue",
        marker="o",
        markersize=4,
        ls="",
        label=r"$S[\varphi, r, 2]$",
    )
    panel.plot(
        binned_statistics[1].mean_separations,
        2.0 * binned_statistics[1].standard_errors,
        color="orangered",
        marker="o",
        markersize=4,
        ls="",
        label=r"$2 (R[\varphi, 0] - R[\varphi, r])$",
    )
    panel.set_yscale("log")
    panel.set_ylabel("standard error")
    panel.legend(loc="lower right")


def save_figure(
    *,
    scalar_wave_statistics: list[compute_statistics.BinnedStatistic],
    vector_wave_statistics: list[compute_statistics.BinnedStatistic],
    gaussian_field_statistics: list[compute_statistics.BinnedStatistic],
) -> None:
    figure, panel_grid = manage_figure.create_figure(
        num_panel_rows=1,
        num_panel_cols=3,
        panel_col_gap_pt=52.0,
        figure_layout=style_figure.FigureLayout(
            figure_width=style_figure.FigureWidth(max_width_cm=22.0),
        ),
    )
    separations = numpy.geomspace(
        start=1.0 / NUM_CELLS,
        stop=0.5,
        num=500,
    )
    plot_scalar_wave(
        panel=panel_grid[0, 0],
        binned_statistics=scalar_wave_statistics,
        separations=separations,
    )
    plot_vector_wave(
        panel=panel_grid[0, 1],
        binned_statistics=vector_wave_statistics,
        separations=separations,
    )
    plot_sampling_noise(
        panel=panel_grid[0, 2],
        binned_statistics=gaussian_field_statistics,
        separations=separations,
    )
    for panel_index, panel_label in enumerate(("(i)", "(ii)", "(iii)")):
        panel = panel_grid[0, panel_index]
        panel.set_xscale("log")
        panel.set_xlabel(r"$r / L$")
        panel.xaxis.set_minor_formatter(mpl_ticker.NullFormatter())
        panel.set_title(panel_label, loc="left")
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=FIGURE_PATH,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    domain = create_domain()
    scalar_kernels: list[kernel_types.Kernel] = [
        kernel_types.StructureFunction(order=2.0),
        kernel_types.Autocorrelation(),
    ]
    vector_kernels: list[kernel_types.Kernel] = [
        kernel_types.StructureFunction(order=2.0),
        kernel_types.LongitudinalStructureFunction(
            order=2.0,
            keep_sign=False,
        ),
        kernel_types.TransverseStructureFunction(order=2.0),
    ]
    scalar_wave_statistics = measure(
        field_3d=create_scalar_wave(domain),
        kernels=scalar_kernels,
    )
    vector_wave_statistics = measure(
        field_3d=create_vector_wave(domain),
        kernels=vector_kernels,
    )
    gaussian_field_statistics = measure(
        field_3d=create_gaussian_field(domain),
        kernels=scalar_kernels,
    )
    log_values(
        title="Scalar wave",
        names=["S[phi, r, 2]", "R[phi, r]"],
        binned_statistics=scalar_wave_statistics,
    )
    log_values(
        title="Vector wave",
        names=["S[psi, r, 2]", "S_L[psi, r, 2]", "S_T[psi, r, 2]"],
        binned_statistics=vector_wave_statistics,
    )
    log_values(
        title="Gaussian field",
        names=["S[phi, r, 2]", "R[phi, r]"],
        binned_statistics=gaussian_field_statistics,
    )
    save_figure(
        scalar_wave_statistics=scalar_wave_statistics,
        vector_wave_statistics=vector_wave_statistics,
        gaussian_field_statistics=gaussian_field_statistics,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    ## plain text, so that the figure does not need LaTeX
    style_figure.set_figure_params(
        figure_params=style_figure.FigureParams(latex_params=style_figure.LatexParams(use_tex=False)),
    )
    main()

## } SCRIPT
