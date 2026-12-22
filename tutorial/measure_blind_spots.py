## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import measure_known_fields  # pyright: ignore[reportImplicitRelativeImport]
import numpy
from matplotlib import ticker as mpl_ticker
from numpy.typing import NDArray

## personal (remote)
from huginn import manage_log
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_plots import manage_figure, style_figure

## local
from loki import kernel_types, separation_bin_types
from loki.uniform_grid import compute_statistics

##
## === PARAMETERS TO CHANGE
## the exercises in `two-point-statistics.tex` say which one, and what to expect.
##

SPECTRUM_EXPONENT: float = -5.0 / 3.0

##
## === FIXED SETUP
##

NUM_CELLS: int = measure_known_fields.NUM_CELLS
NUM_BINS: int = 12
NUM_REALISATIONS: int = 32
FEW_PAIRS_PER_BIN: int = 10_000
MANY_PAIRS_PER_BIN: int = 1_000_000
LOGNORMAL_WIDTH: float = 1.0
ELONGATION: float = 4.0
SEED: int = 1
FIGURE_PATH: Path = Path(__file__).parent / "figures" / "blind-spots.pdf"

##
## === DATA TYPES
##


@dataclass(frozen=True)
class SnapshotScatter:
    """Relative errors on `S[phi, r, 2]` of a random field; every array has shape (num_bins,)."""

    separations: NDArray[Any]
    sampling_errors_few: NDArray[Any]
    sampling_errors_many: NDArray[Any]
    scatter: NDArray[Any]


##
## === FIELDS
##


def compute_squared_wavenumbers(
    *,
    elongation: float,
) -> NDArray[Any]:
    """Compute `(k_0^2 + k_1^2 + (elongation k_2)^2) / (2 pi)^2`; one everywhere at `k = 0`."""
    wavenumbers = numpy.fft.fftfreq(NUM_CELLS, d=1.0 / NUM_CELLS)
    squared_wavenumbers = (
        wavenumbers[:, None, None]**2 + wavenumbers[None, :, None]**2 +
        (elongation * wavenumbers[None, None, :])**2
    )
    squared_wavenumbers[0, 0, 0] = 1.0
    return squared_wavenumbers


def create_gaussian_sarray(
    *,
    seed: int,
    elongation: float = 1.0,
) -> NDArray[Any]:
    """
    Create a Gaussian random field whose spectrum is a power law, with zero mean.

    With `elongation` above one, structures are longer along `x_2` than across it. The amplitude is not rescaled,
    so the variance differs from one seed to the next, as it does between snapshots.
    """
    random_generator = numpy.random.default_rng(seed)
    white_noise = random_generator.standard_normal(size=(NUM_CELLS, NUM_CELLS, NUM_CELLS))
    squared_wavenumbers = compute_squared_wavenumbers(elongation=elongation)
    ## the power per mode is the spectrum over the area of a shell, k^2
    amplitudes = squared_wavenumbers**(0.25 * (SPECTRUM_EXPONENT - 2.0))
    amplitudes[0, 0, 0] = 0.0
    return numpy.fft.ifftn(amplitudes * numpy.fft.fftn(white_noise)).real


def create_lognormal_sarray() -> NDArray[Any]:
    """Create the exponential of a Gaussian random field, less its mean: rare, strong peaks."""
    gaussian_sarray = create_gaussian_sarray(seed=SEED)
    lognormal_sarray = numpy.exp(LOGNORMAL_WIDTH * gaussian_sarray / numpy.std(gaussian_sarray))
    return lognormal_sarray - numpy.mean(lognormal_sarray)


def scramble_phases(
    sarray_3d: NDArray[Any],
) -> NDArray[Any]:
    """Replace the phase of every Fourier mode with a random one, which keeps the spectrum exactly."""
    random_generator = numpy.random.default_rng(SEED + 1)
    noise_modes = numpy.fft.fftn(random_generator.standard_normal(size=sarray_3d.shape))
    return numpy.fft.ifftn(numpy.fft.fftn(sarray_3d) * noise_modes / numpy.abs(noise_modes)).real


def create_field(
    *,
    sarray_3d: NDArray[Any],
    domain: domain_models.UniformGridDomain_3D,
) -> field_models.ScalarField_3D:
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=domain,
        field_name="random_field",
        latex_label=r"\varphi",
    )


##
## === MEASUREMENTS
##


def measure(
    *,
    sarray_3d: NDArray[Any],
    domain: domain_models.UniformGridDomain_3D,
    orders: tuple[float, ...],
    num_pairs_per_bin: int,
) -> list[compute_statistics.BinnedStatistic]:
    separation_bins = separation_bin_types.create_log_separation_bins(
        min_separation=1.0 / NUM_CELLS,
        max_separation=0.5,
        num_bins=NUM_BINS,
    )
    return compute_statistics.compute_binned_statistics(
        field_3d=create_field(
            sarray_3d=sarray_3d,
            domain=domain,
        ),
        kernels=[kernel_types.StructureFunction(order=_order) for _order in orders],
        separation_bins=separation_bins,
        num_pairs_per_bin=num_pairs_per_bin,
        seed=SEED,
        verbose=False,
    )


def measure_snapshot_scatter(
    domain: domain_models.UniformGridDomain_3D,
) -> SnapshotScatter:
    """Compare the error bar on one field with the scatter between fields that share a spectrum."""
    values_per_realisation: list[NDArray[Any]] = []
    for realisation_index in range(NUM_REALISATIONS):
        binned_statistic = measure(
            sarray_3d=create_gaussian_sarray(seed=SEED + realisation_index),
            domain=domain,
            orders=(2.0, ),
            num_pairs_per_bin=measure_known_fields.NUM_PAIRS_PER_BIN,
        )[0]
        values_per_realisation.append(binned_statistic.values)
    values = numpy.stack(values_per_realisation)
    sarray_3d = create_gaussian_sarray(seed=SEED)
    few_pairs, many_pairs = [
        measure(
            sarray_3d=sarray_3d,
            domain=domain,
            orders=(2.0, ),
            num_pairs_per_bin=_num_pairs_per_bin,
        )[0] for _num_pairs_per_bin in (FEW_PAIRS_PER_BIN, MANY_PAIRS_PER_BIN)
    ]
    return SnapshotScatter(
        separations=many_pairs.mean_separations,
        sampling_errors_few=few_pairs.standard_errors / few_pairs.values,
        sampling_errors_many=many_pairs.standard_errors / many_pairs.values,
        scatter=numpy.std(values, axis=0, ddof=1) / numpy.mean(values, axis=0),
    )


def compute_axis_structure_function(
    *,
    sarray_3d: NDArray[Any],
    axis: int,
    cell_offsets: NDArray[Any],
) -> NDArray[Any]:
    """Compute `S[phi, r, 2]` over every pair of cells separated along one axis."""
    return numpy.array(
        [
            numpy.mean((numpy.roll(sarray_3d, -int(_cell_offset), axis=axis) - sarray_3d)**2)
            for _cell_offset in cell_offsets
        ],
    )


##
## === FIGURE
##


def plot_snapshot_scatter(
    *,
    panel: manage_figure.Panel,
    snapshot_scatter: SnapshotScatter,
) -> None:
    separations = snapshot_scatter.separations
    panel.plot(separations, snapshot_scatter.scatter, color="black", ls="-", label="between fields")
    panel.plot(
        separations,
        snapshot_scatter.sampling_errors_few,
        color="orangered",
        marker="o",
        markersize=4,
        ls="",
        label=r"$10^4$ pairs",
    )
    panel.plot(
        separations,
        snapshot_scatter.sampling_errors_many,
        color="dodgerblue",
        marker="o",
        markersize=4,
        ls="",
        label=r"$10^6$ pairs",
    )
    panel.set_yscale("log")
    panel.set_ylim(top=10.0)
    panel.set_ylabel("relative error")
    panel.legend(loc="upper left")


def plot_scrambled_phases(
    *,
    panel: manage_figure.Panel,
    original_statistics: list[compute_statistics.BinnedStatistic],
    scrambled_statistics: list[compute_statistics.BinnedStatistic],
) -> None:
    for binned_statistics, color, label in (
        (original_statistics, "orangered", "original"),
        (scrambled_statistics, "dodgerblue", "scrambled"),
    ):
        panel.plot(
            binned_statistics[0].mean_separations,
            binned_statistics[1].values / binned_statistics[0].values**2,
            color=color,
            marker="o",
            markersize=4,
            ls="",
            label=label,
        )
    panel.axhline(3.0, color="black", ls="-")
    panel.set_yscale("log")
    panel.set_ylim(bottom=1.0, top=1000.0)
    panel.set_ylabel(r"$S[\varphi, r, 4] \,/\, S[\varphi, r, 2]^2$")
    panel.legend(loc="upper right")


def plot_hidden_direction(
    *,
    panel: manage_figure.Panel,
    sarray_3d: NDArray[Any],
    binned_statistic: compute_statistics.BinnedStatistic,
) -> None:
    cell_offsets = numpy.arange(1, NUM_CELLS // 2 + 1)
    for axis, line_style, label in ((0, "-", "across"), (2, "--", "along")):
        panel.plot(
            cell_offsets / NUM_CELLS,
            compute_axis_structure_function(
                sarray_3d=sarray_3d,
                axis=axis,
                cell_offsets=cell_offsets,
            ),
            color="black",
            ls=line_style,
            label=label,
        )
    measure_known_fields.plot_measured(
        panel=panel,
        binned_statistic=binned_statistic,
        color="dodgerblue",
        label="loki",
    )
    panel.set_yscale("log")
    panel.set_ylabel(r"$S[\varphi, r, 2]$")
    panel.legend(loc="lower right")


##
## === PROGRAM MAIN
##


def main() -> None:
    domain = measure_known_fields.create_domain()
    snapshot_scatter = measure_snapshot_scatter(domain)
    lognormal_sarray = create_lognormal_sarray()
    original_statistics, scrambled_statistics = [
        measure(
            sarray_3d=_sarray_3d,
            domain=domain,
            orders=(2.0, 4.0),
            num_pairs_per_bin=MANY_PAIRS_PER_BIN,
        ) for _sarray_3d in (lognormal_sarray, scramble_phases(lognormal_sarray))
    ]
    elongated_sarray = create_gaussian_sarray(
        seed=SEED,
        elongation=ELONGATION,
    )
    elongated_sarray /= numpy.std(elongated_sarray)
    elongated_statistic = measure(
        sarray_3d=elongated_sarray,
        domain=domain,
        orders=(2.0, ),
        num_pairs_per_bin=measure_known_fields.NUM_PAIRS_PER_BIN,
    )[0]
    items: dict[str, str] = {}
    for bin_index in range(NUM_BINS):
        items[f"r = {snapshot_scatter.separations[bin_index]:.4f}"] = (
            f"errors: 10^4 pairs {snapshot_scatter.sampling_errors_few[bin_index]:.4f},"
            f" 10^6 pairs {snapshot_scatter.sampling_errors_many[bin_index]:.4f},"
            f" between fields {snapshot_scatter.scatter[bin_index]:.4f};"
            f" S[phi, r, 2] original / scrambled"
            f" {original_statistics[0].values[bin_index] / scrambled_statistics[0].values[bin_index]:.4f};"
            f" S[phi, r, 4] / S[phi, r, 2]^2 original"
            f" {original_statistics[1].values[bin_index] / original_statistics[0].values[bin_index]**2:.2f},"
            f" scrambled"
            f" {scrambled_statistics[1].values[bin_index] / scrambled_statistics[0].values[bin_index]**2:.2f}"
        )
    manage_log.log_note(
        "Blind spots",
        items=items,
    )
    figure, panel_grid = manage_figure.create_figure(
        num_panel_rows=1,
        num_panel_cols=3,
        panel_col_gap_pt=52.0,
        figure_layout=style_figure.FigureLayout(
            figure_width=style_figure.FigureWidth(max_width_cm=22.0),
        ),
    )
    plot_snapshot_scatter(
        panel=panel_grid[0, 0],
        snapshot_scatter=snapshot_scatter,
    )
    plot_scrambled_phases(
        panel=panel_grid[0, 1],
        original_statistics=original_statistics,
        scrambled_statistics=scrambled_statistics,
    )
    plot_hidden_direction(
        panel=panel_grid[0, 2],
        sarray_3d=elongated_sarray,
        binned_statistic=elongated_statistic,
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
## === ENTRY POINT
##

if __name__ == "__main__":
    ## plain text, so that the figure does not need LaTeX
    style_figure.set_figure_params(
        figure_params=style_figure.FigureParams(latex_params=style_figure.LatexParams(use_tex=False)),
    )
    main()

## } SCRIPT
