"""
Performance overview of the prompt evaluations: precision (y) against recall (x), one marker per evaluation.

Reads the *_summary.csv of each run folder in evaluation/ (written by run_prompt_evaluation.py).
Folders without a summary (a run that did not finish) are skipped with a warning.

Each evaluation gets its own colour. Colours follow the categorical palette in its fixed order, and the
order is by folder name, so adding a run does not repaint the others. The marker shows the balancing
strategy (DER, DEC, SI, ...), and a seed prompt has a diamond. Iso-F1 (dashed) and iso-F2 (dotted) lines
show the level sets.

The legend lists the evaluations sorted by name (numbers compared as numbers, so cand3 comes before cand13).
Each entry is two lines: the name, then the timestamp. A candidate's name is its balancing key and train
set size, e.g. DER1000 for drop_excludes_random with 1000 docs, then the candidate, and the timestamp is the
extraction experiment's (DER1000_cand5 / 2026-12-08_10-12-05). A seed prompt has no extraction experiment,
so its name is the seed and its timestamp is the evaluation's (seed_prompt_human / 20261208_124109).

The figure (performance_overview.png) and the plotted values (performance_overview.csv) are written
directly into evaluation/. By default they overwrite the previous ones. --new appends a timestamp to the
file names instead, and --name <text> appends that text instead of a timestamp.

Run from the repo root:

    uv run --extra deet python ic1/deet/projects/inout_automated/evaluation/plot.py
    uv run --extra deet python ic1/deet/projects/inout_automated/evaluation/plot.py --new
    uv run --extra deet python ic1/deet/projects/inout_automated/evaluation/plot.py --name seed_comparison
    uv run --extra deet python ic1/deet/projects/inout_automated/evaluation/plot.py --folders prompt_eval_20261208_124109_seed_prompt_human
"""

import csv
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import typer
from matplotlib.figure import Figure

PROJECT_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_DIR / 'evaluation'
FIGURE_NAME = 'performance_overview'
RUN_FOLDER = re.compile(r'^prompt_eval_(\d{8}_\d{6})_(.+)$')
# Experiment run folder in data-extraction-experiments/, e.g. 2026-12-08_10-12-05_drop_excludes_random_1000docs
EXPERIMENT_RUN = re.compile(r'^(?P<timestamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})_(?P<strategy>.+)_(?P<docs>\d+)docs$')
# Categorical slots of the reference palette (palette.md), light surface, in their fixed order.
SERIES_COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
# Marker by balancing key (see _legend_parts); '' is a seed prompt, which has no experiment run.
STRATEGY_MARKERS = {'': 'D', 'DER': 'o', 'DEC': 's', 'SI': '^', 'N': 'P'}  # N: none (no balancing)
UNKNOWN_STRATEGY_MARKER = 'X'  # a balancing strategy not listed above: add it to STRATEGY_MARKERS
SURFACE = '#ffffff'
INK = '#191919'
INK_SECONDARY = '#666666'
GRID = '#e7e7e7'
BASELINE = '#c2c2c2'

app = typer.Typer(help=__doc__, add_completion=False)


@dataclass(frozen=True)
class Result:
    """The key figures of one evaluation, read from its summary csv. NaN where the csv has no value."""

    folder: str
    timestamp: str
    label: str  # folder name after the timestamp
    balancing: str  # balancing key of the experiment run, e.g. DER; '' if the prompt is not from a run
    train_docs: str  # train set size of the experiment run, e.g. 1000; '' if none
    run_timestamp: str  # timestamp of the experiment run, e.g. 2026-12-08_10-12-05; '' if none
    stage: str
    documents: str
    precision: float
    recall: float
    f1: float
    f2: float


def _float(value: str | None) -> float:
    """A figure as a float; blank or unreadable gives NaN."""
    try:
        return float(value) if value else float('nan')
    except ValueError:
        return float('nan')


def experiment_run(experiment_run_folder: str) -> tuple[str, str, str]:
    """
    Balancing key, train set size and timestamp of an experiment run, read from its folder name.

    ``2026-12-08_10-12-05_drop_excludes_random_1000docs`` gives ``('DER', '1000', '2026-12-08_10-12-05')``:
    the capital letters of each word of the strategy, the number of train documents, and the timestamp.
    ``('', '', '')`` if the name is not an experiment run folder.
    """
    match = EXPERIMENT_RUN.match(experiment_run_folder)
    if not match:
        return '', '', ''
    key = ''.join(word[0] for word in match.group('strategy').split('_') if word).upper()
    return key, match.group('docs'), match.group('timestamp')


def all_run_folders() -> list[Path]:
    """Every evaluation run folder in evaluation/, sorted by name (the timestamp leads)."""
    if not EVALUATION_DIR.is_dir():
        return []
    return sorted(p for p in EVALUATION_DIR.iterdir() if p.is_dir() and RUN_FOLDER.match(p.name))


def resolve_folders(names: Sequence[str]) -> list[Path]:
    """Folder names are looked up in evaluation/; a full path is used as it is."""
    folders: list[Path] = []
    for name in names:
        path = Path(name)
        if not path.is_absolute():
            path = EVALUATION_DIR / name
        if not path.is_dir():
            msg = f'No evaluation folder {name!r} (looked in {EVALUATION_DIR}).'
            raise ValueError(msg)
        folders.append(path)
    return folders


def read_result(folder: Path) -> Result | None:
    """Read the figures from the folder's summary csv. None if the run has no summary yet."""
    summaries = sorted(folder.glob('*_summary.csv'))
    if not summaries:
        return None
    with summaries[0].open(encoding='utf-8', newline='') as f:
        figures = {row['figure']: row['value'] for row in csv.DictReader(f)}
    match = RUN_FOLDER.match(folder.name)
    timestamp, label = (match.group(1), match.group(2)) if match else ('', folder.name)
    # The prompt source names the experiment run first (e.g. "<run folder> candidate 8"); a seed yaml names no run.
    balancing, train_docs, run_timestamp = experiment_run(figures.get('prompt source', '').split(' ')[0])
    return Result(
        folder=folder.name,
        timestamp=timestamp,
        label=label,
        balancing=balancing,
        train_docs=train_docs,
        run_timestamp=run_timestamp,
        stage=figures.get('evaluation stage', ''),
        documents=figures.get('documents', ''),
        precision=_float(figures.get('precision')),
        recall=_float(figures.get('recall')),
        f1=_float(figures.get('F1')),
        f2=_float(figures.get('F2')),
    )


def load_results(folders: Sequence[Path]) -> list[Result]:
    """Read every folder that has a summary. Folders without one are reported and skipped."""
    results: list[Result] = []
    for folder in folders:
        result = read_result(folder)
        if result is None:
            warnings.warn(f'Skipped {folder.name}: no *_summary.csv (the run did not finish?).', stacklevel=2)
            continue
        results.append(result)
    return results


def _iso_f_curve(f: float, beta: float, recall: np.ndarray) -> np.ndarray:
    """Precision on the F_beta = f curve for each recall value; NaN where no valid precision in (0, 1] exists."""
    b2 = beta * beta
    den = (1 + b2) * recall - b2 * f
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = f * recall / den
    return np.where((den > 0) & (precision > 0) & (precision <= 1), precision, np.nan)


def _axis_limits(values: Sequence[float]) -> tuple[float, float]:
    """Zoom to the plotted range with a margin, keeping at least 0.2 of span so one point is not a dot in a corner."""
    lo = max(0.0, min(values) - 0.05)
    hi = min(1.02, max(values) + 0.03)
    if hi - lo < 0.2:  # noqa: PLR2004
        centre = (lo + hi) / 2
        lo, hi = max(0.0, centre - 0.1), min(1.02, centre + 0.1)
    return lo, hi


def _legend_parts(r: Result) -> tuple[str, str]:
    """
    Name and timestamp of an evaluation in the legend.

    A candidate: <balancing key><train docs>_<candidate>, then the extraction experiment timestamp.
    A seed prompt: its label, then the evaluation timestamp.
    """
    if r.balancing:
        return f'{r.balancing}{r.train_docs}_{r.label.removesuffix("_" + r.run_timestamp)}', r.run_timestamp
    return r.label, r.timestamp


def _natural_key(text: str) -> list[int | str]:
    """Sort key that compares digit runs as numbers, so cand3 sorts before cand13."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', text)]


def style_for(r: Result, order: Sequence[str]) -> tuple[str, str]:
    """
    Colour and marker of one evaluation. The colour is its position in ``order``; the marker is its balancing strategy's.

    The colours follow the categorical palette in its fixed order and repeat after eight. The marker
    is a diamond for a seed prompt and a fixed symbol per balancing strategy (STRATEGY_MARKERS).
    """
    colour = SERIES_COLOURS[order.index(r.folder) % len(SERIES_COLOURS)]
    marker = STRATEGY_MARKERS.get(r.balancing, UNKNOWN_STRATEGY_MARKER)
    return colour, marker


def plot_performance_overview(results: Sequence[Result]) -> Figure:
    """Precision against recall for each evaluation, with iso-F1 and iso-F2 lines and a legend."""
    plotted = [r for r in results if np.isfinite(r.precision) and np.isfinite(r.recall)]
    if not plotted:
        msg = 'No evaluation has both a precision and a recall to plot (no INCLUDE decisions in some run?).'
        raise ValueError(msg)
    # Legend order: alphanumerical by name. Scatter adds the entries in this order.
    plotted = sorted(plotted, key=lambda r: _natural_key('_'.join(_legend_parts(r))))

    # Colour order: all run folders first, so a filtered plot keeps each run's colour.
    order = [p.name for p in all_run_folders()]
    order += [r.folder for r in plotted if r.folder not in order]

    fig, ax = plt.subplots(figsize=(9.5, 6.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    lo, hi = _axis_limits([r.precision for r in plotted] + [r.recall for r in plotted])

    grid = np.linspace(1e-3, 1, 1000)
    for beta, ls, name in ((1, '--', 'F1'), (2, ':', 'F2')):
        for f in (0.6, 0.7, 0.8, 0.9):
            curve = _iso_f_curve(f, beta, grid)
            ax.plot(grid, curve, color=BASELINE, ls=ls, lw=1, zorder=1)
            visible = np.flatnonzero((grid >= lo) & (grid <= hi) & (curve >= lo) & (curve <= hi))
            if visible.size:
                idx = visible[visible.size // 2]
                ax.annotate(
                    f'{name}={f}',
                    (grid[idx], curve[idx]),
                    ha='center',
                    va='center',
                    fontsize=7,
                    color=INK_SECONDARY,
                    bbox={'boxstyle': 'round,pad=0.15', 'fc': SURFACE, 'ec': 'none', 'alpha': 0.9},
                    zorder=2,
                )

    for r in plotted:
        colour, marker = style_for(r, order)
        name, stamp = _legend_parts(r)
        ax.scatter(
            [r.recall],
            [r.precision],
            s=90,
            marker=marker,
            color=colour,
            edgecolors=SURFACE,  # 2px surface ring keeps overlapping markers apart
            linewidths=1.2,
            zorder=3,
            label=f'{name}\n{stamp}',  # two lines keep the legend narrow
        )

    stages = ', '.join(sorted({r.stage for r in plotted if r.stage})) or 'unknown stage'
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('recall', color=INK_SECONDARY)
    ax.set_ylabel('precision', color=INK_SECONDARY)
    ax.set_title(f'precision vs recall per prompt evaluation ({stages})', color=INK, loc='left')
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=INK_SECONDARY)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(BASELINE)
    ax.legend(
        title='evaluation',
        title_fontsize=8,
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        frameon=False,
        fontsize=8,
        labelcolor=INK,
    )
    fig.tight_layout()
    return fig


def write_table(results: Sequence[Result], path: Path) -> None:
    """The plotted values as csv: the table view of the figure."""
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['folder', 'label', 'stage', 'documents', 'precision', 'recall', 'F1', 'F2'])
        for r in results:
            writer.writerow([r.folder, r.label, r.stage, r.documents, f'{r.precision:.4f}', f'{r.recall:.4f}', f'{r.f1:.4f}', f'{r.f2:.4f}'])


def output_stem(new: bool, name: str | None) -> str:
    """File name without extension: the default, the default with a timestamp (--new), or with the user's name (--name)."""
    if name is not None:
        return f'{FIGURE_NAME}_{name}'
    if new:
        return f'{FIGURE_NAME}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    return FIGURE_NAME


@app.command()
def main(
    folders: Annotated[
        list[str] | None,
        typer.Option(help='Run folder names in evaluation/ (or full paths) to include. Repeat the option. Default: all runs in evaluation/.'),
    ] = None,
    new: Annotated[
        bool,
        typer.Option('--new', help='Do not overwrite: append a timestamp to the figure and csv file names.'),
    ] = False,
    name: Annotated[
        str | None,
        typer.Option(help='Append this text instead of a timestamp to the figure and csv file names, e.g. --name seed_comparison.'),
    ] = None,
    show: Annotated[bool, typer.Option(help='Open the figure in a window as well.')] = False,
) -> None:
    """Plot precision against recall for the prompt evaluations, one marker per run."""
    if name is not None and (not name.strip() or '/' in name or '\\' in name):
        typer.secho(f'--name must be a plain text for a file name, not {name!r}.', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    try:
        paths = resolve_folders(folders) if folders else all_run_folders()
    except ValueError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e
    if not paths:
        typer.secho(f'No evaluation run folders found in {EVALUATION_DIR}.', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    results = load_results(paths)
    try:
        fig = plot_performance_overview(results)
    except ValueError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e
    plotted = [r for r in results if np.isfinite(r.precision) and np.isfinite(r.recall)]

    stem = output_stem(new, name)
    png, table = EVALUATION_DIR / f'{stem}.png', EVALUATION_DIR / f'{stem}.csv'
    fig.savefig(png, dpi=150, bbox_inches='tight')
    write_table(plotted, table)
    typer.echo(f'Plotted {len(plotted)} of {len(paths)} evaluation(s).')
    typer.echo(f'Saved: {png}')
    typer.echo(f'Saved: {table}')
    if show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    app()
