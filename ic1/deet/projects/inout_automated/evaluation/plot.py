"""
Performance overview of the prompt evaluations: precision (y) against recall (x), one marker per evaluation.

Reads the *_summary.csv of each run folder in evaluation/ (written by run_prompt_evaluation.py).
Folders without a summary (a run that did not finish) are skipped with a warning.

Each category has its own marker: one per balancing strategy (N, RI, DER, DEC, SI), and a hollow square for a
seed prompt. Within a category the evaluations take the colours of the categorical palette in turn, in folder
name order, and the palette cycles after eight. Iso-F1 (dashed) and iso-F2 (dotted) lines show the level sets.

The legend lists the evaluations sorted by name (numbers compared as numbers, so cand3 comes before cand13).
A candidate has two lines: balancing acronym, include ratio r (not for balancing none), train examples and
candidate number, then the extraction experiment's timestamp, e.g. "DER, r=0.5, 1000 train examples, cand 5" over
"2026-12-08_10-12-05". The strategy and ratio are read from the experiment folder's optimisation_config.yaml
(r defaults to 0.5 when the config gives none); the train examples and timestamp come from its folder name.
The plot title gives the evaluated set and its number of examples from the summaries, which must all agree. A seed prompt has no experiment, so its legend entry is just the name of its prompt yaml
(e.g. human, from seed_prompt_human), without a timestamp.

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
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import typer
import yaml
from matplotlib.figure import Figure

PROJECT_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_DIR / 'evaluation'
EXPERIMENTS_DIR = PROJECT_DIR / 'data-extraction-experiments'
PACKAGE_PREFIX = 'ic1.deet.projects.inout_automated.'  # stripped from the metric module path in optimisation_config.yaml
FIGURE_NAME = 'performance_overview'
DEFAULT_INCLUDE_RATIO = 0.5  # used when optimisation_config.yaml does not give include_ratio
RUN_FOLDER = re.compile(r'^prompt_eval_(\d{8}_\d{6})_(.+)$')
# Prompt source of a candidate, as written by run_prompt_evaluation.py: "<experiment run folder> candidate <n>"
PROMPT_SOURCE = re.compile(r'^(?P<run>\S+) candidate (?P<candidate>\d+)$')
# Timestamp leading an experiment run folder, e.g. 2026-12-08_10-12-05
EXPERIMENT_TIMESTAMP = re.compile(r'^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}')
# Train examples in an experiment run folder name, e.g. 2026-12-08_10-12-05_drop_excludes_random_1000docs_v3_fp01_fn02
TRAIN_EXAMPLES = re.compile(r'_(\d+)docs(?=_|$)')
# Categorical slots of the reference palette (palette.md), light surface, in their fixed order.
SERIES_COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
# Marker by balancing acronym (see _acronym). The five strategies of deet's BalancingStrategy.
STRATEGY_MARKERS = {'N': 'P', 'RI': 'v', 'DER': 'o', 'DEC': '^', 'SI': 'D'}
UNKNOWN_STRATEGY_MARKER = 'X'  # a balancing strategy not listed above: add it to STRATEGY_MARKERS
SEED_MARKER = 's'  # a seed prompt: a square with no fill, only the border
AXIS_LIMITS = (0.2, 1.01)  # fixed on both axes, so figures are comparable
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
    balancing: str  # balancing acronym of the experiment run, e.g. DER; '' for a seed prompt
    ratio: float | None  # include ratio r of the experiment run; None for balancing none and for a seed prompt
    candidate: str  # candidate number in the experiment run; '' for a seed prompt
    train_examples: str  # train examples of the experiment run, from its folder name, e.g. 1000; '' for a seed prompt
    metric: str  # metric module of the experiment run, e.g. metric_v3.metric; '' for a seed prompt
    prompt_name: str  # name of the seed prompt yaml, e.g. seed_prompt_human; '' for a candidate
    run_timestamp: str  # timestamp of the experiment run, e.g. 2026-12-08_10-12-05; '' for a seed prompt
    stage: str
    documents: str  # number of examples the evaluation used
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


def _acronym(strategy: str) -> str:
    """Capital letter of each word of a balancing strategy: drop_excludes_random gives DER, none gives N."""
    return ''.join(word[0] for word in strategy.split('_') if word).upper()


def experiment_settings(run_folder: str) -> tuple[str, float | None, str]:
    """
    Balancing acronym, include ratio and metric module of an experiment run, from its optimisation_config.yaml.

    The ratio is None for balancing none. Without include_ratio in the config it is DEFAULT_INCLUDE_RATIO.
    The metric is the module named in ``metric`` (e.g. ic1.deet.projects.inout_automated.metric_v3.metric:screening_metric),
    shown relative to the inout_automated project: metric_v3.metric.
    Raises ValueError if the run folder has no optimisation_config.yaml.
    """
    config_path = EXPERIMENTS_DIR / run_folder / 'optimisation_config.yaml'
    if not config_path.is_file():
        msg = f'No optimisation_config.yaml in experiment run {run_folder!r} (looked in {EXPERIMENTS_DIR}).'
        raise ValueError(msg)
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    strategy = config.get('balancing_strategy') or 'none'
    metric = str(config['metric']).split(':')[0].removeprefix(PACKAGE_PREFIX)
    if strategy == 'none':
        return _acronym(strategy), None, metric
    ratio = config.get('include_ratio')
    return _acronym(strategy), DEFAULT_INCLUDE_RATIO if ratio is None else float(ratio), metric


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
    # The prompt source names the experiment run and candidate (e.g. "<run folder> candidate 8"); a seed yaml names neither.
    source = PROMPT_SOURCE.match(figures.get('prompt source', ''))
    if source:
        balancing, ratio, metric = experiment_settings(source.group('run'))
        stamp = EXPERIMENT_TIMESTAMP.match(source.group('run'))
        candidate, run_timestamp = source.group('candidate'), stamp.group(0) if stamp else ''
    else:
        balancing, ratio, metric, candidate, run_timestamp = '', None, '', '', ''
    train = TRAIN_EXAMPLES.search(source.group('run')) if source else None
    if source and not train:
        msg = f'No train example count (e.g. _1000docs) in experiment run folder name {source.group("run")!r}.'
        raise ValueError(msg)
    train_examples = train.group(1) if train else ''
    prompt_name = '' if source else Path(figures.get('prompt source', '')).stem
    return Result(
        folder=folder.name,
        timestamp=timestamp,
        label=label,
        balancing=balancing,
        ratio=ratio,
        candidate=candidate,
        train_examples=train_examples,
        metric=metric,
        prompt_name=prompt_name,
        run_timestamp=run_timestamp,
        stage=figures.get('evaluation stage', ''),
        documents=figures.get('documents', ''),
        precision=_float(figures.get('precision')),
        recall=_float(figures.get('recall')),
        f1=_float(figures.get('F1')),
        f2=_float(figures.get('F2')),
    )


def load_results(folders: Sequence[Path]) -> list[Result]:
    """Read every folder that has a summary. Folders without one, or whose experiment run is missing, are reported and skipped."""
    results: list[Result] = []
    for folder in folders:
        try:
            result = read_result(folder)
        except ValueError as e:
            warnings.warn(f'Skipped {folder.name}: {e}', stacklevel=2)
            continue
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


def _legend_parts(r: Result) -> tuple[str, str]:
    """
    Name and timestamp of an evaluation in the legend. The timestamp is '' for a seed prompt, which gets no second line.

    A candidate: balancing acronym, r (not for none), train examples and candidate; then the metric and the experiment timestamp.
    A seed prompt: the name of its prompt yaml without the seed_prompt_ prefix (e.g. human).
    """
    if not r.balancing:
        return r.prompt_name.removeprefix('seed_prompt_') or r.label, ''
    ratio = '' if r.ratio is None else f', r={r.ratio:g}'
    return f'{r.balancing}{ratio}, {r.train_examples} train examples, cand {r.candidate}', f'{r.metric}, {r.run_timestamp}'


def _natural_key(text: str) -> list[int | str]:
    """Sort key that compares digit runs as numbers, so cand3 sorts before cand13."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', text)]


def legend_label(r: Result) -> str:
    """The legend text of an evaluation: name, then timestamp on a second line for a candidate (two lines keep the legend narrow)."""
    name, stamp = _legend_parts(r)
    return f'{name}\n{stamp}' if stamp else name


def colours_by_folder(results: Sequence[Result]) -> dict[str, str]:
    """
    Colour of each evaluation. Within its category (balancing strategy, or seed prompt) the evaluations take the
    palette in turn, in folder name order, and the palette repeats after eight.
    """
    counts: Counter[str] = Counter()
    colours: dict[str, str] = {}
    for r in sorted(results, key=lambda r: _natural_key(r.folder)):
        colours[r.folder] = SERIES_COLOURS[counts[r.balancing] % len(SERIES_COLOURS)]
        counts[r.balancing] += 1
    return colours


def marker_for(r: Result) -> str:
    """One marker per balancing strategy (STRATEGY_MARKERS); a hollow square for a seed prompt."""
    if not r.balancing:
        return SEED_MARKER
    return STRATEGY_MARKERS.get(r.balancing, UNKNOWN_STRATEGY_MARKER)


def pareto_front(results: Sequence[Result]) -> list[Result]:
    """
    Evaluations not dominated in precision and recall (both to be high), sorted by recall.

    An evaluation is dominated if another has at least its recall and precision, and is better in one of them.
    """
    front: list[Result] = []
    # Highest recall first; among equal recall the highest precision first. Keep each one that beats the best precision so far.
    for r in sorted(results, key=lambda r: (-r.recall, -r.precision)):
        if not front or r.precision > front[-1].precision:
            front.append(r)
    return sorted(front, key=lambda r: r.recall)


def plot_performance_overview(results: Sequence[Result]) -> Figure:
    """Precision against recall for each evaluation, with iso-F1 and iso-F2 lines and a legend."""
    plotted = [r for r in results if np.isfinite(r.precision) and np.isfinite(r.recall)]
    if not plotted:
        msg = 'No evaluation has both a precision and a recall to plot (no INCLUDE decisions in some run?).'
        raise ValueError(msg)
    # Legend order: alphanumerical by name. Scatter adds the entries in this order.
    # Legend order: seed prompts first, then the candidates; each group alphabetical by name.
    plotted = sorted(plotted, key=lambda r: (bool(r.balancing), _natural_key('_'.join(_legend_parts(r)))))
    colours = colours_by_folder(plotted)

    fig, ax = plt.subplots(figsize=(9.5, 6.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    lo, hi = AXIS_LIMITS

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
        colour = colours[r.folder]
        seed = not r.balancing
        ax.scatter(
            [r.recall],
            [r.precision],
            s=90,
            marker=marker_for(r),
            facecolors='none' if seed else colour,  # seed prompt: border only
            edgecolors=colour if seed else SURFACE,  # filled markers get a 2px surface ring that keeps overlaps apart
            linewidths=1.6 if seed else 1.2,
            zorder=3,
            label=legend_label(r),
        )

    # One Pareto front per group: the seed prompts and the optimisation candidates. Drawn as a line through the front points.
    groups = [
        ('Pareto front: candidates', [r for r in plotted if r.balancing], {'color': INK, 'ls': '-', 'lw': 1.4}),
        ('Pareto front: fixed prompts', [r for r in plotted if not r.balancing], {'color': INK_SECONDARY, 'ls': '-.', 'lw': 1.4}),
    ]
    for label, group, style in groups:
        front = pareto_front(group)
        if len(front) >= 2:  # noqa: PLR2004
            ax.plot([r.recall for r in front], [r.precision for r in front], zorder=2.5, label=label, **style)

    # Title: every summary must agree on the stage and the number of examples, or the plot would mix sets.
    stages = {r.stage for r in results}
    documents = {r.documents for r in results}
    if len(stages) != 1 or len(documents) != 1:
        msg = f'Summaries do not match: stages {sorted(stages)}, documents {sorted(documents)}. Plot only evaluations of one set.'
        raise ValueError(msg)
    stage, n_examples = stages.pop() or 'unknown', documents.pop()
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('recall', color=INK_SECONDARY)
    ax.set_ylabel('precision', color=INK_SECONDARY)
    ax.set_title(f'precision vs recall per prompt evaluation ({stage} set with {n_examples} examples)', color=INK, loc='left')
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
        writer.writerow(['folder', 'legend label', 'stage', 'documents', 'precision', 'recall', 'F1', 'F2'])
        for r in results:
            writer.writerow([r.folder, legend_label(r), r.stage, r.documents, f'{r.precision:.4f}', f'{r.recall:.4f}', f'{r.f1:.4f}', f'{r.f2:.4f}'])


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
