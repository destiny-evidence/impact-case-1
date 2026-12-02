"""
Build all GEPA progress plots for one run.

From a Python console started in the repo root::

    from ic1.deet.projects.inout_automated.analyse.run import analyse
    run = analyse()                       # newest run
    run = analyse('2026-11-30_12-53-59_run_100studies_balancedTrue', show=True)

Or from the shell: ``uv run python -m ic1.deet.projects.inout_automated.analyse.run [run_dir]``.
Figures are written to ``<run_dir>/analysis/``.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from ic1.deet.projects.inout_automated.analyse.load import EXPERIMENTS_DIR, GepaRun, load_run
from ic1.deet.projects.inout_automated.analyse.plots import plot_front, plot_heatmap, plot_iterations, plot_progress


def analyse(run_dir: Path | str | None = None, show: bool = False) -> GepaRun:
    """Load a run (default: newest), save the plots as PNG, and return the loaded run for further inspection."""
    run = load_run(run_dir)
    out = run.run_dir / 'analysis'
    out.mkdir(exist_ok=True)
    figures = {
        'progress': plot_progress(run),
        'iterations': plot_iterations(run),
        'pareto_front': plot_front(run),
        'valset_heatmap': plot_heatmap(run),
    }
    for name, fig in figures.items():
        fig.savefig(out / f'{name}.png', dpi=150)
    n_acc = sum(it.accepted for it in run.iterations)
    best = max(range(run.n_candidates), key=run.aggregate.__getitem__)
    print(f'{run.run_dir.name}: {len(run.iterations)} iterations, {n_acc} accepted, {run.total_metric_calls} metric calls')
    print(f'best candidate {best} (val {run.aggregate[best]:.4f}, seed {run.aggregate[0]:.4f})')
    print(f'plots in {out}')
    if show:
        plt.show()
    else:
        plt.close('all')
    return run


def _called_from_console() -> bool:
    """True when running in an interactive Python console (e.g. PyCharm's), False when started from the shell."""
    return sys.flags.interactive or hasattr(sys, 'ps1') or 'pydevconsole' in sys.modules


if __name__ == '__main__':
    if _called_from_console():
        folder = input('Run folder name (inside data-extraction-experiments/): ').strip().strip('"\'')
        if not folder:
            msg = 'No run folder name given'
            raise ValueError(msg)
        analyse(EXPERIMENTS_DIR / folder, show=True)
    else:
        analyse(sys.argv[1] if len(sys.argv) > 1 else None)
