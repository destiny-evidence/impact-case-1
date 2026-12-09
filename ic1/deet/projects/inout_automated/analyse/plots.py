"""Plots of GEPA progress. Each function takes a `GepaRun` and returns a matplotlib Figure."""

import json
import re

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ic1.deet.projects.inout_automated.analyse.load import GepaRun, candidate_confusion, gold_decisions, oracle_scores

DEFAULT_INCLUDE_RATIO = 0.5  # used when optimisation_config.yaml does not give include_ratio
EXPERIMENT_TIMESTAMP = re.compile(r'^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}')


def run_header(run: GepaRun) -> str:
    """
    One line for the top of a figure: experiment folder timestamp, balancing strategy with its ratio, and candidate prompt ID.

    The strategy and ratio come from the run's optimisation_config.yaml (ratio r=0.5 if not given; no ratio for strategy none). The candidate is the
    one the run selected (``best_idx`` in optimisation_report.json), or the best on the valset if the report is missing.
    """
    config = yaml.safe_load((run.run_dir / 'optimisation_config.yaml').read_text(encoding='utf-8'))
    strategy = config.get('balancing_strategy') or 'none'
    ratio = config.get('include_ratio')
    ratio = DEFAULT_INCLUDE_RATIO if ratio is None else float(ratio)
    match = EXPERIMENT_TIMESTAMP.match(run.run_dir.name)
    timestamp = match.group(0) if match else run.run_dir.name
    report = run.run_dir / 'optimisation_report.json'
    if report.exists():
        candidate = json.loads(report.read_text(encoding='utf-8'))['best_idx']
    else:
        candidate = max(range(run.n_candidates), key=run.aggregate.__getitem__)
    balancing = strategy if strategy == 'none' else f'{strategy} (r={ratio:g})'
    return f'experiment {timestamp}  |  balancing {balancing}  |  best metric score: candidate {candidate}'


def plot_progress(run: GepaRun) -> Figure:
    """Valset score of every candidate against the metric-call budget, with best-so-far and the Pareto oracle."""
    x = run.discovery_calls
    agg = run.aggregate
    best_so_far = np.maximum.accumulate(agg)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.step(x, best_so_far, where='post', color='C0', label='best candidate so far')
    ax.step(x, oracle_scores(run), where='post', color='C2', ls='--', label='per-example best (Pareto oracle)')
    ax.scatter(x, agg, color='C1', zorder=3, label='candidate')
    for k, (xk, yk) in enumerate(zip(x, agg, strict=True)):
        ax.annotate(str(k), (xk, yk), textcoords='offset points', xytext=(4, 4), fontsize=8)
    ax.axvline(run.total_metric_calls, color='grey', ls=':', label=f'run ended ({run.total_metric_calls} calls)')
    ax.set_xlabel('metric calls used when candidate was found')
    ax.set_ylabel('mean valset score')
    ax.legend()
    fig.tight_layout()
    return fig


def plot_iterations(run: GepaRun) -> Figure:
    """Minibatch score change (child - parent) per iteration; accepted children are green."""
    its = run.iterations
    delta = [it.child_minibatch_sum - it.parent_minibatch_sum for it in its]
    colors = ['C2' if it.accepted else 'C3' for it in its]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([it.i for it in its], delta, color=colors)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('iteration')
    ax.set_ylabel('child - parent (sum over minibatch)')
    ax.set_title('green = accepted (valset evaluated), red = rejected')
    fig.tight_layout()
    return fig


def plot_front(run: GepaRun) -> Figure:
    """
    Best score per valset example over the whole pool, one point per example.

    Each point is labelled with the candidate(s) that scored highest on that example; ties list all winners.
    """
    ids = run.val_ids
    xs = range(1, len(ids) + 1)
    ys, labels = [], []
    for ex in ids:
        scores = {c: run.val_subscores[c][ex] for c in range(run.n_candidates)}
        best = max(scores.values())
        winners = [c for c, s in scores.items() if s == best]
        ys.append(best)
        labels.append(','.join(str(c) for c in winners))
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(ids)), 4.5))
    ax.scatter(xs, ys, color='C0', zorder=3)
    for xk, yk, label in zip(xs, ys, labels, strict=True):
        ax.annotate(label, (xk, yk), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7)
    ax.set_xticks(list(xs))
    ax.set_xlabel('valset example (number)')
    ax.set_ylabel('best score on example')
    ax.set_title('label = candidate(s) with the highest score on that example')
    fig.tight_layout()
    return fig


GOLD_CMAP = ListedColormap(['red', 'green']).with_extremes(bad=(1, 1, 1, 0))  # 0 = exclude (red), 1 = include (green); NaN = blank
SCORE_CMAP = LinearSegmentedColormap.from_list('red_yellow_green', ['red', 'yellow', 'green'])  # score 0 = red, 0.5 = yellow, 1 = green


def _readable_text_colour(rgba: tuple[float, float, float, float]) -> str:
    """Black on light backgrounds, white on dark ones, by relative luminance of the cell colour."""
    r, g, b = rgba[:3]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return 'black' if luminance > 0.5 else 'white'


def _iso_f_curve(f: float, beta: float, recall: np.ndarray) -> np.ndarray:
    """Precision on the F_beta = f curve for each recall value; NaN where no valid precision in (0, 1] exists."""
    b2 = beta * beta
    den = (1 + b2) * recall - b2 * f
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = f * recall / den
    return np.where((den > 0) & (precision > 0) & (precision <= 1), precision, np.nan)


# Marker area in points^2 (diameter about 24 pt): fits the longest merged label, e.g. "4,7,12".
CIRCLE_SIZE = 600
# Minimum distance from an iso label to any circle or other label, as a fraction of the axis span.
CLEARANCE = 0.11


def _place_iso_label(grid: np.ndarray, curve: np.ndarray, lo: float, hi: float, taken: list[np.ndarray]) -> np.ndarray | None:
    """
    Position for an iso-line label on the curve, as far as possible from circles and other labels.

    Tries points near the middle of the visible stretch first and takes the first one with CLEARANCE
    to everything in ``taken``; otherwise the point with the largest clearance. None if the curve is not visible.
    """
    margin = 0.03  # keep the label text inside the window
    inside = np.flatnonzero((grid >= lo + margin) & (grid <= hi - margin) & (curve >= lo + margin) & (curve <= hi - margin))
    if not inside.size:
        return None
    order = inside[np.argsort(np.abs(inside - inside[inside.size // 2]))]
    best_pos, best_clearance = None, -1.0
    for idx in order:
        pos = np.array([grid[idx], curve[idx]])
        clearance = min((np.hypot(*((pos - q) / (hi - lo))) for q in taken), default=np.inf)
        if clearance >= CLEARANCE:
            return pos
        if clearance > best_clearance:
            best_pos, best_clearance = pos, clearance
    return best_pos


def plot_precision_recall(run: GepaRun) -> Figure:
    """
    Valset precision (y) against recall (x) per candidate, with iso-F1 (dashed) and iso-F2 (dotted) lines.

    Blue circles carry the candidate id; arrows point from parent to child (candidate 0 is the seed).
    """
    conf = candidate_confusion(run)
    precision, recall = [], []
    for c in conf:
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        precision.append(tp / (tp + fp) if tp + fp else np.nan)
        recall.append(tp / (tp + fn) if tp + fn else np.nan)
    precision_arr, recall_arr = np.array(precision), np.array(recall)

    ok = ~(np.isnan(precision_arr) | np.isnan(recall_arr))
    # Candidates with identical counts share one spot: one circle labelled with all their ids.
    spots: dict[tuple[float, float], list[int]] = {}
    for c in np.flatnonzero(ok):
        spots.setdefault((round(recall_arr[c], 6), round(precision_arr[c], 6)), []).append(int(c))
    spot_xy = np.array(list(spots.keys())).reshape(-1, 2)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    lo, hi = 0.3, 1.02  # zoomed to the upper range where the candidates are
    grid = np.linspace(1e-3, 1, 1000)
    placed: list[np.ndarray] = []  # iso label positions already used, to keep labels apart
    for beta, ls, name in ((1, '--', 'F1'), (2, ':', 'F2')):
        for f in (0.6, 0.7, 0.8, 0.9):
            curve = _iso_f_curve(f, beta, grid)
            ax.plot(grid, curve, color='grey', ls=ls, lw=1, zorder=1, label=name if f == 0.6 else None)
            pos = _place_iso_label(grid, curve, lo, hi, [*spot_xy, *placed])
            if pos is None:
                continue
            placed.append(pos)
            ax.annotate(
                f'{name}={f}',
                (pos[0], pos[1]),
                ha='center',
                va='center',
                fontsize=7,
                color='dimgrey',
                bbox={'boxstyle': 'round,pad=0.15', 'fc': 'white', 'ec': 'none', 'alpha': 0.9},
                zorder=5,  # above the circles, so a label is never hidden
            )

    for child, parent in enumerate(run.parents):
        if parent is None or np.isnan(precision_arr[child]) or np.isnan(precision_arr[parent]) or np.isnan(recall_arr[child]) or np.isnan(recall_arr[parent]):
            continue
        ax.annotate(
            '',
            xy=(recall_arr[child], precision_arr[child]),
            xytext=(recall_arr[parent], precision_arr[parent]),
            arrowprops={'arrowstyle': '-|>', 'color': '0.3', 'lw': 0.8, 'shrinkA': 9, 'shrinkB': 9, 'mutation_scale': 8},
            zorder=2,
        )

    for (r, p), ids in spots.items():
        label = ','.join(str(c) for c in ids)
        # One size for all circles, big enough for the longest merged label; font 20 % smaller than before.
        ax.scatter([r], [p], s=CIRCLE_SIZE, color='tab:blue', edgecolors='none', zorder=3)
        ax.text(r, p, label, color='white', ha='center', va='center', fontsize=5.6, fontweight='bold', zorder=4)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    skipped = [c for c in range(len(conf)) if not ok[c]]
    ax.set_xlabel('recall')
    ax.set_ylabel('precision')
    title = f'precision vs recall per candidate on valset (n={len(run.val_ids)})'
    if skipped:
        title += f'\n(not plotted, undefined precision or recall: {skipped})'
    ax.set_title(title)
    ax.legend(loc='lower left', fontsize=8)
    # Run header at the top of the figure, in the same font size as the iso-line labels (fontsize=7).
    fig.text(0.01, 0.995, run_header(run), ha='left', va='top', fontsize=7, color='dimgrey')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def plot_heatmap(run: GepaRun, upto: int | None = None) -> Figure:
    """
    Gold standard row on top, then candidates x valset examples (candidates 0..upto).
    """
    upto = run.n_candidates - 1 if upto is None else upto
    ids = run.val_ids
    n_ex = len(ids)
    # Last column = mean score per candidate. The gold row has no mean, so its last cell is left blank (NaN, transparent).
    mat = np.array([[run.val_subscores[c][ex] for ex in ids] + [run.aggregate[c]] for c in range(upto + 1)])
    gold = np.array([[float(g) for g in gold_decisions(run)] + [np.nan]])
    fig, (ax_gold, ax) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(max(6, 0.35 * (n_ex + 1)), 2 + 0.5 * (upto + 1)),
        gridspec_kw={'height_ratios': [1, upto + 1]},
    )
    im_gold = ax_gold.imshow(np.ma.masked_invalid(gold), aspect='auto', cmap=GOLD_CMAP, vmin=0, vmax=1)
    ax_gold.set_yticks([0], ['gold standard'])
    # Same-width colourbar axes for both rows: 5% of each parent's width, so the widths match.
    cbar_gold = fig.colorbar(im_gold, cax=make_axes_locatable(ax_gold).append_axes('right', size='5%', pad=0.1), ticks=[0, 1])
    cbar_gold.ax.set_yticklabels(['exclude', 'include'])

    im = ax.imshow(mat, aspect='auto', cmap=SCORE_CMAP, vmin=0, vmax=1)
    for row in range(upto + 1):
        score = run.aggregate[row]
        ax.text(
            n_ex,
            row,
            f'{score:.2f}',
            ha='center',
            va='center',
            fontsize=9,
            fontweight='bold',
            color=_readable_text_colour(SCORE_CMAP(np.clip(score, 0, 1))),
        )
    # Divider between the valset examples and the mean column, drawn on both rows so the columns line up.
    for a in (ax_gold, ax):
        a.axvline(n_ex - 0.5, color='black', lw=0.8)
    ax.set_xticks(range(n_ex + 1), [str(ex) for ex in ids] + ['mean'])
    ax.set_xlabel('valset example')
    ax.set_ylabel('candidate')
    ax.set_yticks(range(upto + 1))
    ax.set_title('valset scores')
    fig.colorbar(im, cax=make_axes_locatable(ax).append_axes('right', size='5%', pad=0.1), label='metric score')
    fig.tight_layout()
    return fig
