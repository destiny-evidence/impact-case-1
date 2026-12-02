"""Plots of GEPA progress. Each function takes a `GepaRun` and returns a matplotlib Figure."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ic1.deet.projects.inout_automated.analyse.load import GepaRun, oracle_scores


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


def plot_heatmap(run: GepaRun, upto: int | None = None) -> Figure:
    """Candidates x valset examples (candidates 0..upto). Cells that are best on their example are outlined red."""
    upto = run.n_candidates - 1 if upto is None else upto
    ids = run.val_ids
    mat = np.array([[run.val_subscores[c][ex] for ex in ids] for c in range(upto + 1)])
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(ids)), 1 + 0.5 * (upto + 1)))
    im = ax.imshow(mat, aspect='auto', cmap='viridis')
    best = mat.max(axis=0)
    for c, ex in zip(*np.where(mat == best), strict=True):
        ax.add_patch(plt.Rectangle((ex - 0.5, c - 0.5), 1, 1, fill=False, edgecolor='red', lw=1.5))
    ax.set_xlabel('valset example')
    ax.set_ylabel('candidate')
    ax.set_yticks(range(upto + 1))
    ax.set_title(f'valset scores, candidates 0..{upto} (red = best on that example)')
    fig.colorbar(im, ax=ax, label='score')
    fig.tight_layout()
    return fig
