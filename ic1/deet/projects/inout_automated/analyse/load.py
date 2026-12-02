"""Load the artefacts of one GEPA run into plain Python structures."""

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / 'data-extraction-experiments'


@dataclass
class Iteration:
    """One GEPA iteration: a parent, a minibatch, and a child that was accepted or not."""

    i: int
    parent: int | None
    parent_minibatch_sum: float
    child_minibatch_sum: float
    accepted: bool
    new_candidate: int | None = None


@dataclass
class GepaRun:
    """Everything needed to plot the progress of a run."""

    run_dir: Path
    val_subscores: list[dict[int, float]]  # per candidate: valset example index -> score
    parents: list[int | None]
    discovery_calls: list[int]  # metric calls used when each candidate was found
    iterations: list[Iteration] = field(default_factory=list)
    total_metric_calls: int = 0

    @property
    def n_candidates(self) -> int:
        """Number of candidates in the pool (seed included)."""
        return len(self.val_subscores)

    @property
    def val_ids(self) -> list[int]:
        """Valset example indices, sorted."""
        return sorted(self.val_subscores[0])

    @property
    def aggregate(self) -> list[float]:
        """Mean valset score per candidate."""
        return [sum(s.values()) / len(s) for s in self.val_subscores]


def latest_run_dir(experiments_dir: Path = EXPERIMENTS_DIR) -> Path:
    """Return the newest experiment folder that has a GEPA state file."""
    runs = sorted(p for p in experiments_dir.iterdir() if (p / 'gepa_logs' / 'gepa_state.bin').exists())
    if not runs:
        msg = f'No experiment with gepa_logs/gepa_state.bin under {experiments_dir}'
        raise FileNotFoundError(msg)
    return runs[-1]


def load_run(run_dir: Path | str | None = None) -> GepaRun:
    """
    Load a run from its experiment folder (default: the newest one).

    ``run_dir`` may be a full path or just the folder name inside ``data-extraction-experiments``.
    """
    if run_dir is None:
        path = latest_run_dir()
    else:
        path = Path(run_dir)
        if not path.exists():
            path = EXPERIMENTS_DIR / path
    state_path = path / 'gepa_logs' / 'gepa_state.bin'
    # A pickled plain dict written by our own GEPA run; gepa need not be importable to read it.
    with state_path.open('rb') as f:
        state: dict[str, Any] = pickle.load(f)  # noqa: S301

    iterations = []
    for t in state['full_program_trace']:
        for task in t.get('tasks') or [t]:
            before = task.get('subsample_scores') or t.get('subsample_scores') or []
            after = task.get('new_subsample_scores') or t.get('new_subsample_scores') or []
            iterations.append(
                Iteration(
                    i=t['i'],
                    parent=task.get('parent_idx', t.get('selected_program_candidate')),
                    parent_minibatch_sum=sum(before),
                    child_minibatch_sum=sum(after),
                    accepted='new_program_idx' in t,
                    new_candidate=t.get('new_program_idx'),
                )
            )
    return GepaRun(
        run_dir=path,
        val_subscores=state['prog_candidate_val_subscores'],
        parents=[p[0] if p else None for p in state['parent_program_for_candidate']],
        discovery_calls=state['num_metric_calls_by_discovery'],
        iterations=iterations,
        total_metric_calls=state['total_num_evals'],
    )


def pareto_front(run: GepaRun, upto: int) -> set[int]:
    """
    Candidates on the per-example Pareto front among candidates ``0..upto``.

    A candidate is on the front if it has the best score of the pool on at least one valset example.
    """
    pool = range(upto + 1)
    front: set[int] = set()
    for ex in run.val_ids:
        best = max(run.val_subscores[c][ex] for c in pool)
        front |= {c for c in pool if run.val_subscores[c][ex] == best}
    return front


def oracle_scores(run: GepaRun) -> list[float]:
    """Mean over examples of the best score in the pool, after each accepted candidate."""
    out = []
    for k in range(run.n_candidates):
        best = [max(run.val_subscores[c][ex] for c in range(k + 1)) for ex in run.val_ids]
        out.append(sum(best) / len(best))
    return out
