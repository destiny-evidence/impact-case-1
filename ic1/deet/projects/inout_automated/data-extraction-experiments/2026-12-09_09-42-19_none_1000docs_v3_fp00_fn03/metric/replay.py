"""
Offline replay of existing screening runs under the v02 and v03 scores. No LLM calls, no dspy.

Used to choose and justify FP_SCORE and FN_SCORE from evaluation runs that already exist.
Usage (from the repo root):

    uv run python -m ic1.deet.projects.inout_automated.metric_v3.replay [CSV ...]

With no arguments it reads the baseline runs and the prompt evaluation runs under inout_automated/.
Each CSV needs the columns ``gold_standard`` and ``student_decision`` with values true/false
(an empty or unparseable student decision counts as unparseable and scores 0 under both metrics).

v02 constants are copied here on purpose: this module must not import the metric/ package.
"""

import argparse
import csv
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .metric import FN_SCORE, FP_SCORE, decision_score, parse_decision

V02_FP_SCORE = 0.2
V02_FN_SCORE = 0.0
SWEEP_FN_SCORES = (0.0, 0.2, 0.3, 0.4, 0.5)
PROJECT_DIR = Path(__file__).resolve().parents[1]
ScoreFn = Callable[[bool, bool], float]


@dataclass
class Run:
    """Decisions of one screening run, paired with the adjudicated labels."""

    name: str
    path: Path
    decisions: list[bool | None] = field(default_factory=list)
    golds: list[bool] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.golds)

    def count(self, decision: bool, gold: bool) -> int:  # noqa: FBT001
        return sum(1 for d, g in zip(self.decisions, self.golds, strict=True) if d is not None and d == decision and g == gold)

    @property
    def tp(self) -> int:
        return self.count(True, True)

    @property
    def fp(self) -> int:
        return self.count(True, False)

    @property
    def fn(self) -> int:
        return self.count(False, True)

    @property
    def tn(self) -> int:
        return self.count(False, False)

    @property
    def unparseable(self) -> int:
        return sum(1 for d in self.decisions if d is None)

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    def mean(self, score: ScoreFn) -> float:
        """Mean of ``score(decision, gold)`` over all rows; unparseable rows score 0."""
        if not self.n:
            return 0.0
        total = sum(0.0 if d is None else score(d, g) for d, g in zip(self.decisions, self.golds, strict=True))
        return total / self.n


def _v02_score(decision: bool, gold: bool) -> float:  # noqa: FBT001
    if decision == gold:
        return 1.0
    return V02_FP_SCORE if decision else V02_FN_SCORE


def _score_with(fp: float, fn: float) -> ScoreFn:
    def score(decision: bool, gold: bool) -> float:  # noqa: FBT001
        if decision == gold:
            return 1.0
        return fp if decision else fn

    return score


def _v3_score(decision: bool, gold: bool) -> float:  # noqa: FBT001
    return decision_score(decision, gold)


def load_run(path: Path) -> Run:
    """Read one CSV into a Run. Parent folder name is the run name."""
    run = Run(name=path.parent.name, path=path)
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            gold = parse_decision(row['gold_standard'])
            if gold is None:
                msg = f'Unparseable gold label {row["gold_standard"]!r} in {path}'
                raise ValueError(msg)
            run.decisions.append(parse_decision(row['student_decision']))
            run.golds.append(gold)
    return run


def default_paths() -> list[Path]:
    """Baseline runs first, then prompt evaluation runs. Summary files are excluded."""
    paths = sorted(PROJECT_DIR.glob('baseline/*/seed_baseline_*[0-9].csv'))
    paths += sorted(PROJECT_DIR.glob('evaluation/prompt_eval_*/evaluation_*[0-9].csv'))
    return [p for p in paths if not p.name.endswith('_summary.csv')]


def _fmt(value: float | None) -> str:
    return '  -  ' if value is None else f'{value:.3f}'


def _ranks(runs: list[Run], score: ScoreFn) -> dict[str, int]:
    """Competition rank: 1 + number of runs with a strictly higher mean."""
    means = {run.name: run.mean(score) for run in runs}
    return {name: 1 + sum(1 for other in means.values() if other > mean) for name, mean in means.items()}


def _print_table(runs: list[Run]) -> None:
    v02_rank = _ranks(runs, _v02_score)
    v3_rank = _ranks(runs, _v3_score)
    header = f'{"run":<60} {"n":>5} {"TP":>4} {"FP":>4} {"FN":>4} {"TN":>4} {"unp":>4} {"prec":>6} {"rec":>6} {"v02":>6} {"rk":>3} {"v3":>6} {"rk":>3}'
    print(header)
    print('-' * len(header))
    for run in runs:
        v02 = run.mean(_v02_score)
        v3 = run.mean(_v3_score)
        print(
            f'{run.name[:60]:<60} {run.n:>5} {run.tp:>4} {run.fp:>4} {run.fn:>4} {run.tn:>4} {run.unparseable:>4} '
            f'{_fmt(run.precision):>6} {_fmt(run.recall):>6} {v02:>6.3f} {v02_rank[run.name]:>3} {v3:>6.3f} {v3_rank[run.name]:>3}'
        )


def _print_degenerate(runs: list[Run]) -> None:
    """Always-include and always-exclude, on the gold column of the first CSV, against every run under v3."""
    gold = runs[0].golds
    n = len(gold)
    n_true = sum(gold)
    n_false = n - n_true
    always_include = {
        'v02': (n_true * 1.0 + n_false * V02_FP_SCORE) / n,
        'v3': (n_true * 1.0 + n_false * FP_SCORE) / n,
    }
    always_exclude = {
        'v02': (n_false * 1.0 + n_true * V02_FN_SCORE) / n,
        'v3': (n_false * 1.0 + n_true * FN_SCORE) / n,
    }
    v3_means = [run.mean(_v3_score) for run in runs]
    print(f'\nDegenerate baselines (gold column of {runs[0].path.parent.name}: n={n}, true={n_true}, false={n_false})')
    for label, values in (('always include', always_include), ('always exclude', always_exclude)):
        beaten = sum(1 for mean in v3_means if values['v3'] > mean)
        print(f'  {label:<16} v02 {values["v02"]:.3f}   v3 {values["v3"]:.3f}   (v3 above {beaten} of {len(runs)} runs)')


def _print_sweep(runs: list[Run]) -> None:
    gold = runs[0].golds
    n = len(gold)
    n_true = sum(gold)
    n_false = n - n_true
    print(f'\nFN_SCORE sweep (FP_SCORE fixed at {FP_SCORE}); top run under each setting')
    print(f'  {"FN_SCORE":>8}  {"top run":<60} {"mean":>6} {"prec":>6} {"rec":>6}  {"always-excl":>11}')
    for fn in SWEEP_FN_SCORES:
        score = _score_with(FP_SCORE, fn)
        top = max(runs, key=lambda r: r.mean(score))
        always_exclude = (n_false * 1.0 + n_true * fn) / n
        print(f'  {fn:>8.2f}  {top.name[:60]:<60} {top.mean(score):>6.3f} {_fmt(top.precision):>6} {_fmt(top.recall):>6}  {always_exclude:>11.3f}')


def main(argv: list[str] | None = None) -> None:
    """Replay the given CSVs (or the default set) and print the comparison tables."""
    parser = argparse.ArgumentParser(description='Replay screening decisions under v02 and v03 scores (no LLM calls).')
    parser.add_argument('csv', nargs='*', type=Path, help='evaluation or baseline CSVs; default: all baseline and prompt evaluation runs')
    args = parser.parse_args(argv)
    paths = args.csv or default_paths()
    if not paths:
        msg = 'No CSV files found.'
        raise SystemExit(msg)
    runs = [load_run(p) for p in paths]
    print(f'v3 constants: FP_SCORE={FP_SCORE}, FN_SCORE={FN_SCORE}; v02 constants: FP={V02_FP_SCORE}, FN={V02_FN_SCORE}')
    print('prec/rec over parseable rows; mean scores over all rows (unparseable = 0)\n')
    _print_table(runs)
    _print_degenerate(runs)
    _print_sweep(runs)


if __name__ == '__main__':
    main()
