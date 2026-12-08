"""
Rescore finished GEPA runs with metric v02 (decision only), offline and without LLM calls.

    uv run --extra deet python -m ic1.deet.projects.inout_automated.metric.rescore_gepa RUN_DIR [RUN_DIR ...]

GEPA keeps per-record scores, not predictions. Under v01 a correct decision scores >= 0.70 and a
wrong one <= 0.25, so with the gold label each v01 score decodes to the student's decision; v02
is then computed exactly. An unparseable output (v01 score 0) decodes as wrong, which for a gold
EXCLUDE is counted as a false positive.

For each run this prints, per candidate on the valset: v01 aggregate, accuracy, recall,
specificity, v02 aggregate and both ranks, the candidate each metric selects, and how the GEPA
minibatch accept/reject decisions would change under v02.
"""

import argparse
import csv
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

from .metric_decision import FP_CREDIT, decision_score

V01_CORRECT_MIN = 0.70


@dataclass
class Candidate:
    """One GEPA candidate's decoded valset results."""

    idx: int
    v01: float
    v02: float
    v02_balanced: float  # v02 as it would average on a valset with equal includes and excludes
    accuracy: float
    recall: float
    specificity: float
    fp: int
    fn: int


def _gold_labels(run_dir: Path) -> dict[int, bool]:
    with (run_dir / 'goldstandard_llm_comparison.csv').open(encoding='utf-8', newline='') as f:
        return {int(row['document_id']): row['human_extraction'].strip() == '1' for row in csv.DictReader(f)}


def _decode(v01_score: float, gold: bool) -> bool:
    """The student's decision, recovered from the v01 score and the gold label."""
    return gold if v01_score >= V01_CORRECT_MIN else not gold


def _v02(scores: list[float], golds: list[bool]) -> list[float]:
    return [decision_score(_decode(s, g), g) for s, g in zip(scores, golds, strict=True)]


def _candidate(idx: int, subscores: dict[int, float], val_gold: list[bool]) -> Candidate:
    scores = [subscores[i] for i in range(len(val_gold))]
    decisions = [_decode(s, g) for s, g in zip(scores, val_gold, strict=True)]
    tp = sum(d and g for d, g in zip(decisions, val_gold, strict=True))
    tn = sum(not d and not g for d, g in zip(decisions, val_gold, strict=True))
    n_pos = sum(val_gold)
    n_neg = len(val_gold) - n_pos
    v02 = _v02(scores, val_gold)
    recall = tp / n_pos if n_pos else float('nan')
    specificity = tn / n_neg if n_neg else float('nan')
    return Candidate(
        idx=idx,
        v01=sum(scores) / len(scores),
        v02=sum(v02) / len(v02),
        v02_balanced=0.5 * recall + 0.5 * (specificity + FP_CREDIT * (1 - specificity)),
        accuracy=(tp + tn) / len(val_gold),
        recall=recall,
        specificity=specificity,
        fp=n_neg - tn,
        fn=n_pos - tp,
    )


def _ranks(values: list[float]) -> list[int]:
    """Competition rank, 1 = best, ties share the better rank."""
    return [1 + sum(other > value + 1e-9 for other in values) for value in values]


def _first_best(values: list[float]) -> int:
    """GEPA picks the first candidate with the highest aggregate."""
    best = max(values)
    return next(i for i, v in enumerate(values) if v >= best - 1e-9)


def _minibatch_changes(run_dir: Path, train_gold: list[bool]) -> None:
    log = json.loads((run_dir / 'gepa_logs' / 'run_log.json').read_text(encoding='utf-8'))
    rows = []
    for entry in log:
        ids, old, new = entry.get('subsample_ids'), entry.get('subsample_scores'), entry.get('new_subsample_scores')
        if not (ids and old and new):
            continue
        golds = [train_gold[i] for i in ids]
        accepted_v01 = sum(new) > sum(old)
        old_v02, new_v02 = sum(_v02(old, golds)), sum(_v02(new, golds))
        rows.append((entry['i'], sum(old), sum(new), accepted_v01, old_v02, new_v02, new_v02 > old_v02))
    if not rows:
        print('   no minibatch entries in run_log.json')
        return
    print(f'   {"it":>3} {"v01 old":>8} {"v01 new":>8} {"v01":>7}   {"v02 old":>8} {"v02 new":>8} {"v02":>7}')
    for it, o1, n1, a1, o2, n2, a2 in rows:
        mark = '' if a1 == a2 else '   <-- differs'
        print(f'   {it:>3} {o1:>8.2f} {n1:>8.2f} {"accept" if a1 else "reject":>7}   {o2:>8.1f} {n2:>8.1f} {"accept" if a2 else "reject":>7}{mark}')
    noise_accepts = sum(a1 and not a2 for *_, a1, _, _, a2 in rows)
    missed = sum(a2 and not a1 for *_, a1, _, _, a2 in rows)
    print(f'   v01 accepted {sum(r[3] for r in rows)}/{len(rows)}; v02 would accept {sum(r[6] for r in rows)}/{len(rows)}.')
    print(f'   accepted by v01 without a net decision gain: {noise_accepts}; rejected by v01 despite a net decision gain: {missed}.')


def rescore_run(run_dir: Path) -> None:
    """Print the v01 vs v02 comparison for one GEPA run folder."""
    print(f'\n==== {run_dir.name}')
    state_path = run_dir / 'gepa_logs' / 'gepa_state.bin'
    if not state_path.exists():
        print('   no gepa_state.bin, skipped.')
        return
    with state_path.open('rb') as f:
        state = pickle.load(f)  # noqa: S301 - our own GEPA run output
    splits = json.loads((run_dir / 'optimisation_splits.json').read_text(encoding='utf-8'))
    gold = _gold_labels(run_dir)
    missing = [d for d in [*splits['train_ids'], *splits['val_ids']] if d not in gold]
    if missing:
        print(f'   {len(missing)} split ids have no gold label (e.g. synthetic includes), skipped.')
        return
    val_gold = [gold[d] for d in splits['val_ids']]
    train_gold = [gold[d] for d in splits['train_ids']]
    print(f'   train {len(train_gold)} ({sum(train_gold)} incl.)   val {len(val_gold)} ({sum(val_gold)} incl.)')

    cands = [_candidate(i, sub, val_gold) for i, sub in enumerate(state['prog_candidate_val_subscores'])]
    r1, r2, r3 = (_ranks([getattr(c, k) for c in cands]) for k in ('v01', 'v02', 'v02_balanced'))
    print(
        f'   {"prog":>4} {"parent":>7} {"v01":>6} {"rank":>4}   {"v02":>6} {"rank":>4}   {"v02bal":>6} {"rank":>4}'
        f'   {"acc":>6} {"recall":>6} {"spec":>6} {"FP":>3} {"FN":>3}'
    )
    parents = state.get('parent_program_for_candidate', [])
    for c, a, b, e in zip(cands, r1, r2, r3, strict=True):
        parent = parents[c.idx] if c.idx < len(parents) else None
        parent_text = ','.join(str(p) for p in parent if p is not None) if parent else '-'
        print(
            f'   {c.idx:>4} {parent_text or "-":>7} {c.v01:>6.3f} {a:>4}   {c.v02:>6.3f} {b:>4}   {c.v02_balanced:>6.3f} {e:>4}'
            f'   {c.accuracy:>6.3f} {c.recall:>6.3f} {c.specificity:>6.3f} {c.fp:>3} {c.fn:>3}'
        )
    for name in ('v01', 'v02', 'v02_balanced'):
        values = [getattr(c, name) for c in cands]
        best = _first_best(values)
        ties = [c.idx for c in cands if abs(values[c.idx] - values[best]) < 1e-9]
        print(f'   selected by {name:<12}: prog {best} (acc {cands[best].accuracy:.3f}, recall {cands[best].recall:.3f}); tied at top: {ties}')
    print('   minibatch accept/reject (GEPA accepts when the new minibatch sum is higher):')
    _minibatch_changes(run_dir, train_gold)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description='Rescore finished GEPA runs with metric v02.')
    parser.add_argument('run_dirs', nargs='+', type=Path)
    for run_dir in parser.parse_args().run_dirs:
        rescore_run(run_dir)


if __name__ == '__main__':
    main()
