"""
Offline replay of the screening metric over existing inout runs. No LLM calls.

    uv run --all-extras python -m ic1.deet.projects.inout_automated.metric.replay RUN_DIR [RUN_DIR ...] [--attribute-id 5]

Each RUN_DIR is a folder under ic1/deet/projects/inout/data-extraction-experiments. Only its
goldstandard_llm_comparison.csv is read. For every row of the chosen attribute whose document is in
the development split, the metric scores the LLM decision and reasoning against the human label.
Per-record scores go to metric_replay/<run>.csv; a summary is printed to stdout.
"""

import argparse
import csv
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from deet.optimisers.dspy_setup import require_dspy

from .checks import run_checks
from .flags import PROJECT_DIR, gold_standard_path
from .record import build_record
from .metric_best_balance import WEIGHTS, _reasoning_text, parse_decision, screening_metric

INOUT_DIR = PROJECT_DIR.parent / 'inout'
EXPERIMENTS_DIR = INOUT_DIR / 'data-extraction-experiments'
SPLITS_PATH = PROJECT_DIR / 'evaluation_splits.json'
OUTPUT_DIR = PROJECT_DIR / 'metric_replay'
LINK_LEVELS = ('mitigation', 'tight', 'loose', 'none')
OUTCOMES = ('TRUE POSITIVE', 'TRUE NEGATIVE', 'FALSE POSITIVE', 'FALSE NEGATIVE')
SHORT_OUTCOMES = {'TRUE POSITIVE': 'TP', 'TRUE NEGATIVE': 'TN', 'FALSE POSITIVE': 'FP', 'FALSE NEGATIVE': 'FN'}


@dataclass
class Replayed:
    """One scored record, as written to the replay csv and summarised on stdout."""

    document_id: int
    gold: bool
    pred: bool | None
    outcome: str
    score: float
    link_level: str
    background_only: bool
    climate: set[str]
    health: set[str]
    check_scores: dict[str, float | None]
    feedback: str
    row: dict[str, object]


def _dev_ids() -> set[int]:
    return {int(doc_id) for doc_id in json.loads(SPLITS_PATH.read_text(encoding='utf-8'))['development_ids']}


def _abstracts() -> dict[str, str]:
    """Abstract by NACSOS external id, read from the gold csv."""
    with gold_standard_path().open(encoding='utf-8', newline='') as f:
        return {row['document_id']: row['abstract'] for row in csv.DictReader(f)}


def _rounded(score: float | None) -> float | str:
    return '' if score is None else round(score, 4)


def _outcome(decision: bool | None, gold: bool | None) -> str:
    if decision is None or gold is None:
        return 'INVALID'
    if decision and gold:
        return 'TRUE POSITIVE'
    if not decision and not gold:
        return 'TRUE NEGATIVE'
    return 'FALSE POSITIVE' if decision else 'FALSE NEGATIVE'


def _replay_row(row: dict[str, str], attribute_key: str, abstract: str) -> Replayed:
    dspy = require_dspy()
    document_id = int(row['document_id'])
    example = dspy.Example(
        context=abstract,
        document_id=document_id,
        **{attribute_key: row['human_extraction']},
    ).with_inputs('context')
    prediction = dspy.Prediction(**{attribute_key: row['llm_extraction']}, reasoning=row['llm_reasoning'])
    result = screening_metric(example, prediction)

    gold = parse_decision(row['human_extraction'])
    decision = parse_decision(row['llm_extraction'])
    rec = build_record(abstract, document_id)
    checks = run_checks(rec, decision, _reasoning_text(prediction)) if decision is not None else []
    check_scores = {check.name: check.score for check in checks}
    outcome = _outcome(decision, gold)
    return Replayed(
        document_id=document_id,
        gold=bool(gold),
        pred=decision,
        outcome=outcome,
        score=float(result.score),
        link_level=rec.link_level,
        background_only=rec.background_only,
        climate=rec.climate,
        health=rec.health,
        check_scores=check_scores,
        feedback=str(result.feedback),
        row={
            'document_id': document_id,
            'gold': row['human_extraction'],
            'pred': row['llm_extraction'],
            'outcome': outcome,
            'score': round(float(result.score), 4),
            'link_level': rec.link_level,
            'background_only': rec.background_only,
            'thin': rec.thin,
            'neutral': rec.neutral,
            'traps': ';'.join(sorted(rec.traps)),
            **{name: _rounded(check_scores.get(name)) for name in WEIGHTS},
            'feedback': result.feedback,
        },
    )


def _write_csv(replayed: list[Replayed], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(replayed[0].row) if replayed else []
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(r.row for r in replayed)


def _print_summary(replayed: list[Replayed]) -> None:
    print('\n1. Mean score by outcome')
    for outcome in OUTCOMES:
        scores = [r.score for r in replayed if r.outcome == outcome]
        mean = f'{statistics.fmean(scores):.3f}' if scores else 'n/a'
        print(f'   {SHORT_OUTCOMES[outcome]}: n={len(scores)} mean={mean}')
    print(f'   n={len(replayed)} total')

    print('\n2. Link level x gold label')
    crosstab = Counter((r.link_level, 'INCLUDE' if r.gold else 'EXCLUDE') for r in replayed)
    print(f'   {"link_level":<12}{"INCLUDE":>9}{"EXCLUDE":>9}')
    for level in LINK_LEVELS:
        print(f'   {level:<12}{crosstab[(level, "INCLUDE")]:>9}{crosstab[(level, "EXCLUDE")]:>9}')

    print('\n3. Lexicon coverage (share with non-empty climate and health sets)')
    for label, gold in (('gold INCLUDE', True), ('gold EXCLUDE', False)):
        group = [r for r in replayed if r.gold == gold]
        covered = [r for r in group if r.climate and r.health]
        share = f'{len(covered) / len(group):.1%}' if group else 'n/a'
        print(f'   {label}: {len(covered)}/{len(group)} = {share}')

    print('\n4. Check fire rate (score < 1) over scored records, correct vs wrong')
    correct = [r for r in replayed if r.outcome in ('TRUE POSITIVE', 'TRUE NEGATIVE')]
    wrong = [r for r in replayed if r.outcome in ('FALSE POSITIVE', 'FALSE NEGATIVE')]
    for name in WEIGHTS:
        parts = []
        for label, group in (('correct', correct), ('wrong', wrong)):
            scored = [score for r in group if (score := r.check_scores.get(name)) is not None]
            fired = sum(s < 1 for s in scored)
            parts.append(f'{label} {fired}/{len(scored)}' + (f' ({fired / len(scored):.0%})' if scored else ''))
        print(f'   {name:<18} ' + '   '.join(parts))

    print('\n5. Example feedback')
    for outcome in ('FALSE NEGATIVE', 'FALSE POSITIVE', 'TRUE POSITIVE'):
        example = next((r for r in replayed if r.outcome == outcome), None)
        print(f'\n   [{SHORT_OUTCOMES[outcome]}] document_id={example.document_id}' if example else f'\n   [{SHORT_OUTCOMES[outcome]}] none in this run')
        if example:
            print('   ' + example.feedback.replace('\n', '\n   '))


def replay_run(run_dir: Path, attribute_id: int, dev_ids: set[int], abstracts: dict[str, str]) -> None:
    """Score one run's rows for one attribute, write the csv and print the summary."""
    comparison = run_dir / 'goldstandard_llm_comparison.csv'
    if not comparison.exists():
        print(f'{run_dir.name}: no goldstandard_llm_comparison.csv, skipped.')
        return
    with comparison.open(encoding='utf-8', newline='') as f:
        all_rows = list(csv.DictReader(f))
    attribute_rows = [r for r in all_rows if int(r['attribute_id']) == attribute_id]
    kept = [r for r in attribute_rows if int(r['document_id']) in dev_ids]
    labels = sorted({r['attribute_label'] for r in attribute_rows})
    print(f'\n==== {run_dir.name}')
    print(f'attribute_id={attribute_id} labels={labels}')
    print(f'rows for attribute: {len(attribute_rows)}; kept (development split): {len(kept)}')
    if not kept:
        print('No rows to replay for this attribute.')
        return

    attribute_key = f'attribute_{attribute_id}'
    replayed: list[Replayed] = []
    missing_abstract = 0
    for row in kept:
        abstract = abstracts.get(row['external_id'])
        if abstract is None:
            missing_abstract += 1
            continue
        replayed.append(_replay_row(row, attribute_key, abstract))
    if missing_abstract:
        print(f'{missing_abstract} rows had no abstract in the gold csv and were skipped.')

    output = OUTPUT_DIR / f'{run_dir.name}.csv'
    _write_csv(replayed, output)
    print(f'wrote {output.relative_to(PROJECT_DIR)} ({len(replayed)} rows)')
    _print_summary(replayed)


def _resolve_run(name: str) -> Path:
    path = Path(name)
    if path.exists():
        return path
    return EXPERIMENTS_DIR / name


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description='Replay the screening metric over existing inout runs.')
    parser.add_argument('run_dirs', nargs='+', help='Run folders (or names under data-extraction-experiments).')
    parser.add_argument('--attribute-id', type=int, default=5, help='Attribute id to replay (default 5).')
    args = parser.parse_args()

    dev_ids = _dev_ids()
    print(f'development split: {len(dev_ids)} ids')
    abstracts = _abstracts()
    for name in args.run_dirs:
        replay_run(_resolve_run(name), args.attribute_id, dev_ids, abstracts)


if __name__ == '__main__':
    main()
