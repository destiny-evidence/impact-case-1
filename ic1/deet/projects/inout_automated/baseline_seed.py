"""
Baseline check of the seed prompt on the full development set (no optimisation).

Classifies every development document with the student LM (configs/student.yaml) and the
seed prompt (configs/seed_prompt_*.yaml), scores each decision with the
optimisation metric (configs/optimisation.yaml: metric), and writes one csv row per document
plus a summary csv of the key figures.

Each call writes its own folder, baseline/seed_baseline_<timestamp>/, containing:
  - a snapshot of configs/student.yaml (student.yaml)
  - a snapshot of the seed prompt named in configs/optimisation.yaml (by its file name)
  - a snapshot of the metric named in configs/optimisation.yaml (metric/)
  - the document csv and the summary csv, both named seed_baseline_<timestamp>[_summary].csv
  - token_usage.json, the student LM tokens and cost, as written by a real optimisation run

Document csv columns:
  0 document_id     deet document ID
  1 gold_standard   adjudicated label, true = INCLUDE
  2 student_decision student LM decision, true = INCLUDE; empty if the output did not parse
  3 correct         true if gold_standard == student_decision
  4 outcome         TP, TN, FP, FN, or unparseable
  5 metric_score    optimisation metric score for the document
  6 metric_feedback feedback text from the metric

Summary csv: one key figure per row, with a short definition.

Run from the repo root:

    uv run --extra deet python ic1/deet/projects/inout_automated/baseline_seed.py
    uv run --extra deet python ic1/deet/projects/inout_automated/baseline_seed.py --dry-run
"""

import csv
import json
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from deet.data_models.enums import EvaluationStrategyName
from deet.data_models.evaluation_strategies.dev_val_test import DevValTestEvaluationStage
from deet.data_models.project import DeetProject
from deet.extractors.base_extractor import DataExtractionConfig
from deet.extractors.cli_helpers import prepare_documents
from deet.optimisers.config import OptimisationConfig, SeedPrompt
from deet.optimisers.dspy_setup import build_task_lm, require_dspy
from deet.optimisers.examples import build_examples
from deet.optimisers.metrics import get_metric, snapshot_metric
from deet.optimisers.program import SCREENING_FIELD_NAME, build_program
from deet.optimisers.usage import UsageMonitor, set_active_monitor
from ic1.deet.projects.inout_automated.metric.metric_best_balance import parse_decision

PROJECT_DIR = Path(__file__).resolve().parent
STUDENT_CONFIG_PATH = PROJECT_DIR / 'configs' / 'student.yaml'
OPTIMISATION_CONFIG_PATH = PROJECT_DIR / 'configs' / 'optimisation.yaml'
BASELINE_DIR = PROJECT_DIR / 'baseline'

DOCUMENT_HEADER = ['document_id', 'gold_standard', 'student_decision', 'correct', 'outcome', 'metric_score', 'metric_feedback']
SUMMARY_HEADER = ['figure', 'value', 'definition']

app = typer.Typer(help=__doc__, add_completion=False)


@dataclass
class Record:
    """One classified document."""

    document_id: int | None
    gold: bool | None
    student: bool | None
    correct: bool
    outcome: str
    score: float
    feedback: str


def outcome_of(gold: bool | None, student: bool | None) -> str:
    """Confusion-matrix cell for one decision. A decision that did not parse is 'unparseable'."""
    if student is None or gold is None:
        return 'unparseable'
    if gold:
        return 'TP' if student else 'FN'
    return 'FP' if student else 'TN'


def classify_one(example: Any, program: Any, task_lm: Any, metric: Any) -> Record:  # noqa: ANN401
    """Run the student on one example and score the decision with the metric."""
    dspy = require_dspy()
    doc_id = example.get('document_id')
    gold = parse_decision(example.get(SCREENING_FIELD_NAME))
    try:
        with dspy.context(lm=task_lm):
            pred = program(context=example.context)
    except Exception as e:  # noqa: BLE001 - one failed call must not stop the baseline
        return Record(doc_id, gold, None, False, outcome_of(gold, None), 0.0, f'Student LM call failed: {e}'.replace('\n', ' '))

    result = metric(example, pred)
    student = parse_decision(getattr(pred, SCREENING_FIELD_NAME, None))
    correct = student is not None and student == gold
    return Record(doc_id, gold, student, correct, outcome_of(gold, student), float(result.score), str(result.feedback).replace('\r', ' '))


def _bool_cell(value: bool | None) -> str:
    return '' if value is None else ('true' if value else 'false')


def write_documents_csv(records: Sequence[Record], path: Path) -> None:
    """Write the header and one row per record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(DOCUMENT_HEADER)
        for r in records:
            writer.writerow(
                [
                    '' if r.document_id is None else r.document_id,
                    _bool_cell(r.gold),
                    _bool_cell(r.student),
                    _bool_cell(r.correct),
                    r.outcome,
                    f'{r.score:.4f}',
                    r.feedback,
                ]
            )


def _ratio(num: int, den: int) -> str:
    return f'{num / den:.4f}' if den else ''


def _fbeta(tp: int, fp: int, fn: int, beta: int) -> str:
    """F-beta from counts: (1 + b^2) TP / ((1 + b^2) TP + b^2 FN + FP)."""
    b2 = beta * beta
    return _ratio((1 + b2) * tp, (1 + b2) * tp + b2 * fn + fp)


def summary_rows(records: Sequence[Record], model: str, seed_prompt_path: str, usage: dict[str, Any]) -> list[list[str]]:
    """The key figures, one per row: figure, value, definition. ``usage`` is the student totals from UsageMonitor."""
    n = len(records)
    count = {k: sum(r.outcome == k for r in records) for k in ('TP', 'TN', 'FP', 'FN', 'unparseable')}
    tp, tn, fp, fn = count['TP'], count['TN'], count['FP'], count['FN']
    rows: list[list[str]] = [
        ['documents', str(n), 'development documents classified'],
        ['student model', model, 'model in configs/student.yaml'],
        ['seed prompt', seed_prompt_path, 'seed_prompt_path in configs/optimisation.yaml'],
        ['student cost USD', f'{usage.get("cost", 0):.4f}', 'response cost of the student LM calls (litellm price map); cache hits cost 0'],
        ['student calls', str(usage.get('calls', 0)), 'student LM calls made (cache hits excluded)'],
        ['student prompt tokens', str(usage.get('prompt_tokens', 0)), 'prompt tokens of the student LM calls'],
        ['student completion tokens', str(usage.get('completion_tokens', 0)), 'completion tokens of the student LM calls'],
        ['average correct', f'{sum(r.correct for r in records) / n:.4f}', 'share of documents where student decision equals gold'],
        ['average metric score', f'{sum(r.score for r in records) / n:.4f}', 'mean optimisation metric score over all documents'],
        ['precision', _ratio(tp, tp + fp), 'TP / (TP + FP): share of INCLUDE decisions that are correct'],
        ['recall', _ratio(tp, tp + fn), 'TP / (TP + FN): share of gold INCLUDEs found'],
        ['F1', _fbeta(tp, fp, fn, 1), 'harmonic mean of precision and recall (F-beta, beta = 1)'],
        ['F2', _fbeta(tp, fp, fn, 2), 'F-beta with beta = 2: recall weighted twice as much as precision'],
        ['#TP', str(tp), 'documents with gold include and student include'],
        ['#TN', str(tn), 'documents with gold exclude and student exclude'],
        ['#FP', str(fp), 'documents with gold exclude and student include'],
        ['#FN', str(fn), 'documents with gold include and student exclude'],
        ['#unparseable', str(count['unparseable']), 'documents with no parseable student decision (counted in no cell above)'],
    ]
    return rows


def write_summary_csv(records: Sequence[Record], path: Path, model: str, seed_prompt_path: str, usage: dict[str, Any]) -> None:
    """Write the key-figures csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(SUMMARY_HEADER)
        writer.writerows(summary_rows(records, model, seed_prompt_path, usage))


def print_summary(rows: Sequence[Sequence[str]]) -> None:
    """Print the key figures."""
    for figure, value, _ in rows:
        typer.echo(f'{figure:<22}{value}')


@app.command()
def main(
    output_dir: Annotated[
        Path | None,
        typer.Option(help='Folder to create the run folder in. Default: baseline/ in the project.'),
    ] = None,
    dry_run: Annotated[bool, typer.Option(help='Load the inputs and build the examples, then stop before any LM call.')] = False,
) -> None:
    """Classify the development set with the seed prompt, score it with the metric and save the run folder."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    # A relative --output-dir is relative to where the command was run, so resolve it before changing directory.
    if output_dir is not None:
        output_dir = output_dir.resolve()
    # The seed and metric paths resolve against the project directory, as in run_optimisation.py.
    os.chdir(PROJECT_DIR)

    student = DataExtractionConfig.from_yaml(STUDENT_CONFIG_PATH)
    optimisation = OptimisationConfig.from_yaml(OPTIMISATION_CONFIG_PATH)
    if optimisation.seed_prompt_path is None or optimisation.attribute_id is None or not optimisation.screening:
        typer.secho('optimisation.yaml must set seed_prompt_path, attribute_id and screening: true.', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    seed = SeedPrompt.from_yaml(PROJECT_DIR / optimisation.seed_prompt_path)
    metric = get_metric(optimisation.metric)

    deet_project = DeetProject.load(project_dir=PROJECT_DIR)
    strategy = deet_project.load_evaluation_strategy()
    if strategy.name != EvaluationStrategyName.DEV_VAL_TEST or strategy.splits.current_stage != DevValTestEvaluationStage.DEVELOPMENT:
        typer.secho('The baseline runs on the development stage of dev_val_test only.', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    dev_ids = list(strategy.get_active_ids(deet_project))

    processed = deet_project.process_data()
    selected = [a for a in processed.attributes if a.attribute_id == optimisation.attribute_id]
    if not selected:
        typer.secho(f'Attribute {optimisation.attribute_id} not found in the gold standard data.', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    processed.attributes = selected
    processed.filter_documents_by_ids(dev_ids)
    documents, _ = prepare_documents(
        processed.documents,
        student,
        linked_document_path=deet_project.linked_documents_path,
        pdf_dir=deet_project.pdf_dir_abspath,
        link_map_path=deet_project.link_map_path,
    )
    examples = build_examples(processed, documents, processed.attributes, student.default_context_type, screening=True)
    ordered = [examples[i] for i in dev_ids if i in examples]
    missing = [i for i in dev_ids if i not in examples]

    typer.echo(f'Student LM: {student.provider}/{student.model}  max_workers: {student.max_workers}')
    typer.echo(f'Metric: {optimisation.metric}  attribute_id: {optimisation.attribute_id}')
    typer.echo(f'Seed prompt: {optimisation.seed_prompt_path}  ({len(seed.instructions)} chars)')
    typer.echo(f'Development ids: {len(dev_ids)}  examples: {len(ordered)}  without gold/context: {len(missing)}')
    if missing:
        typer.secho(f'Skipped ids: {missing}', fg=typer.colors.YELLOW)
    if dry_run:
        typer.echo('Dry run: inputs loaded, nothing classified.')
        return

    run_dir = (output_dir or BASELINE_DIR) / f'seed_baseline_{timestamp}'
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(STUDENT_CONFIG_PATH, run_dir / 'student.yaml')
    shutil.copy2(PROJECT_DIR / optimisation.seed_prompt_path, run_dir / optimisation.seed_prompt_path.name)
    snapshot_metric(optimisation.metric, run_dir / 'metric')
    typer.echo(f'Run folder: {run_dir}')

    program = build_program(processed.attributes, seed.instructions, screening=True)
    # Same cost tracking as a real optimisation run: the monitor is attached to the student LM by build_task_lm.
    monitor = UsageMonitor()
    monitor.phase = 'baseline'
    set_active_monitor(monitor)
    try:
        task_lm = build_task_lm(student)

        typer.echo(f'Classifying {len(ordered)} documents...')
        with ThreadPoolExecutor(max_workers=student.max_workers) as pool:
            futures = [pool.submit(classify_one, ex, program, task_lm, metric) for ex in ordered]
            records: list[Record] = []
            for i, future in enumerate(futures, start=1):
                records.append(future.result())
                if i % 25 == 0 or i == len(futures):
                    typer.echo(f'  {i}/{len(futures)}')
    finally:
        set_active_monitor(None)

    usage_data = monitor.to_dict()
    (run_dir / 'token_usage.json').write_text(json.dumps(usage_data, indent=2, default=str), encoding='utf-8')
    usage = usage_data['totals'].get('student', {})

    doc_path = run_dir / f'seed_baseline_{timestamp}.csv'
    summary_path = doc_path.with_name(f'{doc_path.stem}_summary.csv')
    write_documents_csv(records, doc_path)
    seed_path = optimisation.seed_prompt_path.as_posix()
    write_summary_csv(records, summary_path, student.model, seed_path, usage)
    print_summary(summary_rows(records, student.model, seed_path, usage))
    typer.echo(f'Student LM cost: ${usage.get("cost", 0):.4f}  ({usage.get("calls", 0)} calls, cache hits excluded)')
    if usage.get('unpriced_calls'):
        typer.secho(f'{usage["unpriced_calls"]} LM calls had no cost reported, so the cost is incomplete.', fg=typer.colors.YELLOW)
    typer.echo(f'Saved: {doc_path}')
    typer.echo(f'Saved: {summary_path}')
    typer.echo(f'Saved: {run_dir / "token_usage.json"}')


if __name__ == '__main__':
    app()
