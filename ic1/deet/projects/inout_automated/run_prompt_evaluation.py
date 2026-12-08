"""
Evaluate one prompt with the student LM against the gold standard. No metric, no optimisation.

The prompt is given as a (source, candidate_id) tuple, in one of two ways:
  - source is a yaml file with the prompt (SeedPrompt), a file name inside inout_automated/configs/
    (or an absolute path). candidate_id is ignored; use 0.
  - source is an experiment run: its timestamp (e.g. 2026-12-08_09-18-43) or its full folder
    name under data-extraction-experiments/. candidate_id is the candidate index in
    gepa_logs/candidates.json of that run.

Settings: configs/student.yaml (student LM) and configs/evaluation.yaml (attribute, stage).
The documents are the active ids of the chosen dev_val_test stage (evaluation.yaml: stage).

Each evaluation writes its own folder, evaluation/prompt_eval_<timestamp>_<label>/, containing:
  - a snapshot of configs/student.yaml (student.yaml) and configs/evaluation.yaml (evaluation.yaml)
  - the prompt: a copy of the yaml, or candidate_<id>.yaml built from the run's candidates.json
    (its source field names the run folder and candidate ID)
  - the document csv and the summary csv, both named evaluation_<timestamp>[_summary].csv
  - token_usage.json, the student LM tokens and cost

Document csv columns:
  0 document_id     deet document ID
  1 gold_standard   adjudicated label, true = INCLUDE
  2 student_decision student LM decision, true = INCLUDE; empty if the output did not parse
  3 correct         true if gold_standard == student_decision
  4 outcome         TP, TN, FP, FN, or unparseable
  5 error           empty, or the error message if the student LM call failed

Summary csv: one key figure per row, with a short definition.

Batch mode takes a yaml file with a list of [source, candidate_id] pairs and runs one evaluation
process per pair, --max-parallel at a time. Each process also runs its own student LM threads
(max_workers in student.yaml), so the number of concurrent LM calls is max-parallel times that.

Run from the repo root:

    uv run --extra deet python ic1/deet/projects/inout_automated/run_prompt_evaluation.py --source seed_prompt_naive.yaml
    uv run --extra deet python ic1/deet/projects/inout_automated/run_prompt_evaluation.py --source 2026-12-08_09-18-43 --candidate-id 3
    uv run --extra deet python ic1/deet/projects/inout_automated/run_prompt_evaluation.py --batch-file batch.yaml --max-parallel 2
    uv run --extra deet python ic1/deet/projects/inout_automated/run_prompt_evaluation.py --source seed_prompt_naive.yaml --dry-run
"""

import csv
import json
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
import yaml
from deet.data_models.enums import EvaluationStrategyName
from deet.data_models.project import DeetProject
from deet.extractors.base_extractor import DataExtractionConfig
from deet.extractors.cli_helpers import prepare_documents
from deet.optimisers.config import SeedPrompt
from deet.optimisers.dspy_setup import build_task_lm, require_dspy
from deet.optimisers.examples import build_examples
from deet.optimisers.program import SCREENING_FIELD_NAME, build_program
from deet.optimisers.usage import UsageMonitor, set_active_monitor
from pydantic import BaseModel

PROJECT_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = PROJECT_DIR / 'configs'
STUDENT_CONFIG_PATH = PROJECT_DIR / 'configs' / 'student.yaml'
EVALUATION_CONFIG_PATH = PROJECT_DIR / 'configs' / 'evaluation.yaml'
EXPERIMENTS_DIR = PROJECT_DIR / 'data-extraction-experiments'
EVALUATION_DIR = PROJECT_DIR / 'evaluation'

PROMPT_YAML_SUFFIXES = ('.yaml', '.yml')
CANDIDATES_PATH = Path('gepa_logs') / 'candidates.json'
CANDIDATE_TEXT_KEY = 'extract.predict'
STAGE_FIELDS = {'development': 'development_ids', 'validation': 'validation_ids', 'test': 'test_ids'}
OUTCOMES = ('TP', 'TN', 'FP', 'FN', 'unparseable')

DOCUMENT_HEADER = ['document_id', 'gold_standard', 'student_decision', 'correct', 'outcome', 'error']
SUMMARY_HEADER = ['figure', 'value', 'definition']

_TRUE_VALUES = {'true', 'include', 'yes', '1'}
_FALSE_VALUES = {'false', 'exclude', 'no', '0'}

app = typer.Typer(help=__doc__, add_completion=False)


class EvaluationError(Exception):
    """A problem with the inputs that the user has to fix."""


class EvaluationConfig(BaseModel):
    """Settings for one evaluation run (configs/evaluation.yaml)."""

    attribute_id: int
    screening: Literal[True]
    stage: Literal['development', 'validation', 'test'] = 'development'

    @classmethod
    def from_yaml(cls, path: Path) -> 'EvaluationConfig':
        """Load the evaluation config from a yaml file."""
        return cls.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))


@dataclass(frozen=True)
class ResolvedPrompt:
    """The prompt text and where it came from."""

    instructions: str
    label: str  # part of the run folder name
    description: str  # written to the summary
    yaml_path: Path | None  # set when the prompt came from a yaml file
    candidate_id: int | None  # set when the prompt came from an experiment run


@dataclass
class Record:
    """One classified document."""

    document_id: int | None
    gold: bool | None
    student: bool | None
    correct: bool
    outcome: str
    error: str


@dataclass
class EvaluationResult:
    """What a finished evaluation reports back. ``run_dir`` is empty on a dry run."""

    run_dir: str
    figures: dict[str, str]


@dataclass
class JobOutcome:
    """The result of one batch job, or the error that stopped it."""

    source: str
    candidate_id: int
    run_dir: str = ''
    figures: dict[str, str] = field(default_factory=dict)
    error: str = ''


def _display_path(path: Path) -> str:
    """Show a path relative to the project if it is inside it."""
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


def parse_decision(value: object) -> bool | None:
    """Read a decision. Bools are used as they are; 0 and 1 map to False and True; strings are matched case-insensitively. Anything else is None."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in _TRUE_VALUES:
            return True
        if normalised in _FALSE_VALUES:
            return False
    return None


def normalise_source(source: str) -> str:
    """
    Make a yaml prompt path absolute.

    A relative path is built inside the configs folder (inout_automated/configs/), so a bare
    file name such as seed_prompt_naive.yaml works from any folder. An absolute path is used as it is.
    Run names pass through unchanged. Call this before the working directory changes.
    """
    if not source.lower().endswith(PROMPT_YAML_SUFFIXES):
        return source
    given = Path(source)
    path = given if given.is_absolute() else CONFIGS_DIR / given
    if not path.is_file():
        msg = f'Prompt yaml not found: {path}'
        raise EvaluationError(msg)
    return str(path.resolve())


def find_run_dir(name: str) -> Path:
    """Find the experiment run folder whose name is ``name`` or starts with it (the timestamp)."""
    runs = [p for p in EXPERIMENTS_DIR.iterdir() if p.is_dir()] if EXPERIMENTS_DIR.is_dir() else []
    exact = [p for p in runs if p.name == name]
    matches = exact or [p for p in runs if p.name.startswith(name)]
    if len(matches) != 1:
        found = ', '.join(p.name for p in matches) or 'none'
        msg = f'Expected one experiment run in {EXPERIMENTS_DIR} starting with {name!r}, found: {found}.'
        raise EvaluationError(msg)
    return matches[0]


def load_candidates(run_dir: Path) -> list[Any]:
    """Read the candidates of an experiment run from gepa_logs/candidates.json."""
    path = run_dir / CANDIDATES_PATH
    if not path.is_file():
        msg = f'No candidates file in the run: {path}'
        raise EvaluationError(msg)
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        msg = f'{path} does not hold a list of candidates.'
        raise EvaluationError(msg)
    return data


def resolve_prompt(source: str, candidate_id: int) -> ResolvedPrompt:
    """Read the prompt from a yaml file, or from a candidate of an experiment run."""
    if source.lower().endswith(PROMPT_YAML_SUFFIXES):
        path = Path(source)
        seed = SeedPrompt.from_yaml(path)
        return ResolvedPrompt(
            instructions=seed.instructions,
            label=path.stem,
            description=_display_path(path),
            yaml_path=path,
            candidate_id=None,
        )

    run_dir = find_run_dir(source)
    candidates = load_candidates(run_dir)
    if not 0 <= candidate_id < len(candidates):
        msg = f'Candidate {candidate_id} is not in {run_dir.name}: it has {len(candidates)} candidates (0 to {len(candidates) - 1}).'
        raise EvaluationError(msg)
    entry = candidates[candidate_id]
    text = entry.get(CANDIDATE_TEXT_KEY) if isinstance(entry, dict) else None
    if not isinstance(text, str):
        msg = f'Candidate {candidate_id} in {run_dir.name} has no "{CANDIDATE_TEXT_KEY}" text.'
        raise EvaluationError(msg)
    return ResolvedPrompt(
        instructions=text,
        label=f'cand{candidate_id}_{run_dir.name[:19]}',  # the timestamp part of the run folder name
        description=f'{run_dir.name} candidate {candidate_id}',
        yaml_path=None,
        candidate_id=candidate_id,
    )


def snapshot_prompt(prompt: ResolvedPrompt, run_dir: Path) -> None:
    """Copy the prompt yaml, or write it from the candidate with the run folder and candidate ID as source."""
    if prompt.yaml_path is not None:
        shutil.copy2(prompt.yaml_path, run_dir / prompt.yaml_path.name)
        return
    SeedPrompt(instructions=prompt.instructions, source=prompt.description).to_yaml(run_dir / f'candidate_{prompt.candidate_id}.yaml')


def outcome_of(gold: bool | None, student: bool | None) -> str:
    """Confusion-matrix cell for one decision. A decision that did not parse is 'unparseable'."""
    if student is None or gold is None:
        return 'unparseable'
    if gold:
        return 'TP' if student else 'FN'
    return 'FP' if student else 'TN'


def classify_one(example: Any, program: Any, task_lm: Any) -> Record:  # noqa: ANN401
    """Run the student on one example and compare the decision with the gold standard."""
    dspy = require_dspy()
    doc_id = example.get('document_id')
    gold = parse_decision(example.get(SCREENING_FIELD_NAME))
    try:
        with dspy.context(lm=task_lm):
            pred = program(context=example.context)
    except Exception as e:  # noqa: BLE001 - one failed call must not stop the evaluation
        return Record(doc_id, gold, None, False, outcome_of(gold, None), ' '.join(f'Student LM call failed: {e}'.split()))

    student = parse_decision(getattr(pred, SCREENING_FIELD_NAME, None))
    correct = student is not None and student == gold
    return Record(doc_id, gold, student, correct, outcome_of(gold, student), '')


def _bool_cell(value: bool | None) -> str:
    return '' if value is None else ('true' if value else 'false')


def write_documents_csv(records: Sequence[Record], path: Path) -> None:
    """Write the header and one row per record."""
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
                    r.error,
                ]
            )


def _ratio(num: int, den: int) -> str:
    return f'{num / den:.4f}' if den else ''


def _fbeta(tp: int, fp: int, fn: int, beta: int) -> str:
    """F-beta from counts: (1 + b^2) TP / ((1 + b^2) TP + b^2 FN + FP)."""
    b2 = beta * beta
    return _ratio((1 + b2) * tp, (1 + b2) * tp + b2 * fn + fp)


def summary_rows(records: Sequence[Record], model: str, prompt_source: str, stage: str, usage: dict[str, Any]) -> list[list[str]]:
    """The key figures, one per row: figure, value, definition. ``usage`` is the student totals from UsageMonitor."""
    n = len(records)
    count = {k: sum(r.outcome == k for r in records) for k in OUTCOMES}
    tp, tn, fp, fn = count['TP'], count['TN'], count['FP'], count['FN']
    return [
        ['documents', str(n), f'documents in the {stage} stage with a gold standard and a context'],
        ['evaluation stage', stage, 'dev_val_test stage of the documents (stage in configs/evaluation.yaml)'],
        ['student model', model, 'model in configs/student.yaml'],
        ['prompt source', prompt_source, 'prompt yaml, or experiment run folder and candidate ID'],
        ['student cost USD', f'{usage.get("cost", 0):.4f}', 'response cost of the student LM calls (litellm price map); cache hits cost 0'],
        ['student calls', str(usage.get('calls', 0)), 'student LM calls made (cache hits excluded)'],
        ['student prompt tokens', str(usage.get('prompt_tokens', 0)), 'prompt tokens of the student LM calls'],
        ['student completion tokens', str(usage.get('completion_tokens', 0)), 'completion tokens of the student LM calls'],
        ['average correct', f'{sum(r.correct for r in records) / n:.4f}', 'share of documents where student decision equals gold (accuracy)'],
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


def write_summary_csv(rows: Sequence[Sequence[str]], path: Path) -> None:
    """Write the key-figures csv."""
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(SUMMARY_HEADER)
        writer.writerows(rows)


def print_summary(rows: Sequence[Sequence[str]]) -> None:
    """Print the key figures."""
    for figure, value, _ in rows:
        typer.echo(f'{figure:<22}{value}')


def evaluate(source: str, candidate_id: int, output_dir: Path, *, dry_run: bool, tag: str = '') -> EvaluationResult:
    """
    Classify one stage with one prompt and save the run folder.

    ``source`` must come from ``normalise_source``. ``tag`` prefixes the progress lines in batch mode.
    """

    def say(message: str) -> None:
        typer.echo(f'[{tag}] {message}' if tag else message)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    prompt = resolve_prompt(source, candidate_id)
    if prompt.yaml_path is not None and candidate_id != 0:
        say('candidate_id is ignored for a yaml prompt; pass 0.')
    # Relative paths in the project resolve against the project directory, as in baseline_seed.py.
    os.chdir(PROJECT_DIR)

    student = DataExtractionConfig.from_yaml(STUDENT_CONFIG_PATH)
    evaluation = EvaluationConfig.from_yaml(EVALUATION_CONFIG_PATH)

    deet_project = DeetProject.load(project_dir=PROJECT_DIR)
    strategy = deet_project.load_evaluation_strategy()
    if strategy.name != EvaluationStrategyName.DEV_VAL_TEST:
        msg = 'The evaluation runs on a dev_val_test project only.'
        raise EvaluationError(msg)
    stage_ids = list(getattr(strategy.splits, STAGE_FIELDS[evaluation.stage]))

    processed = deet_project.process_data()
    selected = [a for a in processed.attributes if a.attribute_id == evaluation.attribute_id]
    if not selected:
        msg = f'Attribute {evaluation.attribute_id} not found in the gold standard data.'
        raise EvaluationError(msg)
    processed.attributes = selected
    processed.filter_documents_by_ids(stage_ids)
    documents, _ = prepare_documents(
        processed.documents,
        student,
        linked_document_path=deet_project.linked_documents_path,
        pdf_dir=deet_project.pdf_dir_abspath,
        link_map_path=deet_project.link_map_path,
    )
    examples = build_examples(processed, documents, processed.attributes, student.default_context_type, screening=True)
    ordered = [examples[i] for i in stage_ids if i in examples]
    missing = [i for i in stage_ids if i not in examples]
    if not ordered:
        msg = f'No document in the {evaluation.stage} stage has a gold standard and a context.'
        raise EvaluationError(msg)

    say(f'Student LM: {student.provider}/{student.model}  max_workers: {student.max_workers}')
    say(f'Prompt: {prompt.description}  ({len(prompt.instructions)} chars)')
    say(f'Stage: {evaluation.stage}  attribute_id: {evaluation.attribute_id}')
    say(f'Stage ids: {len(stage_ids)}  examples: {len(ordered)}  without gold/context: {len(missing)}')
    if missing:
        say(f'Skipped ids: {missing}')
    if dry_run:
        say('Dry run: inputs loaded, nothing classified.')
        return EvaluationResult(run_dir='', figures={})

    run_dir = output_dir / f'prompt_eval_{timestamp}_{prompt.label}'
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(STUDENT_CONFIG_PATH, run_dir / 'student.yaml')
    shutil.copy2(EVALUATION_CONFIG_PATH, run_dir / 'evaluation.yaml')
    snapshot_prompt(prompt, run_dir)
    say(f'Run folder: {run_dir}')

    program = build_program(processed.attributes, prompt.instructions, screening=True)
    # Same cost tracking as the optimisation runs: the monitor is attached to the student LM by build_task_lm.
    monitor = UsageMonitor()
    monitor.phase = 'evaluation'
    set_active_monitor(monitor)
    try:
        task_lm = build_task_lm(student)

        say(f'Classifying {len(ordered)} documents...')
        with ThreadPoolExecutor(max_workers=student.max_workers) as pool:
            futures = [pool.submit(classify_one, ex, program, task_lm) for ex in ordered]
            records: list[Record] = []
            for i, future in enumerate(futures, start=1):
                records.append(future.result())
                if i % 25 == 0 or i == len(futures):
                    say(f'  {i}/{len(futures)}')
    finally:
        set_active_monitor(None)

    usage_data = monitor.to_dict()
    (run_dir / 'token_usage.json').write_text(json.dumps(usage_data, indent=2, default=str), encoding='utf-8')
    usage = usage_data['totals'].get('student', {})

    doc_path = run_dir / f'evaluation_{timestamp}.csv'
    summary_path = doc_path.with_name(f'{doc_path.stem}_summary.csv')
    write_documents_csv(records, doc_path)
    rows = summary_rows(records, student.model, prompt.description, evaluation.stage, usage)
    write_summary_csv(rows, summary_path)
    print_summary(rows)
    say(f'Student LM cost: ${usage.get("cost", 0):.4f}  ({usage.get("calls", 0)} calls, cache hits excluded)')
    if usage.get('unpriced_calls'):
        typer.secho(f'{usage["unpriced_calls"]} LM calls had no cost reported, so the cost is incomplete.', fg=typer.colors.YELLOW)
    say(f'Saved: {doc_path}')
    say(f'Saved: {summary_path}')

    return EvaluationResult(run_dir=str(run_dir), figures={row[0]: row[1] for row in rows})


def run_job(source: str, candidate_id: int, output_dir: Path, dry_run: bool, tag: str) -> JobOutcome:  # noqa: FBT001
    """Run one evaluation in a worker process. An error is returned, not raised, so the other jobs carry on."""
    try:
        result = evaluate(source, candidate_id, output_dir, dry_run=dry_run, tag=tag)
    except Exception as e:  # noqa: BLE001 - one failing job must not stop the batch
        return JobOutcome(source=source, candidate_id=candidate_id, error=f'{type(e).__name__}: {e}')
    return JobOutcome(source=source, candidate_id=candidate_id, run_dir=result.run_dir, figures=result.figures)


def load_batch(path: Path) -> list[tuple[str, int]]:
    """Read a yaml list of [source, candidate_id] pairs."""
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(data, list) or not data:
        msg = f'{path} must hold a non-empty list of [source, candidate_id] pairs.'
        raise EvaluationError(msg)
    pairs: list[tuple[str, int]] = []
    for number, item in enumerate(data, start=1):
        valid = (
            isinstance(item, list)
            and len(item) == 2  # noqa: PLR2004
            and isinstance(item[0], str)
            and isinstance(item[1], int)
            and not isinstance(item[1], bool)
        )
        if not valid:
            msg = f'Item {number} of {path} is not a [source, candidate_id] pair: {item!r}'
            raise EvaluationError(msg)
        pairs.append((normalise_source(item[0]), item[1]))
    return pairs


def run_batch(pairs: Sequence[tuple[str, int]], output_dir: Path, *, dry_run: bool, max_parallel: int) -> list[JobOutcome]:
    """Run one evaluation process per pair, at most ``max_parallel`` at a time. Results keep the input order."""
    total = len(pairs)
    outcomes: dict[int, JobOutcome] = {}
    with ProcessPoolExecutor(max_workers=max_parallel) as pool:
        futures = {pool.submit(run_job, source, candidate_id, output_dir, dry_run, f'{i}/{total}'): i for i, (source, candidate_id) in enumerate(pairs)}
        for future in as_completed(futures):
            outcomes[futures[future]] = future.result()
    return [outcomes[i] for i in range(total)]


def print_batch_summary(outcomes: Sequence[JobOutcome]) -> None:
    """One line per job: the key figures, or the error."""
    typer.echo('')
    for number, outcome in enumerate(outcomes, start=1):
        head = f'{number}. {outcome.source} candidate {outcome.candidate_id}'
        if outcome.error:
            typer.secho(f'{head}: FAILED: {outcome.error}', fg=typer.colors.RED)
            continue
        f = outcome.figures
        typer.echo(
            f'{head}: precision {f.get("precision", "")}  recall {f.get("recall", "")}  F1 {f.get("F1", "")}  F2 {f.get("F2", "")}  -> {outcome.run_dir}'
        )


@app.command()
def main(  # noqa: PLR0913
    source: Annotated[
        str | None,
        typer.Option(
            help='Prompt yaml file name in inout_automated/configs/ (or an absolute path), or the timestamp / folder name of an experiment run. Use with --candidate-id.'
        ),
    ] = None,
    candidate_id: Annotated[
        int,
        typer.Option(help='Candidate index in gepa_logs/candidates.json of the run. For a yaml prompt, leave at 0.'),
    ] = 0,
    batch_file: Annotated[
        Path | None,
        typer.Option(help='yaml list of [source, candidate_id] pairs. One evaluation process per pair. Use instead of --source.'),
    ] = None,
    max_parallel: Annotated[int, typer.Option(help='Evaluation processes to run at once in batch mode.', min=1)] = 2,
    output_dir: Annotated[
        Path | None,
        typer.Option(help='Folder to create the run folders in. Default: evaluation/ in the project.'),
    ] = None,
    dry_run: Annotated[bool, typer.Option(help='Load the inputs and build the examples, then stop before any LM call.')] = False,
) -> None:
    """Evaluate one or more prompts with the student LM against the gold standard (precision, recall, F1, F2)."""
    if (source is None) == (batch_file is None):
        typer.secho('Give exactly one of --source or --batch-file.', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    # Relative paths are resolved here, before any working-directory change.
    out = (output_dir or EVALUATION_DIR).resolve()

    try:
        if source is not None:
            result = evaluate(normalise_source(source), candidate_id, out, dry_run=dry_run)
            if result.run_dir:
                typer.echo(f'Saved run folder: {result.run_dir}')
            return
        if batch_file is None:  # unreachable: exactly one input was checked above
            raise typer.Exit(code=1)
        pairs = load_batch(batch_file.resolve())
    except EvaluationError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e

    typer.echo(f'Batch: {len(pairs)} evaluations, {max_parallel} at a time.')
    outcomes = run_batch(pairs, out, dry_run=dry_run, max_parallel=max_parallel)
    print_batch_summary(outcomes)
    if any(o.error for o in outcomes):
        raise typer.Exit(code=1)


if __name__ == '__main__':
    app()
