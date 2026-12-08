"""
Show what the reflection LM changed in a GEPA run, and which minibatch decisions flipped.

Read-only. For each proposal in the run (accepted and rejected) it prints:

- the prompt diff against the parent candidate it was proposed from;
- for each document in the minibatch, the score before and after the proposal, and
  whether the decision flipped (improved, worsened, unchanged).

Inputs come from the run folder written by deet:
  - optimisation_prompts.csv: every candidate and rejected proposal, with the full instructions;
  - gepa_logs/run_log.json: per iteration, the minibatch document IDs and scores.

It does not show the reflection LM's own text or the feedback it received; deet does not save those.

Run from the repo root:

    uv run python ic1/deet/projects/inout_automated/inspect_optimisation_run.py
    uv run python ic1/deet/projects/inout_automated/inspect_optimisation_run.py path/to/run_folder
    uv run python ic1/deet/projects/inout_automated/inspect_optimisation_run.py --no-diff
"""

import csv
import difflib
import json
from pathlib import Path
from typing import Annotated

import typer

PROJECT_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = PROJECT_DIR / 'data-extraction-experiments'

app = typer.Typer(help=__doc__, add_completion=False)


def latest_run_dir() -> Path:
    """The most recent run folder: the folder names start with a timestamp, so the last one by name is the newest."""
    runs = sorted(p for p in EXPERIMENTS_DIR.iterdir() if p.is_dir() and (p / 'optimisation_prompts.csv').exists())
    if not runs:
        typer.secho(f'No optimisation runs found in {EXPERIMENTS_DIR}', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    return runs[-1]


def load_candidates(run_dir: Path) -> list[dict[str, str]]:
    """Rows of optimisation_prompts.csv, in file order (seed first, then by iteration)."""
    with (run_dir / 'optimisation_prompts.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def load_iterations(run_dir: Path) -> list[dict]:
    """Entries of gepa_logs/run_log.json, one per GEPA iteration."""
    path = run_dir / 'gepa_logs' / 'run_log.json'
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding='utf-8'))


def parent_of(row: dict[str, str], iterations_by_i: dict[int, dict]) -> int | None:
    """
    The candidate index a proposal was made from.

    Accepted rows record their parents in the csv. Rejected rows have no parent column, so the
    parent comes from the matching iteration in run_log.json.
    """
    parents = row.get('parents', '').strip()
    if parents:
        return int(parents.split(';')[0])
    iteration = row.get('iteration', '').strip()
    if iteration and int(iteration) in iterations_by_i:
        tasks = iterations_by_i[int(iteration)].get('tasks') or []
        if tasks:
            return int(tasks[0]['parent_idx'])
    return None


def minibatch_flips(entry: dict) -> list[tuple[int, float, float]]:
    """
    Per-document score before and after the proposal, for one iteration.

    Scores are aligned by position with the minibatch IDs. Iterations where no new scores were
    recorded (for example merge steps) return an empty list.
    """
    tasks = entry.get('tasks') or []
    if not tasks:
        return []
    task = tasks[0]
    ids = task.get('subsample_ids') or []
    before = task.get('subsample_scores') or []
    after = task.get('new_subsample_scores') or []
    if not (ids and before and after) or not (len(ids) == len(before) == len(after)):
        return []
    return [(doc_id, b, a) for doc_id, b, a in zip(ids, before, after, strict=True)]


def describe_flip(before: float, after: float) -> str:
    """Label one document's change in score."""
    if after > before:
        return 'improved'
    if after < before:
        return 'WORSENED'
    return 'unchanged'


@app.command()
def main(
    run_dir: Annotated[Path | None, typer.Argument(help='Run folder. Default: the newest folder in data-extraction-experiments/.')] = None,
    no_diff: Annotated[bool, typer.Option(help='Skip the prompt diffs and print only the minibatch flips.')] = False,
) -> None:
    """Print the prompt changes and minibatch decision flips for each GEPA proposal."""
    run = run_dir.resolve() if run_dir else latest_run_dir()
    if not (run / 'optimisation_prompts.csv').exists():
        typer.secho(f'{run} has no optimisation_prompts.csv', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    candidates = load_candidates(run)
    iterations = load_iterations(run)
    iterations_by_i = {int(e['i']): e for e in iterations if 'i' in e}
    text_by_idx = {int(r['candidate_idx']): r['instructions'] for r in candidates if r['candidate_idx'].strip()}

    typer.echo(f'Run: {run.name}')
    typer.echo(
        f'Candidates: {sum(1 for r in candidates if r["accepted"] == "True")} accepted, '
        f'{sum(1 for r in candidates if r["accepted"] == "False")} rejected proposals\n'
    )

    for row in candidates:
        if row['is_seed'] == 'True':
            typer.secho('SEED (candidate 0)', bold=True)
            typer.echo(f'  val score {row["val_aggregate_score"]}\n')
            continue

        accepted = row['accepted'] == 'True'
        label = f'iteration {row["iteration"]}: ' + ('ACCEPTED candidate ' + row['candidate_idx'] if accepted else 'REJECTED proposal')
        typer.secho(label, bold=True, fg=typer.colors.GREEN if accepted else typer.colors.YELLOW)

        parent = parent_of(row, iterations_by_i)
        if accepted:
            typer.echo(f'  parent candidate: {parent}   val score: {row["val_aggregate_score"]}   best: {row["is_best"]}')
        else:
            typer.echo(f'  parent candidate: {parent if parent is not None else "unknown"}')

        if not no_diff and parent in text_by_idx:
            diff = difflib.unified_diff(
                text_by_idx[parent].splitlines(),
                row['instructions'].splitlines(),
                fromfile=f'candidate {parent}',
                tofile='proposal' if not accepted else f'candidate {row["candidate_idx"]}',
                lineterm='',
            )
            typer.echo('  prompt diff:')
            for line in diff:
                typer.echo('    ' + line)
        elif not no_diff:
            typer.echo('  prompt diff: parent text not available')

        entry = iterations_by_i.get(int(row['iteration'])) if row['iteration'].strip() else None
        flips = minibatch_flips(entry) if entry else []
        if flips:
            typer.echo('  minibatch decisions (doc id: before -> after):')
            for doc_id, before, after in flips:
                typer.echo(f'    {doc_id}: {before:.2f} -> {after:.2f}  {describe_flip(before, after)}')
            n_better = sum(a > b for _, b, a in flips)
            n_worse = sum(a < b for _, b, a in flips)
            typer.echo(f'  summary: {n_better} improved, {n_worse} worsened, {len(flips) - n_better - n_worse} unchanged')
        else:
            typer.echo('  minibatch decisions: no scores recorded for this iteration')
        typer.echo('')


if __name__ == '__main__':
    app()
