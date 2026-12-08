"""
Run automated prompt optimisation (DSPy GEPA) for the inout_automated project.

Loads the three inputs up front, so a bad config fails before any run folder
is created:

- ``configs/student.yaml``: the student LM (extraction config).
- ``configs/optimisation.yaml``: GEPA settings, metric, split and budget.
- the seed prompt named by ``seed_prompt_path`` in the optimisation config.

Then runs the same pipeline as ``deet experiments optimise``.

Run from the repo root:

    uv run --extra deet python ic1/deet/projects/inout_automated/run_optimisation.py
    uv run --extra deet python ic1/deet/projects/inout_automated/run_optimisation.py --dry-run
"""

import json
import os
from pathlib import Path
from typing import Annotated

import typer
import yaml
from deet.data_models.project import DeetProject
from deet.extractors.base_extractor import DataExtractionConfig
from deet.optimisers.cli_helpers import run_optimisation_pipeline
from deet.optimisers.config import OptimisationConfig, SeedPrompt

from ic1.deet.projects.inout_automated.analyse.run import analyse

PROJECT_DIR = Path(__file__).resolve().parent
STUDENT_CONFIG_PATH = PROJECT_DIR / 'configs' / 'student.yaml'
OPTIMISATION_CONFIG_PATH = PROJECT_DIR / 'configs' / 'optimisation.yaml'

app = typer.Typer(help=__doc__, add_completion=False)


def load_inputs() -> tuple[DataExtractionConfig, OptimisationConfig, SeedPrompt]:
    """Load and validate the student config, optimisation config and seed prompt."""
    student = DataExtractionConfig.from_yaml(STUDENT_CONFIG_PATH)
    optimisation = OptimisationConfig.from_yaml(OPTIMISATION_CONFIG_PATH)

    if optimisation.seed_prompt_path is None:
        msg = f'{OPTIMISATION_CONFIG_PATH} must set seed_prompt_path.'
        raise ValueError(msg)
    # Relative paths in the optimisation config are relative to the project directory.
    seed_path = PROJECT_DIR / optimisation.seed_prompt_path
    seed = SeedPrompt.from_yaml(seed_path)

    return student, optimisation, seed


def build_run_name(deet_project: DeetProject, optimisation: OptimisationConfig, user_name: str | None) -> str:
    """
    Build the run name: balancing strategy and number of development doc IDs, then the optional user name.

    deet puts this after the timestamp, so the folder reads e.g.
    ``2026-12-02_10-00-00_drop_excludes_clustered_100docs_test``.
    """
    strategy = deet_project.load_evaluation_strategy()
    n_docs = len(strategy.get_active_ids(deet_project))
    parts = [optimisation.balancing_strategy.value, f'{n_docs}docs']
    if user_name:
        parts.append(user_name)
    return '_'.join(parts)


def describe_inputs(
    student: DataExtractionConfig,
    optimisation: OptimisationConfig,
    seed: SeedPrompt,
    max_cost: float | None,
) -> None:
    """Print a short summary of what the run will use."""
    typer.echo('Student LM')
    typer.echo(f'  provider: {student.provider}  model: {student.model}  max_workers: {student.max_workers}')
    typer.echo('Optimisation')
    typer.echo(f'  optimiser: {optimisation.optimiser}  metric: {optimisation.metric}  attribute_id: {optimisation.attribute_id}')
    typer.echo(f'  val_fraction: {optimisation.val_fraction}  seed: {optimisation.seed}  balancing: {optimisation.balancing_strategy.value}')
    typer.echo(f'  reflection: {optimisation.gepa.reflection_provider}/{optimisation.gepa.reflection_model}')
    budget = optimisation.gepa.model_dump(include={'auto', 'max_full_evals', 'max_metric_calls'}, exclude_none=True)
    typer.echo(f'  gepa budget: {budget}')
    typer.echo(f'  max cost: {max_cost if max_cost is not None else "no limit"}')
    typer.echo('Seed prompt')
    typer.echo(f'  source: {seed.source}  length: {len(seed.instructions)} chars')


def print_token_usage(path: Path) -> None:
    """Print token usage and cost per LM role, and GEPA's own counts, from token_usage.json."""
    data = json.loads(path.read_text(encoding='utf-8'))
    totals = data['totals']
    models = data.get('models', {})
    typer.echo('Token usage')
    typer.echo(f'  {"role":<11}{"model":<24}{"calls":>7}{"prompt":>11}{"completion":>12}{"reasoning":>11}{"cost USD":>11}')
    for role in ('student', 'reflection', 'all'):
        t = totals.get(role)
        if t is None:
            continue
        typer.echo(
            f'  {role:<11}{models.get(role, "-"):<24}{t["calls"]:>7}{t["prompt_tokens"]:>11}'
            f'{t["completion_tokens"]:>12}{t["reasoning_tokens"]:>11}{t["cost"]:>11.4f}'
        )
    if data.get('stopped_by_cost'):
        typer.secho(f'  GEPA stopped early at the cost limit {data["max_cost"]}.', fg=typer.colors.YELLOW)
    gepa = data.get('gepa', {})
    typer.echo(f'GEPA counts: total_metric_calls={gepa.get("total_metric_calls")}  num_full_val_evals={gepa.get("num_full_val_evals")}')
    typer.echo(f'Saved: {path}')


@app.command()
def main(
    run_name: Annotated[
        str | None,
        typer.Option(help='Optional extra name appended after the balancing strategy and doc count in the run folder name.'),
    ] = None,
    dry_run: Annotated[bool, typer.Option(help='Load and check the configs, then stop without optimising.')] = False,
    max_cost: Annotated[
        float | None,
        typer.Option(help='Stop GEPA once the LM cost (USD, student + reflection) reaches this limit. The final evaluation still runs.'),
    ] = None,
) -> None:
    """Optimise the inout prompt with GEPA on the development set, then evaluate it."""
    # deet resolves the seed prompt path against the working directory, so run from the project.
    os.chdir(PROJECT_DIR)

    try:
        student, optimisation, seed = load_inputs()
    except (OSError, ValueError, yaml.YAMLError) as e:
        typer.secho(f'Could not load configs: {e}', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e

    deet_project = DeetProject.load(project_dir=PROJECT_DIR)
    full_run_name = build_run_name(deet_project, optimisation, run_name)

    describe_inputs(student, optimisation, seed, max_cost)
    typer.echo(f'  run name: {full_run_name}')
    if dry_run:
        typer.echo('Dry run: configs are valid, nothing optimised.')
        return

    artefacts = run_optimisation_pipeline(
        deet_project=deet_project,
        optimisation_config_path=OPTIMISATION_CONFIG_PATH,
        config_path=STUDENT_CONFIG_PATH,
        run_name=full_run_name,
        max_cost=max_cost,
    )
    typer.echo(f'Optimisation run finished: {artefacts.run_id}')
    print_token_usage(artefacts.token_usage)
    analyse(artefacts.base_dir)


if __name__ == '__main__':
    app()
