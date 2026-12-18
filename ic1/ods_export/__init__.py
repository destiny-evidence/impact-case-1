import logging
from pathlib import Path

import typer

from .enrich_authorships import enrich_authorships
from .populate_sqlite import populate_database
from .prepare_sqlite import initialise_database
from .retrieve_data import main as retrieve_data
from ..core.config import Config
from ..core.utils import get_logger


def convert_export(
    conf: Path | None = typer.Option(
        None,
        help='Path to the environment config file loaded via pydantic-settings '
        '(e.g. .conf/secret.env). Falls back to the CONF_FILE variable or .conf/secret.env.',
    ),
    source: Path | None = typer.Option(
        None,
        help='Path to the JSONL reference export to load. Defaults to ODS_ROOT/export.jsonl.',
    ),
    scheme: Path | None = typer.Option(
        None,
        help='Path to the turtle file to load into the concepts table. Defaults to SCHEME.VOCAB.',
    ),
    database: Path | None = typer.Option(None, help='Path of the SQLite database to create and populate. Defaults to ODS_ROOT/dataset.sqlite.'),
    loglevel: str | None = typer.Option(None, help='Logging level: DEBUG, INFO, WARNING, ERROR or CRITICAL.'),
    skip_authorships: bool = typer.Option(False, help='Skip the authorship enrichment step.'),
) -> None:
    """Convert a reference export into the SQLite dataset database."""
    settings = Config(_env_file=conf)
    logger = get_logger('ods-converter', loglevel)

    if database is None:
        database = settings.ods_export_sqlite
    if scheme is None:
        scheme = settings.SCHEME.VOCAB
    if source is None:
        source = settings.ods_export_target

    logger.info(f'Initialising database at {database} using schema definition at {scheme}')
    initialise_database(conf, target=database, scheme=scheme)

    logger.info(f'Populating database from export at {source}')
    populate_database(conf, source=source, target=database)

    if not skip_authorships:
        logger.info('Populating missing authorship info from OpenAlex API')
        enrich_authorships(conf, database=database)


def main():
    app = typer.Typer()

    app.command('export')(retrieve_data)
    app.command('convert')(convert_export)

    app()
