import logging
import sqlite3
from pathlib import Path
from typing import Generator

import httpx2
import typer
from tqdm import tqdm

from ic1.core.config import Config
from ic1.ods_export.types import AuthorInfo

OPENALEX_WORKS_URL = 'https://api.openalex.org/works'
MAX_IDS_PER_REQUEST = 100  # OpenAlex allows at most 100 pipe-separated values per filter


def _local_id(value: object) -> str | None:
    """Extract the local part of an OpenAlex URL like https://api.openalex.org/authors/A123 -> "A123"."""
    if not isinstance(value, str):
        return None
    return value.rstrip('/').split('/')[-1]


def parse_authorships(work: dict, reference_id: str) -> Generator[AuthorInfo]:
    """Convert the authorships of one OpenAlex work into rows for the authorships table."""
    for idx, authorship in enumerate(work.get('authorships') or []):
        if not isinstance(authorship, dict):
            continue
        author = authorship.get('author') or {}
        institutions = [i for i in authorship.get('institutions') or [] if isinstance(i, dict)]
        primary = institutions[0] if institutions else {}
        position = authorship.get('author_position')
        yield AuthorInfo(
            reference_id=reference_id,
            position=position if isinstance(position, str) else None,
            idx=idx,
            author_name=author.get('display_name') if isinstance(author, dict) else None,
            author_id=_local_id(author.get('id') if isinstance(author, dict) else None),
            institution_id=_local_id(primary.get('id')),
            institution_name=primary.get('display_name'),
            iso2=authorship.get('country_code') or primary.get('country_code'),
        )


def fetch_authorships(client: httpx2.Client, oa_ids: list[str], refs_by_oa: dict[str, list[str]]) -> Generator[AuthorInfo]:
    """Request authorship data for up to MAX_IDS_PER_REQUEST OpenAlex IDs in one call."""
    response = client.get(
        OPENALEX_WORKS_URL,
        params={
            'filter': f'openalex:{"|".join(oa_ids)}',
            'per_page': MAX_IDS_PER_REQUEST,
            'select': 'id,authorships',
        },
    )
    response.raise_for_status()

    for work in response.json().get('results') or []:
        work_id = _local_id(work.get('id'))
        for reference_id in refs_by_oa.get(work_id, []):
            yield from parse_authorships(work, reference_id)


def enrich_authorships(
    conf: Path | None = typer.Option(
        None,
        help='Path to the environment config file loaded via pydantic-settings.'
        'Falls back to the CONF_FILE variable or .conf/secret.env.',
    ),
    database: Path | None = typer.Option(
        None, help='Path of the SQLite database to enrich. Defaults to ODS_ROOT/dataset.sqlite (data/ods/dataset.sqlite).'
    ),
) -> None:
    settings = Config(_env_file=conf)

    if database is None:
        database = settings.ods_export_sqlite

    logger = logging.getLogger('enrich_authorships')
    headers = {}
    if settings.OPENALEX_AUTH_TOKEN:
        headers['Authorization'] = f'Bearer {settings.OPENALEX_AUTH_TOKEN}'

    # iterate dataset table in batches of MAX_IDS_PER_REQUEST references,
    # skipping references that already have authorships so a re-run resumes where it stopped
    with sqlite3.connect(database) as connection, httpx2.Client(headers=headers, timeout=60) as client:
        cursor = connection.cursor()
        total = cursor.execute(
            """
            SELECT COUNT(*) FROM dataset
            WHERE oa_id IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM authorships a WHERE a.reference_id = dataset.reference_id)
            """
        ).fetchone()[0]

        last_id = ''
        with tqdm(total=total, unit='reference') as bar:
            while batch := cursor.execute(
                """
                SELECT reference_id, oa_id FROM dataset
                WHERE oa_id IS NOT NULL
                  AND reference_id > ?
                  AND NOT EXISTS (SELECT 1 FROM authorships a WHERE a.reference_id = dataset.reference_id)
                ORDER BY reference_id
                LIMIT ?
                """,
                (last_id, MAX_IDS_PER_REQUEST),
            ).fetchall():
                last_id = batch[-1][0]
                bar.update(len(batch))

                # request authorship data for all openalex_ids of the batch in one call
                refs_by_oa: dict[str, list[str]] = {}
                for reference_id, oa_id in batch:
                    refs_by_oa.setdefault(_local_id(oa_id) or oa_id, []).append(reference_id)
                rows = list(fetch_authorships(client, list(refs_by_oa), refs_by_oa))

                missing = {r for refs in refs_by_oa.values() for r in refs} - {row.reference_id for row in rows}
                if missing:
                    logger.warning(f'No authorships returned for {len(missing)} references, e.g. {sorted(missing)[:3]}')

                # add to authors table (drop stale rows first so re-runs stay consistent)
                reference_ids = [reference_id for reference_id, _oa_id in batch]
                cursor.execute(
                    f'DELETE FROM authorships WHERE reference_id IN ({", ".join("?" * len(batch))})',
                    reference_ids,
                )
                cursor.executemany(
                    'INSERT INTO authorships (reference_id, position, idx, author_name, author_id, institution_id, institution_name, iso2) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                    rows,
                )
                connection.commit()


if __name__ == '__main__':
    typer.run(enrich_authorships)
