import re
import sqlite3
from pathlib import Path
from typing import Generator, cast

import typer
from tqdm import tqdm
from destiny_sdk.enhancements import (
    AbstractContentEnhancement,
    BibliographicMetadataEnhancement,
    LinkedDataEnhancement,
)
from destiny_sdk.identifiers import ExternalIdentifierType
from destiny_sdk.references import Reference

from ic1.core.config import Config
from ic1.ods_export.types import Location, ReferenceInfo

GEOPARSING_SOURCE = 'geoparsing robot'
TAXONOMY_SOURCE = 'Climate and health taxonomy annotation robot'
CONCEPT_ID_PATTERN = re.compile(r'^DSNY\d+$')


def _strip_id_scheme(value: object) -> str | None:
    """Extract the local part of a JSON-LD reference like {"@id": "gn:A.ADM2"} -> "A.ADM2"."""
    if not isinstance(value, dict):
        return None
    ref = value.get('@id')
    if not isinstance(ref, str):
        return None
    return ref.split(':', 1)[1] if ':' in ref else ref


def prepare_locations(reference: Reference) -> Generator[Location]:
    for enhancement in reference.enhancements or []:
        if enhancement.source != GEOPARSING_SOURCE:
            continue
        if not isinstance(enhancement.content, LinkedDataEnhancement):
            continue

        investigation = enhancement.content.data.get('hasInvestigation') or {}
        if not isinstance(investigation, dict):
            continue

        for place in cast(list[str] | None, investigation.get('mentionedPlace')) or []:
            if not isinstance(place, dict):
                continue
            coded_value = place.get('codedValue') or {}
            if not isinstance(coded_value, dict):
                continue

            geonames_id = str(coded_value.get('geonamesID', ''))
            lat = coded_value.get('lat')
            lon = coded_value.get('long')
            yield Location(
                reference_id=str(reference.id),
                geonames_id=int(geonames_id) if geonames_id.isdigit() else None,
                lat=float(lat) if isinstance(lat, (int, float)) else None,
                lon=float(lon) if isinstance(lon, (int, float)) else None,
                iso2=cast(str | None, coded_value.get('countryCode')),
                feature_code=_strip_id_scheme(coded_value.get('featureCode')),
                feature_class=_strip_id_scheme(coded_value.get('featureClass')),
                name=cast(str | None, coded_value.get('gn:name')),
                search=cast(str | None, place.get('mentionText')),
                start_char=cast(int | None, place.get('startChar')),
                end_char=cast(int | None, place.get('endChar')),
            )


def prepare_base_info(reference: Reference) -> ReferenceInfo:
    doi: str | None = None
    oa_id: str | None = None
    title: str | None = None
    abstract: str | None = None
    publication_year: int | None = None

    for identifier in reference.identifiers or []:
        if doi is None and identifier.identifier_type == ExternalIdentifierType.DOI:
            doi = identifier.identifier
        elif oa_id is None and identifier.identifier_type == ExternalIdentifierType.OPEN_ALEX:
            oa_id = identifier.identifier

    for enhancement in reference.enhancements or []:
        content = enhancement.content
        if isinstance(content, BibliographicMetadataEnhancement):
            title = title or content.title
            publication_year = publication_year or content.publication_year
        elif abstract is None and isinstance(content, AbstractContentEnhancement):
            abstract = content.abstract

    return ReferenceInfo(
        reference_id=str(reference.id),
        doi=doi,
        oa_id=oa_id,
        title=title,
        abstract=abstract,
        publication_year=publication_year,
    )


def prepare_annotations(reference: Reference) -> list[str]:
    concept_ids: list[str] = []
    for enhancement in reference.enhancements or []:
        if enhancement.source != TAXONOMY_SOURCE:
            continue
        if not isinstance(enhancement.content, LinkedDataEnhancement):
            continue

        investigation = enhancement.content.data.get('hasInvestigation') or {}
        if not isinstance(investigation, dict):
            continue

        for concept_url in cast(list[str] | None, investigation.get('hasAppliedConcept')) or []:
            if not isinstance(concept_url, str):
                continue
            concept_id = concept_url.rstrip('/').split('/')[-1]
            if CONCEPT_ID_PATTERN.fullmatch(concept_id):
                concept_ids.append(concept_id)
    return concept_ids


def populate_database(
    conf: Path | None = typer.Option(
        None,
        help='Path to the environment config file loaded via pydantic-settings.Falls back to the CONF_FILE variable or .conf/secret.env.',
    ),
    source: Path | None = typer.Option(
        None,
        help='Path to the JSONL reference export to load. Defaults to ODS_ROOT/export.jsonl.',
    ),
    target: Path | None = typer.Option(None, help='Path of the SQLite database to populate. Defaults to ODS_ROOT/dataset.sqlite.'),
) -> None:
    settings = Config(_env_file=conf)

    if source is None:
        source = settings.ods_export_target
    if target is None:
        target = settings.ods_export_sqlite

    with source.open() as f_in, sqlite3.connect(target) as connection:
        cursor = connection.cursor()
        dataset_columns = {row[1] for row in cursor.execute('PRAGMA table_info(dataset)')}
        for line in tqdm(f_in):
            if not line.strip():
                continue
            reference = Reference.model_validate_json(line)
            info = prepare_base_info(reference)
            annotations = prepare_annotations(reference)

            columns = ['reference_id', 'doi', 'oa_id', 'title', 'abstract', 'publication_year']
            values: list[object] = [*info]
            for concept_id in sorted(set(annotations)):
                if concept_id not in dataset_columns:
                    continue
                columns.append(f'"{concept_id}"')
                values.append(True)
            cursor.execute(
                f'INSERT OR REPLACE INTO dataset ({", ".join(columns)}) VALUES ({", ".join("?" * len(columns))})',
                values,
            )

            cursor.executemany(
                'INSERT INTO locations (reference_id, geonames_id, lat, lon, iso2, feature_code, feature_class, name, search, start_char, end_char) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                prepare_locations(reference),
            )

        connection.commit()


if __name__ == '__main__':
    typer.run(populate_database)
