import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import rdflib
from rdflib.namespace import DCTERMS, RDF, SKOS
import typer

from ic1.core.config import Config
from ic1.ods_export.types import ConceptRow

here = Path(__file__).parent.resolve()


def parse_ttl(source: Path) -> tuple[list[ConceptRow], list[str], list[ConceptRow]]:

    # read the turtle file "scheme" e.g. data/scheme/destiny-1-6-core-evidence-repository-classes_pruned.ttl
    graph = rdflib.Graph()
    graph.parse(source, format='turtle')

    # convert to flat list of all concept URLs (e.g. https://vocab.destiny-evidence.org/climate-factors-climate-drivers-variability/DSNY000595)
    # convert to table "concepts": ID (e.g. DSNY000595), url (from concept key), name (from prefLabel), description (from definition),
    # alt_names (list of altLabel), in_scheme, parent (from skos:broader)
    concept_rows: list[ConceptRow] = []
    concept_ids: list[str] = []
    for subject, _p, _o in graph.triples((None, RDF.type, SKOS.Concept)):
        uri = str(subject)
        concept_id = uri.rstrip('/').split('/')[-1]
        concept_ids.append(concept_id)

        pref_label = graph.value(subject, SKOS.prefLabel)
        definition = graph.value(subject, SKOS.definition)
        in_scheme = graph.value(subject, SKOS.inScheme)
        broader = graph.value(subject, SKOS.broader)
        alt_labels = sorted(str(a) for a in graph.objects(subject, SKOS.altLabel))

        concept_rows.append(
            ConceptRow(
                id=concept_id,
                url=uri,
                name=str(pref_label) if pref_label else concept_id,
                description=str(definition) if definition else None,
                alt_names=json.dumps(alt_labels) if alt_labels else None,
                in_scheme=str(in_scheme) if in_scheme else None,
                parent=str(broader).rstrip('/').split('/')[-1] if broader else None,
            )
        )

    # add to the table all schemes with id, url (from scheme key), name (from title), description, (other fields stay empty)
    scheme_rows: list[ConceptRow] = []
    for subject, _p, _o in graph.triples((None, RDF.type, SKOS.ConceptScheme)):
        uri = str(subject)
        scheme_id = uri.rstrip('/').split('/')[-1]
        title = graph.value(subject, DCTERMS.title) or graph.value(subject, SKOS.prefLabel)
        description = graph.value(subject, DCTERMS.description) or graph.value(subject, SKOS.definition)
        scheme_rows.append(
            ConceptRow(
                id=scheme_id,
                url=uri,
                name=str(title) if title else scheme_id,
                description=str(description) if description else None,
                alt_names=None,
                in_scheme=None,
                parent=None,
            )
        )
    return scheme_rows, concept_ids, concept_rows


HDI_MAP = {
    'Very High': 'Very High or High',
    'High': 'Very High or High',
    'Medium': 'Low or Medium',
    'Low': 'Low or Medium',
}


def load_country_infos() -> pd.DataFrame:
    return (
        pd.read_csv(here / '_countries.csv', dtype=str, keep_default_na=False)
        .map(str.strip, na_action='ignore')
        .replace({'': pd.NA, np.nan: pd.NA})
        .astype(
            {'Population (Lancet, 2025)': 'Int32', 'iso_num': 'Int32'},
        )
        .assign(
            **{
                'Group (HDI-2 2026)': lambda data: data['Group (HDI 2026)'].map(lambda v: HDI_MAP[v] if v in HDI_MAP else pd.NA),
                'Group (HDI-2 2025)': lambda data: data['Group (HDI 2025)'].map(lambda v: HDI_MAP[v] if v in HDI_MAP else pd.NA),
            }
        )
    )


def initialise_database(
    conf: Path | None = typer.Option(
        None,
        help='Path to the environment config file loaded via pydantic-settings.Falls back to the CONF_FILE variable or .conf/secret.env.',
    ),
    target: Path | None = typer.Option(None, help='Path of the SQLite database to create. Defaults to ODS_ROOT/dataset.sqlite.'),
    scheme: Path | None = typer.Option(
        None,
        help='Path to the turtle file to load into the concepts table. Defaults to SCHEME.VOCAB.',
    ),
) -> None:
    settings = Config(_env_file=conf)

    if target is None:
        target = settings.ods_export_sqlite
    if scheme is None:
        scheme = settings.SCHEME.VOCAB

    scheme_rows, concept_ids, concept_rows = parse_ttl(scheme)

    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target) as connection:
        cursor = connection.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS concepts (
                id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                name TEXT,
                description TEXT,
                alt_names TEXT,
                in_scheme TEXT,
                parent TEXT
            )
            """
        )
        cursor.executemany(
            'INSERT OR REPLACE INTO concepts (id, url, name, description, alt_names, in_scheme, parent) VALUES (?, ?, ?, ?, ?, ?, ?)',
            concept_rows + scheme_rows,
        )

        # create table "dataset"; columns are: reference_id (uuid7), doi (str), oa_id (str), title (str),
        # abstract (str), publication_year (int), [...concept IDs] (bool)
        concept_columns = ',\n                '.join(f'"{concept_id}" BOOLEAN' for concept_id in sorted(concept_ids))
        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS dataset (
                reference_id TEXT PRIMARY KEY,
                doi TEXT,
                oa_id TEXT,
                title TEXT,
                abstract TEXT,
                publication_year INTEGER,
                {concept_columns}
            )
            """
        )

        # create table "locations"; columns are reference_id (uuid7), geonames_id (int), lat (float), lon (float),
        # iso2 (str), feature_code (str), feature_class (str), name (str), search (str), start_char (int), end_char (int)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS locations (
                reference_id TEXT NOT NULL,
                geonames_id INTEGER,
                lat REAL,
                lon REAL,
                iso2 TEXT,
                feature_code TEXT,
                feature_class TEXT,
                name TEXT,
                search TEXT,
                start_char INTEGER,
                end_char INTEGER
            )
            """
        )

        # create table "countries"; one row per country from load_country_infos(), keyed by iso2
        countries = load_country_infos().fillna(
            {'iso2': '', 'Continent (Code)': ''}
        )  # NULLs in a primary key never collide, empty strings do
        quoted_columns = ', '.join(f'"{column}"' for column in countries.columns)
        country_columns = ',\n                '.join(
            f'"{column}" {"INTEGER" if column in {"iso_num", "Population (Lancet, 2025)"} else "TEXT"}'
            for column in countries.columns
        )
        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS countries (
                {country_columns},
                PRIMARY KEY (iso2, "Continent (Code)")
            )
            """
        )
        cursor.executemany(
            f'INSERT OR REPLACE INTO countries ({quoted_columns}) VALUES ({", ".join("?" * len(countries.columns))})',
            map(tuple, countries.to_numpy(dtype=object, na_value=None)),
        )

        # create table "authorships"; columns are reference_id (uuid7), position (first/middle/last),
        # index (position in the author list), author_name (str), author_id (str), institution_id (str),
        # institution_name (str), iso2 (str)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS authorships (
                reference_id TEXT NOT NULL,
                position TEXT,
                idx INTEGER,
                author_name TEXT,
                author_id TEXT,
                institution_id TEXT,
                institution_name TEXT,
                iso2 TEXT
            )
            """
        )

        connection.commit()


if __name__ == '__main__':
    typer.run(initialise_database)
