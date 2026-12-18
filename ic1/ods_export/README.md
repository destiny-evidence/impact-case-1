# ODS Export

Pipeline that pulls reference data from the DESTINY ODS and turns it into a local
SQLite dataset for the impact-case-1 analyses.

## Pipeline

```
ods export  ──▶  data/ods/export.jsonl  ──▶  ods convert  ──▶  data/ods/dataset.sqlite
```

1. **`ods export`** (`retrieve_data.py`) — requests a search export from the DESTINY
   ODS API (high-recall domain-inclusion annotation, sorted by publication year),
   polls until it is ready, and downloads all chunks to `ODS_ROOT/export.jsonl`.
2. **`ods convert`** (`__init__.py:convert_export`) — runs the three conversion steps
   in order:
   - **`prepare_sqlite.initialise_database`** — parses the SKOS vocabulary Turtle file
     and creates the `concepts`, `dataset`, `locations` and `authorships` tables
     (one boolean column per concept in the `dataset` table).
   - **`populate_sqlite.populate_database`** — reads the JSONL export line by line and
     fills `dataset` (biblio metadata + concept annotations) and `locations`
     (geoparsing mentions).
   - **`enrich_authorships.enrich_authorships`** — looks up authorship data for each
     reference's OpenAlex ID in batches of 100 via the OpenAlex API and fills the
     `authorships` table. Re-runnable: references that already have authorships are
     skipped, so an interrupted run resumes where it stopped.

## Usage

```bash
# Step 1: download the export from the ODS
ods export --conf .conf/secret.env

# Step 2: build the SQLite dataset from the export
ods convert --conf .conf/secret.env --source data/ods/export.jsonl
```

Every step is also a standalone script:

```bash
python -m ic1.ods_export.retrieve_data      # == ods export
python -m ic1.ods_export.prepare_sqlite
python -m ic1.ods_export.populate_sqlite
python -m ic1.ods_export.enrich_authorships
```

Run any of them with `--help` to see the options. Common options:

| Option       | Meaning                                                                    | Default                          |
|--------------|----------------------------------------------------------------------------|----------------------------------|
| `--conf`     | Environment/config file loaded via pydantic-settings                        | `CONF_FILE` or `.conf/secret.env` |
| `--source`   | JSONL export to load (`convert`, `populate_sqlite`)                         | `ODS_ROOT/export.csv`             |
| `--target` / `--database` | SQLite database to create/populate                               | `ODS_ROOT/dataset.sqlite`         |
| `--scheme`   | SKOS vocabulary Turtle file (`convert`, `prepare_sqlite`)                   | `SCHEME.VOCAB`                    |
| `--loglevel` | Logging level (DEBUG/INFO/WARNING/ERROR/CRITICAL)                           | `INFO`                            |
| `--check-interval` | Seconds between export status polls (`export` only)                   | `60`                              |

> Note: `ods export` writes `ODS_ROOT/export.jsonl`, but `--source` defaults to
> `ODS_ROOT/export.csv`, so pass the path explicitly (as above) when chaining the steps.

## Configuration

Settings come from a pydantic-settings env file (see `ic1/core/config.py`):

| Variable               | Purpose                                              |
|------------------------|------------------------------------------------------|
| `DESTINY_ENV`          | ODS environment (`staging` by default)               |
| `DESTINY_CLIENT_ID`    | OAuth client id for the DESTINY API                  |
| `DESTINY_CLIENT_SECRET`| OAuth client secret for the DESTINY API              |
| `OPENALEX_AUTH_TOKEN`  | Optional OpenAlex API token (raises rate limits)     |
| `ODS_ROOT`             | Output directory, default `data/ods` (gitignored)    |
| `SCHEME__VOCAB`        | Vocabulary Turtle file, default under `data/scheme`  |

## Database schema

- **`concepts`** — SKOS concepts and schemes: `id`, `url`, `name`, `description`,
  `alt_names` (JSON list), `in_scheme`, `parent` (broader concept id).
- **`dataset`** — one row per reference: `reference_id` (uuid7), `doi`, `oa_id`,
  `title`, `abstract`, `publication_year`, plus one boolean column per concept id.
- **`locations`** — geoparsed places per reference: `geonames_id`, `lat`, `lon`,
  `iso2`, `feature_code`, `feature_class`, `name`, `search` (mention text),
  `start_char`, `end_char`.
- **`authorships`** — one row per author position: `position` (first/middle/last),
  `idx`, `author_name`, `author_id`, `institution_id`, `institution_name`, `iso2`.
