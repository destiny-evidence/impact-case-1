"""Human coder flags, looked up by deet document_id. Label-side information only."""

import csv
import functools
import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
FLAG_COLUMNS = {
    'reason|0': 'abstract_incomplete',
    'reason|1': 'pub_type_unclear',
    'reason|2': 'language_unassessable',
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HumanFlags:
    """Optional coder labels that qualify how a record should be judged."""

    abstract_incomplete: bool = False  # reason|0
    pub_type_unclear: bool = False  # reason|1
    language_unassessable: bool = False  # reason|2

    def names(self) -> list[str]:
        """Names of the flags that are set."""
        return [name for name in FLAG_COLUMNS.values() if getattr(self, name)]


@functools.cache
def _warn_once(message: str) -> None:
    logger.warning(message)


def gold_standard_path() -> Path:
    """The gold csv (one row per NACSOS document), resolved from project.yaml."""
    project = yaml.safe_load((PROJECT_DIR / 'project.yaml').read_text(encoding='utf-8'))
    return (PROJECT_DIR / project['project']['gold_standard_data_path']).resolve()


@functools.cache
def _flag_table() -> dict[int, HumanFlags]:
    """Map deet document_id to flags, read once from project.yaml, link_map.csv and the gold csv."""
    try:
        gold_path = gold_standard_path()
        with (PROJECT_DIR / 'link_map.csv').open(encoding='utf-8', newline='') as f:
            external_by_doc = {int(row['document_id']): row['external_id'] for row in csv.DictReader(f)}
        with gold_path.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            missing = [column for column in FLAG_COLUMNS if column not in columns]
            if missing:
                _warn_once(f'Gold csv {gold_path} has no column(s) {missing}; those flags are off.')
            rows = {row['document_id']: row for row in reader}
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as e:
        _warn_once(f'Human flags unavailable, all records treated as unflagged: {e}')
        return {}

    table: dict[int, HumanFlags] = {}
    for doc_id, external_id in external_by_doc.items():
        row = rows.get(external_id)
        if row is None:
            continue
        values = {name: row.get(column, '').strip() == '1' for column, name in FLAG_COLUMNS.items()}
        table[doc_id] = HumanFlags(**values)
    return table


def flags_for(document_id: int | None) -> HumanFlags:
    """Return the human flags for a deet document_id. Unknown ids get no flags."""
    if document_id is None:
        return HumanFlags()
    try:
        key = int(document_id)
    except (TypeError, ValueError):
        return HumanFlags()
    flags = _flag_table().get(key)
    if flags is None:
        _warn_once('Some document ids have no human flags; those records are treated as unflagged.')
        return HumanFlags()
    return flags
