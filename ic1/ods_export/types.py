from typing import NamedTuple


class ConceptRow(NamedTuple):
    id: str
    url: str
    name: str
    description: str | None
    alt_names: str | None
    in_scheme: str | None
    parent: str | None


class ReferenceInfo(NamedTuple):
    reference_id: str  # uuid7
    doi: str | None
    oa_id: str | None
    title: str | None
    abstract: str | None
    publication_year: int | None


class AuthorInfo(NamedTuple):
    reference_id: str  # uuid7
    position: str | None
    idx: int | None
    author_name: str | None
    author_id: str | None
    institution_id: str | None
    institution_name: str | None
    iso2: str | None


class Location(NamedTuple):
    reference_id: str  # uuid7
    geonames_id: int | None
    lat: float | None
    lon: float | None
    iso2: str | None
    feature_code: str | None
    feature_class: str | None
    name: str | None
    search: str | None
    start_char: int | None
    end_char: int | None
