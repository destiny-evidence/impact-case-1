import datetime as dt
import logging

import time
from collections import Counter
from pathlib import Path
from types import TracebackType
from typing import Any

import typer
import httpx2
from destiny_sdk.client import OAuthClient, OAuthMiddleware, _ENV_TYPE
from destiny_sdk.references import ExportStatus, SearchExportRead
from pydantic import SecretStr

from ic1.core.config import Config
from ic1.core.utils import get_logger


def _chunk_stats(export: SearchExportRead) -> dict[str, int]:
    return dict(Counter([chunk.status.value for chunk in export.chunks]).most_common())


def _status_repr(export: SearchExportRead) -> str:
    return (
        f'SearchExportRead(id={export.id}, status={export.status}, '
        f'n_references={export.n_references}, chunks={_chunk_stats(export)}, '
        f'format={export.export_format}, error={export.error}, '
        f'result_url={export.result_url})'
    )


class ChunkCollector:
    def __init__(
        self,
        path: str | Path,
        logger: logging.Logger,
        mode: str = 'w',
        encoding: str = 'utf-8',
    ) -> None:
        self.path = Path(path)
        self.mode = mode
        self.encoding = encoding
        self._file = None
        self._processed_chunks: set[int] = set()
        self.logger = logger

    def __enter__(self) -> 'ChunkCollector':
        self._file = self.path.open(self.mode, encoding=None if 'b' in self.mode else self.encoding)
        return self

    def process_chunks(self, export: SearchExportRead) -> None:
        for chunk in export.chunks:
            if chunk.chunk_index in self._processed_chunks:
                continue
            if chunk.status != ExportStatus.COMPLETED:
                continue
            if chunk.error:
                self.logger.warning(f'Error on chunk {chunk.chunk_index}: {chunk.error}')

            self.logger.debug(f'Downloading chunk {chunk.chunk_index} / {len(export.chunks)}...')
            download = httpx2.get(str(chunk.result_url))
            download.raise_for_status()
            self.write(download.content)
            self._processed_chunks.add(chunk.chunk_index)

    def write(self, data: str | bytes) -> int:
        if self._file is None or self._file.closed:
            raise RuntimeError("File is not open. Call write() inside a 'with' block.")
        return self._file.write(data)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if self._file is not None and not self._file.closed:
            self._file.close()
        # Return False so any exception inside `with` propagates after cleanup.
        return False


def download_export(
    target: Path,
    params: dict[str, Any],
    force: bool = False,
    env: _ENV_TYPE = 'staging',
    client_id: str | None = None,
    client_secret: SecretStr | None = None,
    logger: logging.Logger | None = None,
    check_interval: int = 60,
):
    if not logger:
        logger = get_logger('ods-export', 'INFO')
    target.parent.mkdir(parents=True, exist_ok=True)

    if not force and target.exists():
        raise AssertionError(f'Target file already exists: {target}')

    logger.info(f'Setting up client for {env} environment')
    auth = OAuthMiddleware(env=env, client_id=client_id, client_secret=client_secret)
    client = OAuthClient(auth=auth, env=env).get_client()

    logger.info(f'Using environment: {env}')
    logger.info(f'API base: {client.base_url}')

    logger.info('Requesting export...')
    response = client.post('/references/search/exports/', params=params)
    response.raise_for_status()
    export = SearchExportRead.model_validate(response.json())

    logger.info(f'Export status: {_status_repr(export)}')

    logger.info(f'Writing to {target}')
    with ChunkCollector(path=target, mode='wb', logger=logger) as collector:
        last_check = dt.datetime.now(tz=dt.UTC)
        while export.status in (ExportStatus.PENDING, ExportStatus.RUNNING):
            time.sleep(max(check_interval - (dt.datetime.now(tz=dt.UTC) - last_check).seconds, 0))
            response = client.get(f'/references/search/exports/{export.id}/')
            response.raise_for_status()
            last_check = dt.datetime.now(tz=dt.UTC)

            export = SearchExportRead.model_validate(response.json())
            logger.info(f'  - Export status: {_status_repr(export)}')
            collector.process_chunks(export)

        if export.status == ExportStatus.FAILED:
            logger.warning('Export failed, stoping here!')
            chunk_errors = [chunk.error for chunk in export.chunks if chunk.error]
            raise RuntimeError(export.error, *chunk_errors)

        logger.info('All export chunks ready, processing remaining chunks...')
        collector.process_chunks(export)

    logger.info(f'Completed export! Now available at {target}')


def main(
    conf: Path | None = typer.Option(
        None,
        help='Path to the environment config file loaded via pydantic-settings.Falls back to the CONF_FILE variable or .conf/secret.env.',
    ),
    target: Path | None = typer.Option(
        None,
        help='Path to JSONL result file; defaults to ODS_ROOT/export.jsonl.',
    ),
    force: bool = typer.Option(default=False, help='Overwrite existing export file.'),
    loglevel: str = typer.Option('INFO', help='Logging level: DEBUG, INFO, WARNING, ERROR or CRITICAL.'),
    check_interval: int = typer.Option(60, help='Seconds to wait between checks for the export status on the API.'),
) -> None:
    """Request a reference export from the DESTINY ODS API and download as data becomes available."""
    logger = get_logger('ods-export', loglevel)

    settings = Config(_env_file=conf)

    if target is None:
        target = settings.ods_export_target

    download_export(
        target=target,
        force=force,
        check_interval=check_interval,
        logger=logger,
        env=settings.DESTINY_ENV,
        client_id=settings.DESTINY_CLIENT_ID,
        client_secret=settings.DESTINY_CLIENT_SECRET,
        params={
            'q': '*',
            # 'annotation': 'search/destiny-ic1-inclusion',
            'annotation': 'domain-inclusion/destiny-high-recall',
            # 'annotation': 'domain-inclusion/destiny-high-precision',
            'sort': '-publication_year',
            # 'start_year': 2010,
            # 'end_year': 2011,
        },
    )


if __name__ == '__main__':
    typer.run(main)
