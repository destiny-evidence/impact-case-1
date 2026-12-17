import logging
import time
from pathlib import Path
import typer
import httpx2
from destiny_sdk.client import OAuthClient, OAuthMiddleware, _ENV_TYPE
from destiny_sdk.references import ExportStatus, SearchExportRead
from ic1.core.config import Config


def main(
    conf: Path | None = None,
    loglevel: str = 'INFO',
    check_interval: int=10,
) -> None:
    settings = Config(_env_file=conf)

    logging.basicConfig(format='%(asctime)s [%(levelname)s] %(name)s: %(message)s', level=loglevel)
    logging.getLogger('httpcore').setLevel(logging.WARNING)
    logging.getLogger('filelock').setLevel(logging.WARNING)
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logger = logging.getLogger('export')

    logger.info(f'Setting up client for {settings.DESTINY_ENV} environment')
    auth = OAuthMiddleware(
        env=settings.DESTINY_ENV,
        client_id=settings.DESTINY_CLIENT_ID,
        client_secret=settings.DESTINY_CLIENT_SECRET,
    )
    client = OAuthClient(auth=auth, env=settings.DESTINY_ENV).get_client()

    logger.info(f'Requesting export...')
    response = client.post(
        '/references/search/exports/',
        params={
            'q': '*',
            'annotation': 'domain-inclusion/destiny-high-precision',
            'sort': '-publication_year',
            # 'start_year': 2010,
            # 'end_year': 2011,
        },
    )
    response.raise_for_status()
    export = SearchExportRead.model_validate(response.json())

    logger.info(f'Export status: {export}')

    logger.info('Waiting for export to be ready...')
    while export.status in (ExportStatus.PENDING, ExportStatus.RUNNING):
        time.sleep(check_interval)
        response = client.get(f'/references/search/exports/{export.id}/')
        response.raise_for_status()
        export = SearchExportRead.model_validate(response.json())
        logger.info(f'  - Export status: {export}')

    if export.status == ExportStatus.FAILED:
        logger.warning('Export failed, stoping here!')
        chunk_errors = [chunk.error for chunk in export.chunks if chunk.error]
        raise RuntimeError(export.error, *chunk_errors)

    target = settings.ODS_ROOT / 'export.jsonl'
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f'Export ready, writing to {target}')
    with target.open('wb') as file:
        for ci, chunk in enumerate(export.chunks):
            logger.debug(f'Fetching chunk {ci} / {len(export.chunks)}...')
            download = httpx2.get(str(chunk.result_url))
            download.raise_for_status()
            file.write(download.content)
    logger.info(f'Finished export ready at {target}')


if __name__ == '__main__':
    typer.run(main)
