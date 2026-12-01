"""Write redirect aliases into an assembled versioned docs site.

`stable/` redirects to the newest release, and each release series to its newest full
release (vX.Y.Z, no prerelease suffix). A series is `v<major>/` from 1.0 on and
`v0.<minor>/` below it, where the minor number marks breaking changes. Every HTML page
of the target version gets a stub at the same path under the alias, so deep links
resolve, and the stub carries the query string and #anchor across. Releases are read
from switcher.json, which lists tags newest-first.

Usage: version_aliases.py SITE_DIR [STABLE_TARGET]
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

FULL_RELEASE = re.compile(r'^v(\d+)\.(\d+)\.\d+$')

STUB = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="robots" content="noindex">
<title>Redirecting to {version}</title>
<script>location.replace({target_js} + location.search + location.hash);</script>
<meta http-equiv="refresh" content="0; url={target_attr}">
</head>
<body><p>Redirecting to <a href="{target_attr}">{version}</a>.</p></body>
</html>
"""


def series_targets(entries: list[dict]) -> dict[str, str]:
    """Map each release series (`v<major>`, or `v0.<minor>` below 1.0) to its first (newest) full release."""
    targets: dict[str, str] = {}
    for entry in entries:
        match = FULL_RELEASE.match(entry['version'])
        if match:
            major, minor = match.groups()
            series = f'v{major}' if major != '0' else f'v0.{minor}'
            targets.setdefault(series, entry['version'])
    return targets


def write_alias(site: Path, alias: str, target: str) -> int:
    """Write a redirect stub under site/alias for every HTML page in site/target."""
    src = site / target
    count = 0
    for page in sorted(src.rglob('*.html')):
        rel = page.relative_to(src)
        url = rel.as_posix()
        if rel.name == 'index.html':
            url = url[: -len('index.html')]
        # The stub sits len(rel.parts) levels below the site root.
        target_url = '../' * len(rel.parts) + f'{target}/{url}'
        stub = site / alias / rel
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text(
            STUB.format(
                version=html.escape(target),
                target_js=json.dumps(target_url),
                target_attr=html.escape(target_url, quote=True),
            ),
            encoding='utf-8',
        )
        count += 1
    return count


def main(argv: list[str]) -> int:
    site = Path(argv[1])
    stable = argv[2] if len(argv) > 2 else ''
    entries = json.loads((site / 'switcher.json').read_text(encoding='utf-8'))

    aliases = series_targets(entries)
    if stable:
        aliases['stable'] = stable
    for alias, target in sorted(aliases.items()):
        if (site / alias).exists():
            print(f'::warning::{alias}/ already exists in the site; not aliasing it to {target}')
            continue
        n = write_alias(site, alias, target)
        print(f'{alias}/ -> {target}/ ({n} pages)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
