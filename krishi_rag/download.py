"""Download the source PDFs listed in data/sources.json into data/raw/."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import requests
import truststore

from .config import RAW_DIR, SOURCES_FILE

# Some .gov.in hosts send incomplete certificate chains; the OS trust store
# (which can fetch missing intermediates) verifies them without disabling TLS checks.
truststore.inject_into_ssl()

HEADERS = {"User-Agent": "Mozilla/5.0 (krishi-rag research crawler)"}


def _encode(url: str) -> str:
    """Percent-encode spaces / non-ASCII in the path (some links contain Hindi)."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=quote(parts.path, safe="/%()")))


def download_all(force: bool = False) -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    ok = []
    for src in sources:
        dest = RAW_DIR / f"{src['id']}.pdf"
        if dest.exists() and not force:
            ok.append(src)
            continue
        try:
            r = requests.get(_encode(src["url"]), headers=HEADERS, timeout=60)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            dest.write_bytes(r.content)
            ok.append(src)
            print(f"  ok   {src['id']:<28} {len(r.content) / 1024:>7.0f} KB")
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"  FAIL {src['id']:<28} {e}", file=sys.stderr)
    return ok


if __name__ == "__main__":
    got = download_all(force="--force" in sys.argv)
    print(f"{len(got)} documents available in {RAW_DIR}")
