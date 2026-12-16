"""PDF -> per-page clean text.

Indian government PDFs have two recurring problems:
  1. Scanned pages with no text layer.
  2. Hindi typed in legacy (non-Unicode) fonts: the text layer *looks* like Devanagari
     but is garbled ("सम्मान निधि" extracts as "सम्मान ननधध").
Both are fixed by OCR-ing those pages with Tesseract (hin+eng). Clean English pages
use the native text layer, which is faster and more accurate than OCR.

Output: data/processed/pages.jsonl  (one record per page, committed to git so the
index can be rebuilt without re-running OCR).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

from .config import DATA_DIR, RAW_DIR, ROOT, SOURCES_FILE

PAGES_FILE = DATA_DIR / "processed" / "pages.jsonl"
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
MIN_NATIVE_CHARS = 80


def _tesseract_cmd() -> str:
    cmd = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if not cmd and Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").exists():
        cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if not cmd:
        raise RuntimeError("Tesseract not found; install it or set TESSERACT_CMD")
    return cmd


def _tessdata_env() -> dict:
    env = dict(os.environ)
    local = ROOT / ".tessdata"
    if "TESSDATA_PREFIX" not in env and (local / "hin.traineddata").exists():
        env["TESSDATA_PREFIX"] = str(local)
    return env


def needs_ocr(native_text: str) -> str | None:
    """Return the reason a page must be OCR'd, or None if the text layer is usable."""
    if len(native_text.strip()) < MIN_NATIVE_CHARS:
        return "no-text-layer"
    if DEVANAGARI.search(native_text):
        # Unicode Hindi from these sources is (in practice) always legacy-font garbage;
        # OCR is the only reliable way to get correct Devanagari.
        return "hindi-legacy-font"
    return None


def ocr_page(page: pymupdf.Page, lang: str = "hin+eng", dpi: int = 300) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "page.png"
        page.get_pixmap(dpi=dpi).save(img)
        out = subprocess.run(
            [_tesseract_cmd(), str(img), "-", "-l", lang, "--psm", "6"],
            capture_output=True, env=_tessdata_env(), check=True,
        )
    return out.stdout.decode("utf-8", errors="replace")


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_all() -> list[dict]:
    sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    PAGES_FILE.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for src in sources:
        pdf = RAW_DIR / f"{src['id']}.pdf"
        if not pdf.exists():
            print(f"  skip {src['id']} (not downloaded)", file=sys.stderr)
            continue
        doc = pymupdf.open(pdf)
        n_ocr = 0
        for i, page in enumerate(doc):
            native = page.get_text()
            reason = needs_ocr(native)
            text = ocr_page(page) if reason else native
            n_ocr += bool(reason)
            text = clean_text(text)
            if len(text) < 20:
                continue
            records.append({
                "doc_id": src["id"], "page": i + 1, "text": text,
                "method": f"ocr:{reason}" if reason else "native",
            })
        print(f"  {src['id']:<24} {doc.page_count:>3} pages, {n_ocr:>3} OCR'd")
    with PAGES_FILE.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(records)} pages -> {PAGES_FILE}")
    return records


def load_pages() -> list[dict]:
    with PAGES_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    parse_all()
