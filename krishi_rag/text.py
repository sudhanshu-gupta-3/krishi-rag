"""Language detection, tokenisation and chunking (pure Python, no model deps)."""
from __future__ import annotations

import re

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
# \w alone splits Hindi words at vowel signs (matras are combining marks), so include
# the whole Devanagari block explicitly.
TOKEN = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)

# Small stop-word lists; BM25 benefits from dropping the most frequent function words.
STOP = {
    "the", "a", "an", "of", "to", "in", "and", "or", "for", "is", "are", "be", "by", "on",
    "with", "as", "at", "it", "this", "that", "from", "will", "shall", "under", "which",
    "what", "how", "who", "can", "i", "my", "do", "does",
    "का", "की", "के", "को", "में", "है", "हैं", "से", "और", "या", "पर", "एक", "यह", "भी",
    "लिए", "तथा", "द्वारा", "क्या", "कैसे", "कौन", "मैं", "मेरा", "मेरे", "हो", "था", "गया",
}


def detect_lang(text: str) -> str:
    """'hi' if most letters are Devanagari, else 'en'."""
    letters = LETTER.findall(text) + DEVANAGARI.findall(text)
    if not letters:
        return "en"
    deva = len(DEVANAGARI.findall(text))
    return "hi" if deva / len(letters) > 0.3 else "en"


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack lines into chunks of ~size chars, carrying ~overlap chars into the next chunk.

    Splits on line boundaries so numbered clauses / FAQ answers stay intact; a single
    line longer than `size` is hard-split.
    """
    lines: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            lines.append(line[:cut])
            line = line[cut:].strip()
        if line:
            lines.append(line)

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in lines:
        if cur and cur_len + len(line) + 1 > size:
            chunks.append("\n".join(cur))
            # keep trailing lines (up to `overlap` chars) as context for the next chunk
            keep: list[str] = []
            kept = 0
            for prev in reversed(cur):
                if kept + len(prev) > overlap:
                    break
                keep.insert(0, prev)
                kept += len(prev) + 1
            if not keep and overlap > 0:
                # last line alone exceeds the overlap budget: carry its tail, from a word boundary
                tail = cur[-1][-overlap:]
                tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                keep, kept = [tail], len(tail) + 1
            if kept + len(line) + 1 > size:  # never let the carry-over break the size limit
                keep, kept = [], 0
            cur, cur_len = keep, kept
        cur.append(line)
        cur_len += len(line) + 1
    if cur and (not chunks or cur_len > overlap):
        chunks.append("\n".join(cur))
    return chunks
