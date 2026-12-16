"""Fast tests for the pure-Python parts (no models, no network)."""
import pytest

from krishi_rag.generate import is_refusal, parse_citations, query_style
from krishi_rag.parse import clean_text, needs_ocr
from krishi_rag.retrieve import rrf_fuse
from krishi_rag.text import chunk_text, detect_lang, tokenize


def test_detect_lang():
    assert detect_lang("पीएम किसान में कितना पैसा मिलता है?") == "hi"
    assert detect_lang("How much money does PM-KISAN give?") == "en"
    assert detect_lang("") == "en"
    # mostly-English chunk with a Hindi header stays English
    assert detect_lang("भारत सरकार Government of India, Ministry of Agriculture and Farmers Welfare, "
                       "Department of Agriculture Cooperation") == "en"


def test_tokenize_keeps_hindi_words_whole():
    # vowel signs (matras) are combining marks; a naive \w+ would split "किसान" into pieces
    assert "किसान" in tokenize("पीएम किसान योजना")
    assert "सम्मान" in tokenize("किसान सम्मान निधि")


def test_tokenize_drops_stopwords_and_lowercases():
    toks = tokenize("What is the PM-KISAN benefit for the farmer?")
    assert "the" not in toks and "what" not in toks
    assert "kisan" in toks and "benefit" in toks
    assert "क्या" not in tokenize("क्या लाभ है")


def test_chunk_respects_size_and_overlap():
    text = "\n".join(f"Clause {i}: " + "word " * 30 for i in range(20))
    chunks = chunk_text(text, size=400, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 400 for c in chunks)
    # each chunk starts with text carried over from the end of the previous one
    for a, b in zip(chunks, chunks[1:]):
        assert a.endswith(b.split("\n")[0])
    # every clause survives chunking
    joined = "\n".join(chunks)
    assert all(f"Clause {i}:" in joined for i in range(20))


def test_chunk_overlap_uses_whole_short_lines():
    text = "\n".join(f"line {i:02d} " + "ab " * 10 for i in range(30))  # ~38-char lines
    chunks = chunk_text(text, size=200, overlap=80)
    for a, b in zip(chunks, chunks[1:]):
        assert a.split("\n")[-1] == b.split("\n")[-2] or a.split("\n")[-1] in b.split("\n")


def test_chunk_hard_splits_long_lines():
    chunks = chunk_text("x" * 2500, size=900, overlap=100)
    assert all(len(c) <= 900 for c in chunks)
    assert sum(len(c) for c in chunks) >= 2500


def test_chunk_short_text_is_single_chunk():
    assert chunk_text("one line", 900, 150) == ["one line"]


def test_rrf_fuse_rewards_agreement():
    fused = rrf_fuse({"dense": [1, 2, 3], "bm25": [3, 1, 4]})
    order = [i for i, _, _ in fused]
    assert order[0] == 1           # rank 1 + rank 2
    assert order[1] == 3           # rank 3 + rank 1
    assert set(order) == {1, 2, 3, 4}
    ranks = {i: r for i, _, r in fused}
    assert ranks[1] == {"dense": 1, "bm25": 2}
    assert ranks[4] == {"bm25": 3}


@pytest.mark.parametrize("text,n,expected", [
    ("Rs. 6000 per year [1][3].", 5, [1, 3]),
    ("See [2] and [2] again", 5, [2]),
    ("Out of range [9]", 5, []),
    ("No citations", 5, []),
    ("Grouped [1, 3] and fullwidth 【2】", 5, [1, 2, 3]),
])
def test_parse_citations(text, n, expected):
    assert parse_citations(text, n) == expected


def test_query_style():
    assert query_style("पीएम किसान क्या है") == "Hindi"
    assert query_style("pm kisan me kitna paisa milta hai") == "Hinglish"
    assert query_style("What is the monthly pension under the PM Kisan Maan-Dhan Yojana?") == "English"
    assert query_style("What is PM-KISAN?") == "English"


def test_is_refusal():
    assert is_refusal("The sources do not contain information about MSP.")
    assert is_refusal("दिए गए स्रोतों में यह जानकारी उपलब्ध नहीं है।")
    assert not is_refusal("Farmers get Rs. 6000 per year [1].")


def test_needs_ocr_routing():
    assert needs_ocr("") == "no-text-layer"
    assert needs_ocr("short") == "no-text-layer"
    english = "The financial benefit of Rs.6000 per year is released to eligible farmers. " * 3
    assert needs_ocr(english) is None
    garbled_hindi = "प्रधानमंत्री किसान सम्मान ननधध देश भें छोटे औय सीभ ॊत किस नों िो " * 3
    assert needs_ocr(garbled_hindi) == "hindi-legacy-font"


def test_clean_text():
    assert clean_text("a    b\n\n\n\nc  \n d") == "a b\n\nc\nd"
