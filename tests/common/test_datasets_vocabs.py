import hashlib
import unicodedata
from collections import Counter

from doctr.datasets import LATEX_TOKENS, VOCABS, tokenize_latex


def test_vocabs_duplicates():
    for key, vocab in VOCABS.items():
        assert isinstance(vocab, str)

        duplicates = [char for char, count in Counter(vocab).items() if count > 1]
        assert not duplicates, f"Duplicate characters in {key} vocab: {duplicates}"


def test_vocabs_nfc_and_multilingual():
    cjk = {"japanese", "korean", "simplified_chinese"}
    multilingual = set(VOCABS["multilingual"])
    for key, vocab in VOCABS.items():
        # labels are NFC-normalized: a character NFC rewrites could never be predicted
        assert all(unicodedata.normalize("NFC", char) == char for char in vocab), key
        if key not in cjk:
            assert set(vocab) <= multilingual, f"{key}: {set(vocab) - multilingual}"
    # Chinese, Japanese and Korean have their own vocabs: no ideograph, kana or hangul in the multilingual one
    assert not any(
        unicodedata.name(char, "").startswith(("CJK UNIFIED", "HIRAGANA", "KATAKANA", "HANGUL"))
        for char in multilingual
    )


def test_multilingual_vocab_is_pinned():
    # The released multilingual recognition models map their output classes to this exact order: a language vocab
    # may be added (its characters must already be in the multilingual one), the multilingual vocab must not change
    vocab = VOCABS["multilingual"]
    assert len(vocab) == 3775
    assert hashlib.sha256(vocab.encode("utf-8")).hexdigest() == (
        "3ef0f0d8102d4c4abaa52b7f033f8aa29b68fdee088ee91e4662d237503eff63"
    )


def test_language_vocabs_without_own_letters():
    # Languages written with the letters of a vocab already covered by the multilingual one
    for key, base in {
        "pali": "devanagari", "maithili": "devanagari", "bhojpuri": "devanagari", "magahi": "devanagari",
        "angika": "devanagari", "newari": "devanagari", "konkani": "devanagari", "assamese": "bengali",
        "yiddish": "hebrew", "tigrinya": "ethiopic", "dzongkha": "tibetan",
    }.items():  # fmt: skip
        assert VOCABS[key] == VOCABS[base]
    for key, letters in {
        "latin_language": "āēīōūæœ", "occitan": "òç·", "breton": "ñù", "faroese": "ðø", "romansh": "ìä",
        "haitian_creole": "èò", "corsican": "ìù", "cebuano": "ñ", "tongan": "āʻ", "kurmanji": "êş",
        "tuvan": "ңөү", "kalmyk": "әҗһ", "buryat": "өүһ",
    }.items():  # fmt: skip
        assert all(char in VOCABS[key] for char in letters), key


def test_latex_tokens():
    assert isinstance(LATEX_TOKENS, list) and all(isinstance(token, str) for token in LATEX_TOKENS)
    # No duplicate, and every token is a single token for the LaTeX tokenizer
    assert len(LATEX_TOKENS) == len(set(LATEX_TOKENS))
    assert all(tokenize_latex(token) == [token] for token in LATEX_TOKENS)
    assert all(not any(char.isspace() for char in token) for token in LATEX_TOKENS)
    for token in ("a", "{", "^", "\\frac", "\\alpha", "\\operatorname*", "\\begin{pmatrix}", "\\end{array}", "\\\\"):
        assert token in LATEX_TOKENS
    # Tokens of the public formula datasets, beyond KaTeX
    for token in ("\\ensuremath", "\\textsc", "\\upmu", "\\-", "、", "θ", "数"):
        assert token in LATEX_TOKENS
    # The KaTeX tokens come first: their indices do not depend on the tokens found in the datasets
    assert LATEX_TOKENS.index("\\vcentcolon") < LATEX_TOKENS.index("\\ensuremath")
