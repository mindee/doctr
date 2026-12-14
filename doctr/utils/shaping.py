# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import unicodedata
from functools import lru_cache

__all__ = ["visual_text"]

_ZWNJ, _ZWJ, _TATWEEL, _LAM, _HAMZA = "\u200c", "\u200d", "\u0640", "\u0644", "\u0621"
_ALEFS = "آأإا"
_FORMS = ("<isolated>", "<final>", "<initial>", "<medial>")
_MIRRORED = dict(zip("()[]{}<>«»‹›", ")(][}{><»«›‹"))
# Vowel signs drawn on the left of the consonant cluster they follow in the text
_PRE_BASE = frozenset(
    "िॎ"  # Devanagari
    "িেৈ"  # Bengali
    "ਿ"  # Gurmukhi
    "િ"  # Gujarati
    "େ"  # Oriya
    "ெேை"  # Tamil
    "െേൈ"  # Malayalam
    "ෙෛ"  # Sinhala
    "ေြ"  # Myanmar
    "េែៃ"  # Khmer
    "ꦺꦻ"  # Javanese
    "ᮦ"  # Sundanese
)
# Signs that join two consonants into one cluster
_VIRAMAS = frozenset("्্੍્୍்్್്්္្꧀᮫")


@lru_cache(maxsize=1)
def _arabic_forms() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Presentation forms of the Arabic letters and of the lam-alef ligatures, read from Unicode itself."""
    forms: dict[str, dict[str, str]] = {}
    lam_alef: dict[str, dict[str, str]] = {}
    for code in [*range(0xFB50, 0xFE00), *range(0xFE70, 0xFF00)]:
        tag, *parts = unicodedata.decomposition(chr(code)).split() or [""]
        if tag not in _FORMS:
            continue
        letters = "".join(chr(int(part, 16)) for part in parts)
        if len(letters) == 1:
            forms.setdefault(letters, {}).setdefault(tag[1:-1], chr(code))
        elif len(letters) == 2 and letters[0] == _LAM and letters[1] in _ALEFS:
            lam_alef.setdefault(letters[1], {}).setdefault(tag[1:-1], chr(code))
    return forms, lam_alef


def _joining_type(char: str) -> str:
    """Joining type: D joins both sides, R only the previous letter, C causes joining, T is skipped, U none."""
    if char in (_ZWJ, _TATWEEL):
        return "C"
    if char != _ZWNJ and unicodedata.category(char) in ("Mn", "Me", "Cf"):
        return "T"
    forms = _arabic_forms()[0].get(char)
    # the hamza has an isolated form only: it joins neither side, so the letter before it ends the word
    if not forms or char == _HAMZA:
        return "U"
    return "D" if "initial" in forms or "medial" in forms else "R"


def _join_arabic(text: str) -> str:
    """Replace the Arabic letters by the form that joins them to their neighbours."""
    forms, lam_alef = _arabic_forms()
    types = [_joining_type(char) for char in text]

    def neighbour(i: int, step: int) -> int | None:
        i += step
        while 0 <= i < len(text) and types[i] == "T":
            i += step
        return i if 0 <= i < len(text) else None

    out, i = [], 0
    while i < len(text):
        char = text[i]
        if types[i] not in ("D", "R"):
            out.append(char)
            i += 1
            continue
        prev, nxt = neighbour(i, -1), neighbour(i, 1)
        joins_prev = prev is not None and types[prev] in ("D", "C")
        if char == _LAM and nxt is not None and text[nxt] in lam_alef:
            # lam and alef make one glyph, which never joins the next letter
            out.append(lam_alef[text[nxt]]["final" if joins_prev else "isolated"])
            out.extend(text[i + 1 : nxt])
            i = nxt + 1
            continue
        joins_next = types[i] == "D" and nxt is not None and types[nxt] in ("D", "R", "C")
        form = {(True, True): "medial", (True, False): "final", (False, True): "initial"}.get(
            (joins_prev, joins_next), "isolated"
        )
        out.append(forms[char].get(form, forms[char].get("isolated", char)))
        i += 1
    return "".join(out)


def _move_pre_base(text: str) -> str:
    """Put the vowel signs that are drawn before their consonant cluster in front of it."""
    out: list[str] = []
    for char in text:
        # split vowels such as Tamil "ொ" are a pre-base sign and a post-base sign
        parts = unicodedata.normalize("NFD", char)
        if parts[0] not in _PRE_BASE:
            parts = char
        for part in parts:
            if part not in _PRE_BASE or not out:
                out.append(part)
                continue
            k = len(out) - 1
            while True:
                # back to the consonant, over the signs and medials that follow it
                while k > 0 and unicodedata.category(out[k]) in ("Mn", "Mc") and out[k] not in _VIRAMAS:
                    k -= 1
                m = k - 1
                while m >= 0 and out[m] in (_ZWJ, _ZWNJ):
                    m -= 1
                if m >= 1 and out[m] in _VIRAMAS:  # a consonant joined to the one before it
                    k = m - 1
                    continue
                break
            while k > 0 and out[k - 1] in _PRE_BASE:  # after the pre-base signs already moved
                k -= 1
            out.insert(k, part)
    return "".join(out)


def _reorder(text: str) -> str:
    """Order a word as drawn from left to right, when it holds right-to-left letters.

    A simplified bidi algorithm for one word: right-to-left runs are reversed, with the combining
    marks put before their base and brackets mirrored, while numbers and left-to-right runs keep their order.
    """
    clusters: list[str] = []
    for char in text:
        if clusters and unicodedata.category(char) in ("Mn", "Mc", "Me"):
            clusters[-1] += char
        else:
            clusters.append(char)
    classes = [unicodedata.bidirectional(cluster[0]) for cluster in clusters]
    if not any(cls in ("R", "AL") for cls in classes):
        return text
    last_strong = None
    for i, cls in enumerate(classes):  # digits after an Arabic letter are an Arabic number
        if cls in ("L", "R", "AL"):
            last_strong = cls
        elif cls == "EN" and last_strong == "AL":
            classes[i] = "AN"
    kinds = [
        "R" if cls in ("R", "AL") else "L" if cls == "L" else "N" if cls in ("EN", "AN") else "O" for cls in classes
    ]
    for i, cls in enumerate(classes):  # a separator within a number belongs to it, "+" only to a European one
        if kinds[i] == "O" and 0 < i < len(kinds) - 1 and classes[i - 1] == classes[i + 1]:
            if (cls == "CS" and classes[i - 1] in ("EN", "AN")) or (cls == "ES" and classes[i - 1] == "EN"):
                kinds[i] = "N"
    for i, cls in enumerate(classes):  # so do the signs next to a European number, such as "%" or "$"
        if kinds[i] == "O" and cls == "ET" and "EN" in classes[max(i - 1, 0) : i + 2]:
            kinds[i] = "N"
    # neutrals between two left-to-right runs go with them, any other with the right-to-left word
    strong = ["R" if kind == "N" else kind for kind in kinds]
    for i, kind in enumerate(kinds):
        if kind == "O":
            before = next((s for s in reversed(strong[:i]) if s != "O"), "R")
            after = next((s for s in strong[i + 1 :] if s != "O"), "R")
            kinds[i] = "L" if before == after == "L" else "R"
    visual: list[str] = []
    run: list[str] = []  # a left-to-right run keeps its order
    for cluster, kind in reversed(list(zip(clusters, kinds))):
        if kind != "R":
            run.insert(0, cluster)
            continue
        # without positioning, the font draws a right-to-left mark over the glyph that follows it
        visual += run + [cluster[1:] + _MIRRORED.get(cluster[0], cluster[0])]
        run = []
    return "".join(visual + run)


def visual_text(text: str, join: bool = True) -> str:
    """Characters of a word in the order Pillow's basic layout has to draw them.

    Args:
        text: the word, in logical (reading) order
        join: whether to replace the Arabic letters by their joined presentation forms, which needs a font
            that has them

    Returns:
        the word in visual order, without the invisible format characters
    """
    text = _move_pre_base(text)
    if join and any("\u0600" <= char <= "\u06ff" or "\u0750" <= char <= "\u08ff" for char in text):
        text = _join_arabic(text)
    text = _reorder(text)
    return "".join(char for char in text if unicodedata.category(char) != "Cf")
