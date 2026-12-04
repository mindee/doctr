import pytest

from doctr.utils.shaping import visual_text


@pytest.mark.parametrize(
    "text, joined, unjoined",
    [
        # nothing to do for a left-to-right word without pre-base vowel signs
        ("Hello", "Hello", "Hello"),
        # Arabic: joined presentation forms, in visual order
        ("مرحبا", "ﺎﺒﺣﺮﻣ", "ابحرم"),
        # lam-alef ligatures, alone and joined to the letter before
        ("لا", "ﻻ", "ال"),
        ("السلام", "ﻡﻼﺴﻟﺍ", "مالسلا"),
        # ZWNJ breaks the join and is not drawn
        ("می‌خواهم", "ﻢﻫﺍﻮﺧﯽﻣ", "مهاوخیم"),
        # numbers keep their order and brackets are mirrored
        ("شارع(12)", "(12)ﻉﺭﺎﺷ", "(12)عراش"),
        ("عام 2026", "2026 ﻡﺎﻋ", "2026 ماع"),
        # Hebrew: reversed, with the points put before their letter
        ("שלום", "םולש", "םולש"),
        ("שָׁלוֹם", "םֹולָׁש", "םֹולָׁש"),
        # pre-base vowel signs go in front of their consonant cluster
        ("किताब", "िकताब", "िकताब"),
        ("क्षत्रिय", "क्षित्रय", "क्षित्रय"),
        # a split vowel keeps its post-base part
        ("கொண்டு", "ெகாண்டு", "ெகாண்டு"),
        ("ကျေးဇူး", "ေကျးဇူး", "ေကျးဇူး"),
        ("ខ្មែរ", "ែខ្មរ", "ែខ្មរ"),
    ],
)
def test_visual_text(text, joined, unjoined):
    assert visual_text(text) == joined
    assert visual_text(text, join=False) == unjoined
