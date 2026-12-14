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
        # the hamza does not join the letter before it, which takes its final or isolated form
        ("شيء", "ءﻲﺷ", "ءيش"),
        ("بطء", "ءﻂﺑ", "ءطب"),
        ("سماء", "ءﺎﻤﺳ", "ءامس"),
        # ZWNJ breaks the join and is not drawn
        ("می‌خواهم", "ﻢﻫﺍﻮﺧﯽﻣ", "مهاوخیم"),
        # numbers keep their order and brackets are mirrored
        ("شارع(12)", "(12)ﻉﺭﺎﺷ", "(12)عراش"),
        ("عام 2026", "2026 ﻡﺎﻋ", "2026 ماع"),
        # harakat are skipped to find the letters a letter joins
        ("مُحَمَّد", "ﺪَّﻤَﺤُﻣ", "دَّمَحُم"),
        # tatweel and ZWJ join the letter next to them
        ("ـبـ", "ـﺒـ", "ـبـ"),
        ("ب\u200d", "ﺑ", "ب"),
        # a separator within a number belongs to it, and so does a "%" or "$" next to a European number, but the
        # digits that follow an Arabic letter are an Arabic number, which "%" and "+" do not stick to
        ("قسط 1,500", "1,500 ﻂﺴﻗ", "1,500 طسق"),
        ("הנחה 50%", "50% החנה", "50% החנה"),
        ("خصم 50%", "%50 ﻢﺼﺧ", "%50 مصخ"),
        ("س 1+2", "2+1 ﺱ", "2+1 س"),
        # Hebrew: reversed, with the points put before their letter
        ("שלום", "םולש", "םולש"),
        ("שָׁלוֹם", "םֹולָׁש", "םֹולָׁש"),
        # pre-base vowel signs go in front of their consonant cluster
        ("किताब", "िकताब", "िकताब"),
        ("क्षत्रिय", "क्षित्रय", "क्षित्रय"),
        # a ZWJ within the consonant cluster, and a second pre-base sign
        ("क्\u200dषि", "िक्ष", "िक्ष"),
        ("ကြေး", "ေြကး", "ေြကး"),
        # a split vowel keeps its post-base part
        ("கொண்டு", "ெகாண்டு", "ெகாண்டு"),
        ("ကျေးဇူး", "ေကျးဇူး", "ေကျးဇူး"),
        ("ខ្មែរ", "ែខ្មរ", "ែខ្មរ"),
    ],
)
def test_visual_text(text, joined, unjoined):
    assert visual_text(text) == joined
    assert visual_text(text, join=False) == unjoined
