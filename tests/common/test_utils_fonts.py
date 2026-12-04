from pathlib import Path

import pytest
from PIL.ImageFont import FreeTypeFont, ImageFont

from doctr.utils import fonts
from doctr.utils.fonts import get_font, get_font_candidates, get_font_for_text


@pytest.fixture(autouse=True)
def _reset_font_cache():
    # Ensure each test starts with a fresh font resolution cache
    fonts._resolve_default_font_family.cache_clear()
    yield
    fonts._resolve_default_font_family.cache_clear()


def test_get_font_default():
    # Attempts to load recommended OS font
    font = get_font()

    assert isinstance(font, (ImageFont, FreeTypeFont))
    # The font must be able to measure text
    x0, y0, x1, y1 = font.getbbox("hello")
    assert x1 > x0 and y1 > y0


def test_get_font_respects_size():
    font = get_font(font_size=32)
    # Both system fonts and Pillow >= 10.1 scalable default expose `size`
    if hasattr(font, "size"):
        assert font.size == 32


def test_get_font_explicit_family():
    # An explicitly requested font that exists should load
    default_family = fonts._resolve_default_font_family()
    if default_family is not None:
        font = get_font(default_family, 16)
        assert isinstance(font, FreeTypeFont)
        assert font.size == 16

    # An explicitly requested font that does not exist should fail loudly
    with pytest.raises(OSError):
        get_font("this-font-does-not-exist.ttf")


def test_get_font_resolution_is_cached():
    get_font()
    info_after_first = fonts._resolve_default_font_family.cache_info()
    get_font()
    get_font(font_size=24)
    info_after_more = fonts._resolve_default_font_family.cache_info()

    # The filesystem probing must run at most once per process
    assert info_after_first.misses == 1
    assert info_after_more.misses == 1
    assert info_after_more.hits >= info_after_first.hits + 2


def test_get_font_fallback(monkeypatch):
    # Force every candidate to be unavailable so the built-in fallback is exercised
    monkeypatch.setattr(fonts, "_FONT_CANDIDATES", dict.fromkeys(fonts._FONT_CANDIDATES, ("missing-font.ttf",)))
    fonts._resolve_default_font_family.cache_clear()

    font = get_font(font_size=20)
    assert isinstance(font, (ImageFont, FreeTypeFont))
    # The fallback font must still be usable for text measurement
    assert font.getbbox("hello")[2] > 0


def test_get_font_candidates_only_lists_installed_fonts():
    candidates = get_font_candidates()

    # Every returned family must actually load, and the default is the first of them
    for family in candidates:
        assert isinstance(get_font(family, 10), FreeTypeFont)
    assert fonts._resolve_default_font_family() == (candidates[0] if candidates else None)


def test_get_font_candidates_skips_missing(monkeypatch):
    monkeypatch.setattr(
        fonts, "_FONT_CANDIDATES", dict.fromkeys(fonts._FONT_CANDIDATES, ("missing-font.ttf", "DejaVuSans.ttf"))
    )
    fonts._resolve_default_font_family.cache_clear()

    assert "missing-font.ttf" not in get_font_candidates()


def _default_font_path() -> str:
    font = get_font()
    if not isinstance(font, FreeTypeFont) or not isinstance(font.path, str):
        pytest.skip("no font file installed")
    return font.path


def test_cmap_lists_the_glyphs_of_a_font():
    path = _default_font_path()
    assert fonts._covers(path, "Hello")
    # whitespace and format characters such as ZWNJ are not drawn
    assert fonts._covers(path, "Hello \u200c")
    # a private use code point is in no font
    assert not fonts._covers(path, "Hello\U0010fffd")
    assert fonts._cmap("/no/such/font.ttf") == ([], [])


def test_get_font_for_text(monkeypatch):
    path = _default_font_path()
    get_font_for_text.cache_clear()
    monkeypatch.setattr(fonts, "_system_fonts", lambda: (path,))
    assert get_font_for_text(path, "Hello") == path
    # a font that cannot draw the text gives way to an installed one that can
    assert get_font_for_text("/no/such/font.ttf", "Hello") == path
    assert get_font_for_text(path, "\U0010fffd") is None
    get_font_for_text.cache_clear()


def test_system_fonts_put_regular_sans_first(monkeypatch, tmp_path):
    for name in ("NotoSerif-Regular.ttf", "NotoSans-Bold.ttf", "NotoSansThai-Regular.ttf", "readme.txt"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "FreeSans.otf").write_bytes(b"")
    monkeypatch.setattr(fonts, "_font_dirs", lambda: [tmp_path])
    fonts._system_fonts.cache_clear()
    names = [Path(path).name for path in fonts._system_fonts()]
    fonts._system_fonts.cache_clear()
    assert names == ["NotoSansThai-Regular.ttf", "FreeSans.otf", "NotoSerif-Regular.ttf", "NotoSans-Bold.ttf"]
