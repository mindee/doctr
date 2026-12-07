import struct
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


def _font_file(path: Path, cmap: bytes | None, collection: bool = False) -> str:
    """A font file holding only a cmap table (a head table if None), optionally as the first face of a collection"""
    tag, table = (b"cmap", cmap) if cmap is not None else (b"head", bytes(54))
    start = 16 if collection else 0  # the table offsets count from the start of the file
    data = struct.pack(">IHHHH", 0x00010000, 1, 16, 0, 0) + struct.pack(">4sIII", tag, 0, start + 28, len(table))
    if collection:
        data = struct.pack(">4sHHII", b"ttcf", 1, 0, 1, start) + data
    path.write_bytes(data + table)
    return str(path)


def _cmap_table(*subtables: tuple[int, int, bytes]) -> bytes:
    """A cmap table from (platform, encoding, subtable) triplets"""
    records, body = b"", b""
    for platform_id, encoding_id, subtable in subtables:
        records += struct.pack(">HHI", platform_id, encoding_id, 4 + 8 * len(subtables) + len(body))
        body += subtable
    return struct.pack(">HH", 0, len(subtables)) + records + body


def _format_12(*groups: tuple[int, int]) -> bytes:
    data = b"".join(struct.pack(">III", start, end, 1) for start, end in groups)
    return struct.pack(">HHIII", 12, 0, 16 + len(data), 0, len(groups)) + data


def _format_4(segments: list[tuple[int, int, int | None]], glyph_ids: list[int]) -> bytes:
    """Segments as (start, end, index of their first glyph in glyph_ids, None to map them all to a glyph)"""
    n = len(segments)
    starts, ends, indices = zip(*segments)
    range_offsets = [0 if index is None else 2 * (n - k + index) for k, index in enumerate(indices)]
    data = (
        struct.pack(f">{n}H", *ends)
        + bytes(2)
        + struct.pack(f">{n}H", *starts)
        + bytes(2 * n)  # glyph id deltas
        + struct.pack(f">{n}H", *range_offsets)
        + struct.pack(f">{len(glyph_ids)}H", *glyph_ids)
    )
    return struct.pack(">7H", 4, 14 + len(data), 0, 2 * n, 0, 0, 0) + data


def test_cmap_reads_the_unicode_subtables(tmp_path):
    # format 4: whole segments, or the code points of a segment that do not map to glyph 0
    bmp = _format_4([(0x41, 0x43, None), (0x627, 0x629, 0), (0xFFFF, 0xFFFF, None)], [5, 0, 7])
    path = _font_file(tmp_path / "bmp.ttf", _cmap_table((3, 1, bmp)))
    assert fonts._cmap(path) == ([0x41, 0x627, 0x629], [0x43, 0x627, 0x629])
    # format 12 is preferred to format 4, and the subtables of other platforms are skipped
    table = _cmap_table((1, 0, _format_12((0x20, 0x7E))), (3, 1, bmp), (3, 10, _format_12((0x10000, 0x10010))))
    assert fonts._cmap(_font_file(tmp_path / "full.ttf", table)) == ([0x10000], [0x10010])
    # a collection: the first font
    assert fonts._cmap(_font_file(tmp_path / "full.ttc", table, collection=True)) == ([0x10000], [0x10010])


def test_cmap_of_a_font_it_cannot_read(tmp_path):
    (tmp_path / "empty.ttf").write_bytes(b"")
    assert fonts._cmap(str(tmp_path / "empty.ttf")) == ([], [])
    assert fonts._cmap(_font_file(tmp_path / "no_cmap.ttf", None)) == ([], [])
    # a subtable record that the table does not hold
    assert fonts._cmap(_font_file(tmp_path / "truncated.ttf", struct.pack(">HH", 0, 1))) == ([], [])


@pytest.mark.parametrize(
    "system, expected",
    [
        ("Windows", ["windir/Fonts", "appdata/Microsoft/Windows/Fonts"]),
        ("Darwin", ["home/Library/Fonts"]),
        ("Linux", ["data/fonts", "share/fonts", "home/.fonts"]),
    ],
)
def test_font_dirs(monkeypatch, tmp_path, system, expected):
    # relative folders, so that the XDG variables hold no drive letter on Windows
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fonts.platform, "system", lambda: system)
    monkeypatch.setattr(fonts.Path, "home", lambda: Path("home"))
    monkeypatch.setenv("WINDIR", "windir")
    monkeypatch.setenv("LOCALAPPDATA", "appdata")
    monkeypatch.setenv("XDG_DATA_HOME", "data")
    monkeypatch.setenv("XDG_DATA_DIRS", "share:missing")
    for folder in expected:
        Path(folder).mkdir(parents=True)
    # only the folders that exist, here "missing/fonts" is not one (the system folders of macOS are absolute)
    assert [folder for folder in fonts._font_dirs() if not folder.is_absolute()] == [Path(f) for f in expected]
