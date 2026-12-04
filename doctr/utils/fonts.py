# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import bisect
import logging
import os
import platform
import struct
import unicodedata
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

__all__ = ["get_font", "get_font_candidates", "get_font_for_text"]

logger = logging.getLogger(__name__)

_FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "Linux": (
        "DejaVuSans.ttf",
        "NotoSans-Regular.ttf",
        "LiberationSans-Regular.ttf",
        "FreeSans.ttf",
        "FreeMono.ttf",  # legacy default
    ),
    "Darwin": (
        "Arial Unicode.ttf",
        "Helvetica.ttc",
        "Arial.ttf",  # legacy default
    ),
    "Windows": (
        "arial.ttf",  # legacy default
        "segoeui.ttf",
        "tahoma.ttf",
    ),
}


def _is_available(font_family: str) -> bool:
    try:
        _ = ImageFont.truetype(font_family, 10)
    except OSError:
        return False
    return True


def get_font_candidates() -> tuple[str, ...]:
    """List the recommended fonts which are installed on this system."""
    candidates = _FONT_CANDIDATES.get(platform.system(), _FONT_CANDIDATES["Linux"])
    return tuple(family for family in candidates if _is_available(family))


@lru_cache(maxsize=1)
def _resolve_default_font_family() -> str | None:
    """Find the first available candidate font for this platform."""
    candidates = get_font_candidates()
    return candidates[0] if candidates else None


def get_font(font_family: str | None = None, font_size: int = 13) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Resolves a compatible ImageFont for the system

    Args:
        font_family: the font family (or path to a font file) to use. If None,
            the best available system font is picked automatically.
        font_size: the size of the font upon rendering

    Returns:
        the Pillow font
    """
    if font_family is not None:
        return ImageFont.truetype(font_family, font_size)

    default_family = _resolve_default_font_family()
    if default_family is not None:
        return ImageFont.truetype(default_family, font_size)

    # Last resort: Pillow's built-in font.
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:  # pragma: no cover
        logger.warning(
            "Unable to load any recommended font family. Loading default PIL font, "
            "font size issues may be expected. "
            "To prevent this, it is recommended to specify the value of 'font_family'."
        )
        return ImageFont.load_default()


def _font_dirs() -> list[Path]:
    """Folders Pillow also searches when a font is given by its file name."""
    system = platform.system()
    if system == "Windows":
        dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
        if "LOCALAPPDATA" in os.environ:
            dirs.append(Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "Windows" / "Fonts")
    elif system == "Darwin":
        dirs = [Path("/Library/Fonts"), Path("/System/Library/Fonts"), Path.home() / "Library" / "Fonts"]
    else:
        data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        data_dirs = os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"
        dirs = [Path(d) / "fonts" for d in [data_home, *data_dirs.split(":")]] + [Path.home() / ".fonts"]
    return [d for d in dirs if d.is_dir()]


# Faces that draw a word differently from a regular weight sans, tried last
_STYLES = (
    "bold",
    "italic",
    "oblique",
    "light",
    "thin",
    "black",
    "heavy",
    "medium",
    "semi",
    "extra",
    "condensed",
    "narrow",
    "mono",
    "emoji",
    "symbol",
    "display",
    "ui-",
    "ui.",
    "looped",
    "unjoined",
)


@lru_cache(maxsize=1)
def _system_fonts() -> tuple[str, ...]:
    """Installed font files, the regular weight sans serif faces first."""
    paths = {
        str(Path(root) / name)
        for folder in _font_dirs()
        for root, _, files in os.walk(folder)
        for name in files
        if name.lower().endswith((".ttf", ".otf", ".ttc"))
    }

    def rank(path: str) -> tuple:
        name = Path(path).stem.lower()
        return (any(style in name for style in _STYLES), "sans" not in name, "noto" not in name, len(name), name)

    return tuple(sorted(paths, key=rank))


@lru_cache(maxsize=None)
def _cmap(path: str) -> tuple[list[int], list[int]]:
    """Code point ranges a font has a glyph for, as sorted starts and their inclusive ends.

    Reads the cmap table of a TrueType / OpenType file (the first face of a collection), so no font
    library is needed. A file that cannot be read covers nothing.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if head[:4] == b"ttcf":
                f.seek(12)
                (offset,) = struct.unpack(">I", f.read(4))
                f.seek(offset)
                head = f.read(12)
            (num_tables,) = struct.unpack_from(">H", head, 4)
            records = f.read(16 * num_tables)
            for i in range(num_tables):
                tag, _, table_offset, length = struct.unpack_from(">4sIII", records, 16 * i)
                if tag == b"cmap":
                    f.seek(table_offset)
                    cmap = f.read(length)
                    break
            else:
                return [], []
    except (OSError, struct.error):
        return [], []

    ranges: list[tuple[int, int]] = []
    try:
        subtables = {}
        for i in range(struct.unpack_from(">H", cmap, 2)[0]):
            platform_id, encoding_id, sub_offset = struct.unpack_from(">HHI", cmap, 4 + 8 * i)
            fmt = struct.unpack_from(">H", cmap, sub_offset)[0]
            if platform_id == 0 or (platform_id == 3 and encoding_id in (1, 10)):
                subtables.setdefault(fmt, sub_offset)
        if 12 in subtables:  # full Unicode: groups of consecutive code points
            sub = subtables[12]
            for g in range(struct.unpack_from(">I", cmap, sub + 12)[0]):
                start, end, _ = struct.unpack_from(">III", cmap, sub + 16 + 12 * g)
                ranges.append((start, end))
        elif 4 in subtables:  # BMP: segments
            sub = subtables[4]
            segments = struct.unpack_from(">H", cmap, sub + 6)[0] // 2
            ends = struct.unpack_from(f">{segments}H", cmap, sub + 14)
            starts = struct.unpack_from(f">{segments}H", cmap, sub + 16 + 2 * segments)
            range_pos = sub + 16 + 6 * segments
            range_offsets = struct.unpack_from(f">{segments}H", cmap, range_pos)
            for k, (start, end) in enumerate(zip(starts, ends)):
                if start == 0xFFFF:
                    continue
                if range_offsets[k] == 0:
                    ranges.append((start, end))
                    continue
                for code in range(start, end + 1):
                    # A code point that maps to glyph 0 (.notdef) has no glyph
                    pos = range_pos + 2 * k + range_offsets[k] + 2 * (code - start)
                    if struct.unpack_from(">H", cmap, pos)[0]:
                        ranges.append((code, code))
    except struct.error:
        return [], []
    ranges.sort()
    return [start for start, _ in ranges], [end for _, end in ranges]


def _covers(path: str, text: str) -> bool:
    """Whether a font has a glyph for every visible character of a text."""
    starts, ends = _cmap(path)
    for char in text:
        if char.isspace() or unicodedata.category(char) == "Cf":  # format controls such as ZWJ are not drawn
            continue
        k = bisect.bisect_right(starts, ord(char)) - 1
        if k < 0 or ord(char) > ends[k]:
            return False
    return True


@lru_cache(maxsize=4096)
def get_font_for_text(font_path: str, text: str) -> str | None:
    """Find a font file that can draw a whole text, preferring the given one.

    The default fonts only hold a few scripts, so the words of the other scripts are drawn with
    the first installed regular weight sans serif font that has all their glyphs.

    Args:
        font_path: path of the font file to use when it has the glyphs
        text: the text to draw

    Returns:
        the path of a font file that has a glyph for every character of the text, or None
    """
    if _covers(font_path, text):
        return font_path
    return next((path for path in _system_fonts() if _covers(path, text)), None)
