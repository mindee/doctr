# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from doctr.io import ConcatSource, Document, DocumentFile, PageDecodeError, PageSource
from doctr.io.figures import IMAGE_FORMATS, IMAGE_MODES, FigureEncoder
from doctr.io.sources import _is_pdf
from doctr.models import ocr_predictor
from doctr.models._utils import _CONFIDENCE_AGGREGATIONS
from doctr.version import __version__

logger = logging.getLogger(__name__)

# Name of the handler installed by the CLI, so that repeated `main` calls do not stack handlers
_CLI_HANDLER_NAME = "doctr-cli"

# Canonical export formats and their aliases, mirroring `Document.export_as`
FORMAT_ALIASES: dict[str, str] = {
    "json": "json",
    "dict": "json",
    "txt": "txt",
    "text": "txt",
    "md": "md",
    "markdown": "md",
    "adoc": "adoc",
    "asciidoc": "adoc",
    "html": "html",
    "xml": "xml",
    "hocr": "xml",
}

# Used to infer the export format from the `--output` extension when `--format` is not given
SUFFIX_ALIASES: dict[str, str] = {
    ".json": "json",
    ".txt": "txt",
    ".text": "txt",
    ".md": "md",
    ".markdown": "md",
    ".adoc": "adoc",
    ".asciidoc": "adoc",
    ".html": "html",
    ".htm": "html",
    ".xml": "xml",
    ".hocr": "xml",
}

READING_DIRECTIONS = ["auto", "ltr", "rtl", "ttb-rtl", "ttb-ltr"]


def _setup_logging(quiet: bool = False) -> None:
    """Configure the logging of the `doctr` package for the CLI

    Only the library logger is configured, so that the CLI output stays free of the third-party
    logs the root logger would otherwise pick up.

    Args:
        quiet: whether only errors should be logged
    """
    doctr_logger = logging.getLogger("doctr")

    # `main` can be called several times in the same process, so the previous handler is replaced
    for handler in list(doctr_logger.handlers):
        if handler.name == _CLI_HANDLER_NAME:
            doctr_logger.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.set_name(_CLI_HANDLER_NAME)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    doctr_logger.addHandler(handler)
    doctr_logger.setLevel(logging.ERROR if quiet else logging.INFO)


def _resolve_format(args: argparse.Namespace) -> str:
    """Resolve the canonical export format, inferring it from the output extension if needed

    Args:
        args: the parsed command-line arguments

    Returns:
        one of 'json', 'txt', 'md', 'adoc', 'html', 'xml'
    """
    if args.format is not None:
        return FORMAT_ALIASES[args.format.strip().lower()]
    return SUFFIX_ALIASES.get(Path(args.output).suffix.lower(), "json")


def _load_document(args: argparse.Namespace) -> ConcatSource:
    """Open every input as a single lazy document: pages are only decoded when they are processed

    Args:
        args: the parsed command-line arguments

    Returns:
        the concatenation of the inputs, decoding its pages on demand
    """
    pdf_kwargs: dict[str, Any] = {"scale": args.pdf_scale, "password": args.pdf_password}

    sources: list[PageSource] = []
    for input_path in args.input_path:
        try:
            if input_path.lower().startswith(("http://", "https://")):
                sources.append(DocumentFile.from_url(input_path, lazy=True, **pdf_kwargs))
            elif _is_pdf(input_path):
                # A PDF from its extension, or from its header for a file without any (e.g. `scan`)
                sources.append(DocumentFile.from_pdf(input_path, lazy=True, **pdf_kwargs))
            elif Path(input_path).is_dir():
                # A folder is expanded to the PDFs and the images it contains (non-recursively, sorted by name). With
                # `--on_error skip`, the files that cannot be read are skipped with a warning naming them
                folder = DocumentFile.from_files(input_path, lazy=True, pdf_kwargs=pdf_kwargs, on_error=args.on_error)
                if len(folder) == 0:
                    logger.error(f"No readable PDF or image found in {input_path}")
                    sys.exit(1)
                sources.append(folder)
            else:
                sources.append(DocumentFile.from_images(input_path, lazy=True))
            logger.info(f"Document loaded successfully from {input_path}")
        except FileNotFoundError:
            logger.error(f"File not found: {input_path}")
            sys.exit(1)
        except ValueError as e:
            # The error names the faulty file, e.g. among the files of a folder
            logger.error(f"File could not be read as a valid image or PDF: {input_path} ({e})")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Error occurred while loading the document: {e}")
            sys.exit(1)

    return ConcatSource(sources)


def _predict(model: Any, doc: ConcatSource, args: argparse.Namespace) -> tuple[Document, Exception | None]:
    """Run the predictor on the document chunk by chunk, with a progress bar

    Invalid files are reported by `_load_document`: only a page that cannot be decoded (e.g. an image with a valid
    header but corrupted content) or an input deleted in the meantime fails here. With `--on_error skip`, such a page
    is skipped with a warning. Otherwise the run stops at that page, and the pages before it are returned with the
    error, so that they are not lost. Other errors (e.g. raised by the models) propagate as-is.

    Args:
        model: the predictor
        doc: the lazy document
        args: the parsed command-line arguments

    Returns:
        the predicted document, and the error that stopped the run (if any)
    """
    pages: list[Any] = []
    skipped: list[int] = []
    error: Exception | None = None
    with tqdm(total=len(doc), unit="page", desc="OCR", disable=args.quiet, file=sys.stderr) as progress:

        def _skip(page_idx: int, page_error: Exception) -> None:
            skipped.append(page_idx)
            logger.warning(f"Skipping page {page_idx + 1} of {len(doc)}: {page_error}")
            progress.update(1)

        try:
            for page in model.stream(doc, on_error=_skip if args.on_error == "skip" else "raise"):
                pages.append(page)
                progress.update(1)
        except (FileNotFoundError, PageDecodeError) as e:
            error = e
        finally:
            doc.close()
    if skipped:
        logger.warning(f"{len(skipped)} of {len(doc)} page(s) could not be read and were skipped")
    return Document(pages=pages), error


def _resolve_device(device: str | None) -> torch.device:
    """Resolve the device the models should be loaded on

    Args:
        device: the `--device` value

    Returns:
        the resolved torch device
    """
    if device is None or device.strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        return torch.device(device)
    except (RuntimeError, ValueError) as e:
        logger.error(f"Invalid device '{device}': {e}")
        sys.exit(1)


def _set_thresholds(model: Any, args: argparse.Namespace) -> None:
    """Override the post-processing thresholds of the detection model

    Args:
        model: the predictor
        args: the parsed command-line arguments
    """
    if args.bin_thresh is None and args.box_thresh is None:
        return

    det_model = getattr(getattr(model, "det_predictor", None), "model", None)
    postprocessor = getattr(det_model, "postprocessor", None)
    if postprocessor is None:
        logger.warning("The detection model exposes no postprocessor: --bin_thresh & --box_thresh are ignored")
        return

    if args.bin_thresh is not None:
        postprocessor.bin_thresh = args.bin_thresh
    if args.box_thresh is not None:
        postprocessor.box_thresh = args.box_thresh


def _to_device(model: Any, args: argparse.Namespace) -> Any:
    """Load the predictor on the requested device

    Args:
        model: the predictor
        args: the parsed command-line arguments

    Returns:
        the predictor, loaded on the requested device
    """
    device = _resolve_device(args.device)
    try:
        model = model.to(device)
        if device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 0):
            model = model.bfloat16()
            logger.info(f"Model loaded on {device} with bfloat16 precision")
    except (RuntimeError, AssertionError, ValueError) as e:
        logger.error(f"Could not load the model on device '{device}': {e}")
        sys.exit(1)
    logger.info(f"Model loaded on {device}")
    return model


def _build_predictor(args: argparse.Namespace) -> Any:
    """Instantiate the OCR predictor matching the requested options

    Args:
        args: the parsed command-line arguments

    Returns:
        the predictor
    """
    # Region masking is resolved by the layout model, so it has to be enabled along with `ignore_regions`
    detect_layout = args.detect_layout or bool(args.ignore_regions)
    if detect_layout and not args.detect_layout:
        logger.info("--ignore_regions requires the layout model: layout detection has been enabled")

    kwargs: dict[str, Any] = {
        "det_arch": args.det_arch,
        "reco_arch": args.reco_arch,
        "pretrained": True,
        "assume_straight_pages": args.assume_straight_pages,
        "preserve_aspect_ratio": args.preserve_aspect_ratio,
        "symmetric_pad": args.symmetric_pad,
        "export_as_straight_boxes": args.export_as_straight_boxes,
        "detect_orientation": args.detect_orientation,
        "straighten_pages": args.straighten_pages,
        "detect_language": args.detect_language,
        "detect_font_style": args.detect_font_style,
        "detect_layout": detect_layout,
        "layout_arch": args.layout_arch,
        "table_arch": args.table_arch,
        "ignore_regions": args.ignore_regions or None,
        "det_bs": args.det_bs,
        "reco_bs": args.reco_bs,
        "confidence_aggregation": args.confidence_aggregation,
        # `_OCRPredictor` keyword args
        "disable_page_orientation": args.disable_page_orientation,
        "disable_crop_orientation": args.disable_crop_orientation,
        "preserve_original_coords": args.preserve_original_coords,
        "page_chunk_size": args.page_chunk_size,
        # `DocumentBuilder` keyword args
        "resolve_lines": args.resolve_lines,
        "resolve_blocks": args.resolve_blocks,
        "paragraph_break": args.paragraph_break,
        "keep_reading_order": args.keep_reading_order,
    }

    model = ocr_predictor(detect_tables=args.detect_tables, detect_formulas=args.detect_formulas, **kwargs)

    _set_thresholds(model, args)
    return _to_device(model, args)


def _default_image_dir(output: str) -> Path:
    """Return the default image directory in 'referenced' mode: `<output name>_images`, next to the output

    Args:
        output: the `--output` value

    Returns:
        the image directory
    """
    path = Path(output)
    return path.with_name(f"{path.stem}_images")


def _figure_encoder(args: argparse.Namespace) -> FigureEncoder:
    """Build the figure encoder of the Markdown, AsciiDoc and HTML exports (links relative to the output file)

    Args:
        args: the parsed command-line arguments

    Returns:
        the figure encoder
    """
    if args.images != "referenced":
        return FigureEncoder(args.images, image_format=args.image_format)
    image_dir = Path(args.image_dir) if args.image_dir is not None else _default_image_dir(args.output)
    output_dir = Path(args.output).parent
    try:
        path_prefix = os.path.relpath(image_dir.absolute(), output_dir.absolute())
    except ValueError:  # pragma: no cover (Windows: image directory on another drive)
        path_prefix = str(image_dir.absolute())
    return FigureEncoder("referenced", image_dir=image_dir, path_prefix=path_prefix, image_format=args.image_format)


def _export_kwargs(fmt: str, args: argparse.Namespace) -> dict[str, Any]:
    """Build the keyword arguments accepted by the exporter of the requested format

    Args:
        fmt: the canonical export format
        args: the parsed command-line arguments

    Returns:
        the keyword arguments to pass to `Document.export_as`
    """
    kwargs: dict[str, Any] = {}
    if fmt in {"json", "xml"}:
        kwargs["reading_order"] = args.reading_order
    if fmt == "xml":
        kwargs["file_title"] = args.file_title
    if fmt in {"txt", "md", "adoc", "html", "xml"}:
        kwargs["direction"] = args.direction
    if fmt in {"md", "adoc"}:
        kwargs["escape"] = args.escape
    if fmt in {"txt", "md", "adoc", "html"}:
        kwargs["include_furniture"] = args.include_furniture
    if fmt in {"md", "adoc", "html"}:
        kwargs["images"] = _figure_encoder(args)
    if fmt in {"md", "adoc", "html", "xml"}:
        kwargs["font_style"] = args.font_style_markup
    return kwargs


def _xml_paths(output: str, num_pages: int, page_indices: list[int] | None = None) -> list[Path]:
    """Build one output path per page, since hOCR describes a single page per file

    Args:
        output: the `--output` value
        num_pages: the number of exported pages
        page_indices: the index of each exported page in the input, so that the file names keep matching the pages
            when some of them were skipped (defaults to `range(num_pages)`)

    Returns:
        the list of paths to write to
    """
    path = Path(output)
    if num_pages <= 1:
        return [path]
    indices = range(num_pages) if page_indices is None else page_indices
    return [path.with_name(f"{path.stem}_page_{idx + 1}{path.suffix}") for idx in indices]


def _save_results(result: Any, fmt: str, args: argparse.Namespace) -> None:
    """Export the predictions and write them to disk

    Args:
        result: the document returned by the predictor
        fmt: the canonical export format
        args: the parsed command-line arguments
    """
    kwargs = _export_kwargs(fmt, args)
    try:
        exported = result.export_as(fmt, **kwargs)
    except Exception as e:
        logger.error(f"Results could not be exported as '{fmt}': {e}")
        sys.exit(1)
    encoder = kwargs.get("images")
    if isinstance(encoder, FigureEncoder) and encoder.written:
        logger.info(f"{len(encoder.written)} figure(s) saved to {encoder.image_dir}")

    try:
        if fmt == "xml":
            # `export_as_xml` returns one (bytes, ElementTree) tuple per page
            paths = _xml_paths(args.output, len(exported), [page.page_idx for page in result.pages])
            for path, (xml_bytes, _) in zip(paths, exported):
                path.write_bytes(xml_bytes)
            logger.info(f"Results saved to {', '.join(str(path) for path in paths)}")
        else:
            with open(args.output, "w", encoding="utf-8") as f:
                if fmt == "json":
                    json.dump(exported, f, indent=args.indent, ensure_ascii=False)
                else:
                    f.write(exported)
            logger.info(f"Results saved to {args.output}")
    except FileNotFoundError:
        logger.error(f"Could not write output file at given path: {args.output}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Results could not be saved: {e}")
        sys.exit(1)


def main(argv=None):
    """Main function for the docTR CLI tool"""
    # parse command-line arguments and set up the model
    args = _parse_args(argv)
    _setup_logging(args.quiet)

    fmt = _resolve_format(args)

    # open the inputs first (pages are decoded on demand): missing or invalid files fail before the models load
    doc = _load_document(args)

    model = _build_predictor(args)

    # perform OCR
    logger.info(f"Performing OCR on {len(doc)} page(s)...")
    result, error = _predict(model, doc, args)

    if error is not None:
        logger.error(f"File could not be read as a valid image or PDF: {error}")
        if not result.pages:
            sys.exit(1)
        # Do not lose the pages processed before the error
        logger.error(
            f"Saving the results of the {len(result.pages)} page(s) processed before the error "
            "(pass `--on_error skip` to skip the pages that cannot be read)"
        )

    # save results to the requested format
    _save_results(result, fmt, args)
    if error is not None:
        sys.exit(1)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="docTR CLI tool for OCR prediction on images and PDFs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--version", action="version", version=f"docTR {__version__}")

    # required input path(s)
    parser.add_argument(
        "--input_path",
        type=str,
        nargs="+",
        required=True,
        help="paths to images, PDFs or folders of those (non-recursive, sorted by name), or URLs of web pages",
    )
    parser.add_argument("--pdf_password", type=str, default=None, help="password to unlock encrypted PDF files")
    parser.add_argument("--pdf_scale", type=int, default=2, help="PDF rendering scale (1 corresponds to 72dpi)")

    # architecture selection
    parser.add_argument(
        "--det_arch",
        type=str,
        default="fast_base",
        help="name of the detection architecture or the model itself to use",
    )
    parser.add_argument(
        "--reco_arch",
        type=str,
        default="crnn_vgg16_bn",
        help="name of the recognition architecture or the model itself to use",
    )
    parser.add_argument("--layout_arch", type=str, default="lw_detr_s", help="name of the layout architecture to use")
    parser.add_argument(
        "--table_arch",
        type=str,
        default="tablecenternet",
        help="name of the table structure architecture to use (with --detect_tables)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="device to load the models on, e.g. 'cpu', 'cuda', 'cuda:1' or 'mps' ('auto' picks a GPU if available)",
    )

    # processing options
    parser.add_argument(
        "--assume_straight_pages",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="assume only straight pages without rotated textual elements",
    )
    parser.add_argument(
        "--straighten_pages", action="store_true", help="attempt to straighten skewed pages before analysis"
    )
    parser.add_argument(
        "--preserve_aspect_ratio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="preserve aspect ratio when resizing pages",
    )
    parser.add_argument(
        "--symmetric_pad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply symmetric padding",
    )
    parser.add_argument(
        "--bin_thresh",
        type=float,
        default=None,
        help="binarization threshold of the detection segmentation map (defaults to the architecture value)",
    )
    parser.add_argument(
        "--box_thresh",
        type=float,
        default=None,
        help="minimal objectness score to consider a detected box (defaults to the architecture value)",
    )
    parser.add_argument(
        "--confidence_aggregation",
        type=str,
        default=None,
        choices=list(_CONFIDENCE_AGGREGATIONS),
        help="aggregation method of the character probabilities into the word confidence (defaults to the method of "
        "the recognition architecture)",
    )
    parser.add_argument("--det_bs", type=int, default=2, help="batch size for detection")
    parser.add_argument("--reco_bs", type=int, default=128, help="batch size for recognition")
    parser.add_argument(
        "--page_chunk_size",
        type=int,
        default=32,
        help="number of pages decoded & processed at once: bounds the memory footprint on long documents",
    )
    parser.add_argument(
        "--on_error",
        type=str,
        default="raise",
        choices=["raise", "skip"],
        help="what to do with a file of a folder or a page that cannot be read: stop with an error (the results of "
        "the pages processed so far are still saved), or skip it with a warning",
    )
    parser.add_argument("--detect_orientation", action="store_true", help="automatically detect page orientation")
    parser.add_argument("--detect_language", action="store_true", help="detect language of the text")
    parser.add_argument(
        "--detect_font_style",
        action="store_true",
        help="classify the font style of each word (bold, italic, underline, strikethrough, colors, font family), "
        "rendered in the Markdown, HTML, AsciiDoc and hOCR exports (cf. --font_style_markup)",
    )
    parser.add_argument("--detect_layout", action="store_true", help="attach the detected layout regions to each page")
    parser.add_argument(
        "--detect_tables",
        action="store_true",
        help="regroup the words of the detected tables into structured tables (enables the layout model)",
    )
    parser.add_argument(
        "--detect_formulas",
        action="store_true",
        help="read the detected formulas as LaTeX, exported as display math (enables the layout model)",
    )
    parser.add_argument(
        "--ignore_regions",
        type=str,
        nargs="+",
        default=None,
        metavar="CLASS",
        help="layout class names to mask out before detection & recognition (enables the layout model), "
        "e.g. Picture Table",
    )
    parser.add_argument(
        "--export_as_straight_boxes",
        action="store_true",
        help="export rotated predictions as straight boxes (only with --no-assume_straight_pages)",
    )
    parser.add_argument(
        "--preserve_original_coords",
        action="store_true",
        help="map the boxes back to the original page coordinates (only with --straighten_pages)",
    )
    parser.add_argument("--disable_page_orientation", action="store_true", help="disable the page orientation model")
    parser.add_argument("--disable_crop_orientation", action="store_true", help="disable the crop orientation model")

    # document assembling options
    parser.add_argument(
        "--resolve_lines",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="automatically group words into lines",
    )
    parser.add_argument("--resolve_blocks", action="store_true", help="automatically group lines into blocks")
    parser.add_argument(
        "--paragraph_break",
        type=float,
        default=0.035,
        help="relative length of the minimum space separating paragraphs",
    )
    parser.add_argument(
        "--keep_reading_order", action="store_true", help="arrange the content of every page in reading order"
    )

    # output options
    parser.add_argument("--output", type=str, default="results.json", help="path to output the results")
    parser.add_argument(
        "--format",
        type=str,
        default=None,
        choices=sorted(FORMAT_ALIASES),
        help="export format (inferred from the --output extension, or JSON, when not set)",
    )
    parser.add_argument(
        "--direction", type=str, default="auto", choices=READING_DIRECTIONS, help="reading direction of the document"
    )
    parser.add_argument(
        "--reading_order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="linearize the content in reading order (JSON & hOCR exports)",
    )
    parser.add_argument(
        "--escape",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="escape the characters carrying a structural meaning (Markdown & AsciiDoc exports)",
    )
    parser.add_argument(
        "--include_furniture",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include page headers, page footers and footnotes (text-like exports)",
    )
    parser.add_argument(
        "--font_style_markup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mark up the font style detected with --detect_font_style (Markdown, AsciiDoc, HTML & hOCR exports): "
        "--no-font_style_markup exports the plain text",
    )
    parser.add_argument(
        "--images",
        type=str,
        default="placeholder",
        choices=list(IMAGE_MODES),
        help="how figures are rendered in the Markdown, AsciiDoc and HTML exports (requires the layout model)",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="directory of the figures with --images referenced (default: '<output name>_images' next to the output)",
    )
    parser.add_argument(
        "--image_format",
        type=str,
        default="png",
        choices=list(IMAGE_FORMATS),
        help="file format of the figures (--images embedded or referenced)",
    )
    parser.add_argument(
        "--file_title", type=str, default="docTR - XML export (hOCR)", help="title of the exported hOCR files"
    )
    parser.add_argument("--indent", type=int, default=4, help="indentation of the JSON export")
    parser.add_argument("--quiet", action="store_true", help="only log errors")

    args = parser.parse_args(argv)

    if args.image_dir is not None and args.images != "referenced":
        parser.error("--image_dir is only used with --images referenced")

    # The hOCR exporter only supports straight boxes: fail now rather than after the whole OCR
    if _resolve_format(args) == "xml" and not (args.assume_straight_pages or args.export_as_straight_boxes):
        parser.error("--no-assume_straight_pages requires --export_as_straight_boxes for the hOCR (XML) export")

    for name in ("bin_thresh", "box_thresh"):
        value = getattr(args, name)
        if value is not None and not 0.0 <= value <= 1.0:
            parser.error(f"--{name} must be between 0 and 1")

    if args.page_chunk_size < 1:
        parser.error("--page_chunk_size must be a positive integer")

    return args


if __name__ == "__main__":
    main()
