import numpy as np
import pytest
from PIL import Image

from doctr.datasets import utils


@pytest.mark.parametrize(
    "input_str, vocab, output_str",
    [
        ["f orêt", "latin", "foret"],
        ["f or êt", "french", "forêt"],
        ["¢¾©téØßřůž", "french", "¢■■té■■ruz"],
        ["Ûæëð", "french", "Û■ë■"],
        ["Ûæë<àð", "latin", "U■e<a■"],
        ["Ûm@læ5€ëð", "currency", "■■■■■■€■■"],
        ["Ûtë3p2ð", "digits", "■■■3■2■"],
    ],
)
def test_translate(input_str, vocab, output_str):
    out = utils.translate(input_str, vocab, unknown_char="■")
    assert out == output_str


def test_translate_unknown_vocab():
    with pytest.raises(KeyError):
        utils.translate("test", "unknown_vocab")


@pytest.mark.parametrize(
    "input_str",
    [
        "frtvorêt",
        "for98€t",
        "uéîUY",
        "ÛAZ$£ë",
    ],
)
def test_encode_decode(input_str):
    mapping = """3K}7eé;5àÎYho]QwV6qU~W"XnbBvcADfËmy.9ÔpÛ*{CôïE%M4#ÈR:g@T$x?0î£|
        za1ù8,OG€P-kçHëÀÂ2É/ûIJ\'j(LNÙFut[)èZs+&°Sd=Ï!<â_Ç>rêi`l"""
    encoded = utils.encode_string(input_str, mapping)
    decoded = utils.decode_sequence(encoded, mapping)
    assert decoded == input_str


def test_encode_string_unknown_char():
    with pytest.raises(ValueError):
        utils.encode_string("abc", "xyz")


def test_encode_string_nfc_fallback():
    # A label with code points that are not in the vocab is encoded through its NFC form
    vocab = "क\u093cख"
    assert utils.encode_string("\u0958ख", vocab) == [0, 1, 2]
    # A label already in the vocab is encoded as it is, even if the vocab is not NFC
    assert utils.encode_string("\u0958", "\u0958") == [0]
    with pytest.raises(ValueError):
        utils.encode_string("\u095a", vocab)


def test_encode_string_duplicate_vocab_chars():
    # Duplicated characters map to their first occurrence, like str.index
    assert utils.encode_string("aba", "aba") == [0, 1, 0]


def test_decode_sequence():
    mapping = "abcdef"
    with pytest.raises(TypeError):
        utils.decode_sequence(123, mapping)
    with pytest.raises(AssertionError):
        utils.decode_sequence(np.array([2, 10]), mapping)
    with pytest.raises(AssertionError):
        utils.decode_sequence(np.array([2, 4.5]), mapping)
    # negative indices (such as the default EOS of -1) are not wrapped around to the last chars of the mapping
    with pytest.raises(AssertionError):
        utils.decode_sequence(np.array([2, -1]), mapping)
    with pytest.raises(AssertionError):
        utils.decode_sequence([2, -1], mapping)
    with pytest.raises(AssertionError):
        utils.decode_sequence([2, 10], mapping)

    assert utils.decode_sequence([3, 4, 3, 4], mapping) == "dede"
    assert utils.decode_sequence(np.array([3, 4, 3, 4], dtype=np.int64), mapping) == "dede"
    assert utils.decode_sequence(np.array([3, 4, 3, 4], dtype=np.int32), mapping) == "dede"
    # empty sequences decode to an empty string instead of raising on .max()
    assert utils.decode_sequence(np.array([], dtype=np.int64), mapping) == ""


@pytest.mark.parametrize(
    "sequences, vocab, target_size, sos, eos, pad, dynamic_len, error, out_shape, gts",
    [
        [["cba"], "abcdef", None, None, 1, None, False, True, (1, 3), [[2, 1, 0]]],  # eos in vocab
        [["cba"], "abcdef", None, 1, -1, None, False, True, (1, 3), [[2, 1, 0]]],  # sos in vocab
        [["cba"], "abcdef", None, None, -1, 1, False, True, (1, 3), [[2, 1, 0]]],  # pad in vocab
        [["cba", "a"], "abcdef", None, None, -1, None, False, False, (2, 4), [[2, 1, 0, -1], [0, -1, -1, -1]]],
        [["cba", "a"], "abcdef", None, None, 6, None, False, False, (2, 4), [[2, 1, 0, 6], [0, 6, 6, 6]]],
        [["cba", "a"], "abcdef", 2, None, -1, None, False, False, (2, 2), [[2, 1], [0, -1]]],
        [["cba", "a"], "abcdef", 4, None, -1, None, False, False, (2, 4), [[2, 1, 0, -1], [0, -1, -1, -1]]],
        [["cba", "a"], "abcdef", 5, 7, -1, None, False, False, (2, 5), [[7, 2, 1, 0, -1], [7, 0, -1, -1, -1]]],
        [["cba", "a"], "abcdef", 6, 7, -1, None, True, False, (2, 5), [[7, 2, 1, 0, -1], [7, 0, -1, -1, -1]]],
        [["cba", "a"], "abcdef", None, 7, -1, 9, False, False, (2, 6), [[7, 2, 1, 0, -1, 9], [7, 0, -1, 9, 9, 9]]],
        [[], "abcdef", None, None, -1, None, False, False, (0, 1), []],  # empty batch
        [[], "abcdef", 4, None, -1, None, True, False, (0, 1), []],  # empty batch with a dynamic length
    ],
)
def test_encode_sequences(sequences, vocab, target_size, sos, eos, pad, dynamic_len, error, out_shape, gts):
    if error:
        with pytest.raises(ValueError):
            utils.encode_sequences(sequences, vocab, target_size, eos, sos, pad, dynamic_len)
    else:
        out = utils.encode_sequences(sequences, vocab, target_size, eos, sos, pad, dynamic_len)
        assert isinstance(out, np.ndarray)
        assert out.shape == out_shape
        assert np.all(out == np.asarray(gts)), print(out, gts)


# NOTE: main test in test_utils_geometry.py
@pytest.mark.parametrize(
    "target",
    [
        # Boxes
        {"boxes": np.random.rand(3, 4), "labels": ["a", "b", "c"]},
        # Polygons
        {"boxes": np.random.rand(3, 4, 2), "labels": ["a", "b", "c"]},
    ],
)
def test_convert_target_to_relative(target, mock_image_stream):
    img = np.array([[3, 32, 128]])  # ImageTensor
    back_img, target = utils.convert_target_to_relative(img, target)
    assert img.all() == back_img.all()
    assert (target["boxes"].all() >= 0) & (target["boxes"].all() <= 1)


# NOTE: main test in test_utils_geometry.py (extract_rcrops, extract_crops)
@pytest.mark.parametrize(
    "geoms",
    [
        # Boxes
        np.random.randint(low=1, high=20, size=(3, 4)),
        # Polygons
        np.random.randint(low=1, high=20, size=(3, 4, 2)),
    ],
)
def test_crop_bboxes_from_image(geoms, mock_image_path):
    num_crops = 3

    with pytest.raises(ValueError):
        utils.crop_bboxes_from_image(mock_image_path, geoms=np.zeros((3, 1)))

    with pytest.raises(FileNotFoundError):
        utils.crop_bboxes_from_image("123", geoms=np.zeros((2, 4)))

    cropped_imgs = utils.crop_bboxes_from_image(mock_image_path, geoms=geoms)
    # Number of crops
    assert len(cropped_imgs) == num_crops
    # Data type and shape
    assert all(isinstance(crop, np.ndarray) for crop in cropped_imgs)
    assert all(crop.ndim == 3 for crop in cropped_imgs)


def test_crop_bboxes_from_image_keeps_the_stored_frame(tmp_path):
    # The boxes of the built-in datasets refer to the pixels as stored, like those of the rotated photos of IC13
    img = np.zeros((40, 100, 3), dtype=np.uint8)
    img[:, :20] = 255  # white band on the left of the stored image
    exif = Image.Exif()
    exif[0x0112] = 6  # displayed rotated by 90 degrees
    Image.fromarray(img).save(tmp_path / "rotated.png", exif=exif)

    crops = utils.crop_bboxes_from_image(tmp_path / "rotated.png", geoms=np.array([[0, 0, 20, 40]]))
    assert crops[0].shape == (40, 20, 3)
    assert crops[0].min() == 255


def test_pre_transform_multiclass():
    img = np.zeros((20, 40, 3), dtype=np.uint8)
    boxes = np.array([[4, 2, 20, 10], [24, 4, 36, 16]], dtype=np.float32)
    classes = ["b", "a"]

    # without class_names, only the classes present in the sample, sorted
    _, target = utils.pre_transform_multiclass(img, (boxes, classes))
    assert list(target) == ["a", "b"]
    assert target["a"].shape == target["b"].shape == (1, 4)
    assert np.all((target["a"] >= 0) & (target["a"] <= 1))

    # with class_names, every class in that order, empty array for the absent ones
    _, target = utils.pre_transform_multiclass(img, (boxes, classes), class_names=["a", "b", "c"])
    assert list(target) == ["a", "b", "c"]
    assert target["c"].shape == (0, 4) and target["c"].dtype == boxes.dtype
    # the empty arrays are not shared between classes
    _, target = utils.pre_transform_multiclass(img, (np.zeros((0, 4), dtype=np.float32), []), class_names=["a", "b"])
    assert target["a"] is not target["b"]

    # a class outside class_names is an error, not a silently dropped box
    with pytest.raises(ValueError, match="unknown class"):
        utils.pre_transform_multiclass(img, (boxes, classes), class_names=["a"])


@pytest.mark.parametrize(
    "latex, tokens",
    [
        [r"\frac{a}{b^2}", ["\\frac", "{", "a", "}", "{", "b", "^", "2", "}"]],
        [
            r"\begin {array}{cc} a & b \\ c \end{array}",
            ["\\begin{array}", "{", "c", "c", "}", "a", "&", "b", "\\\\", "c", "\\end{array}"],
        ],
        [
            r"\operatorname*{max}_x \, \{x\}",
            ["\\operatorname*", "{", "m", "a", "x", "}", "_", "x", "\\,", "\\{", "x", "\\}"],
        ],
        # A star after another command is a token of its own, and TeX skips the spaces after a command name
        [r"\phi*\psi + \operatorname *{x}", ["\\phi", "*", "\\psi", "+", "\\operatorname*", "{", "x", "}"]],
        [r"a\ b", ["a", "\\space", "b"]],
        ["  ", []],
    ],
)
def test_tokenize_latex(latex, tokens):
    assert utils.tokenize_latex(latex) == tokens
    normalized = utils.normalize_latex(latex)
    assert normalized == " ".join(tokens)
    # Normalization is idempotent
    assert utils.normalize_latex(normalized) == normalized


def test_token_vocab_encoding():
    vocab = ["a", "b", "\\frac", "{", "}"]
    assert utils.encode_string("\\frac { a }  b", vocab) == [2, 3, 0, 4, 1]
    assert utils.decode_sequence([2, 3, 0, 4, 1], vocab) == "\\frac { a } b"
    with pytest.raises(ValueError):
        utils.encode_string("\\alpha", vocab)
    with pytest.raises(AssertionError):
        utils.decode_sequence([5], vocab)

    # The sequence lengths are counted in tokens
    encoded = utils.encode_sequences(["\\frac { a } { b }", "a"], vocab, eos=5, sos=6, pad=7)
    assert encoded.tolist() == [[6, 2, 3, 0, 4, 3, 1, 4, 5, 7], [6, 0, 5, 7, 7, 7, 7, 7, 7, 7]]
    encoded = utils.encode_sequences(["a b", "a"], vocab, target_size=10, eos=5, dynamic_seq_length=True)
    assert encoded.tolist() == [[0, 1, 5], [0, 5, 5]]
