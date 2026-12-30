import pytest_asyncio
import requests
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest_asyncio.fixture(scope="session")
def mock_recognition_image(tmpdir_factory):
    url = "https://user-images.githubusercontent.com/76527547/117133599-c073fa00-ada4-11eb-831b-412de4d28341.jpeg"
    return requests.get(url).content


@pytest_asyncio.fixture(scope="session")
def mock_detection_image(tmpdir_factory):
    url = "https://user-images.githubusercontent.com/76527547/117319856-fc35bf00-ae8b-11eb-9b51-ca5aba673466.jpg"
    return requests.get(url).content


@pytest_asyncio.fixture(scope="session")
def mock_txt_file(tmpdir_factory):
    txt_file = tmpdir_factory.mktemp("data").join("mock.txt")
    txt_file.write("mock text")
    return txt_file.read("rb")


@pytest_asyncio.fixture(scope="function")
async def test_app_asyncio():
    # for httpx>=20, follow_redirects=True (cf. https://github.com/encode/httpx/releases/tag/0.20.0)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", follow_redirects=True) as ac:
        yield ac  # testing happens here


@pytest_asyncio.fixture(scope="function")
def mock_detection_response():
    return {
        "box": {
            "name": "117319856-fc35bf00-ae8b-11eb-9b51-ca5aba673466.jpg",
            "geometries": [
                [0.823154804640266, 0.1845703125, 0.9046340075196493, 0.2021484375],
                [0.7513426258313181, 0.18359375, 0.8203927977629988, 0.2021484375],
            ],
        },
        "poly": {
            "name": "117319856-fc35bf00-ae8b-11eb-9b51-ca5aba673466.jpg",
            "geometries": [
                [
                    0.8217737169118717,
                    0.1845702975988388,
                    0.9004909129139878,
                    0.1845702975988388,
                    0.9004909129139878,
                    0.2001952975988388,
                    0.8217737169118717,
                    0.2001952975988388,
                ],
                [
                    0.7513426258313181,
                    0.18359375,
                    0.8176307908857315,
                    0.18359375,
                    0.8176307908857315,
                    0.2001953125,
                    0.7513426258313181,
                    0.2001953125,
                ],
            ],
        },
    }


@pytest_asyncio.fixture(scope="function")
def mock_kie_response():
    return {
        "box": {
            "name": "117319856-fc35bf00-ae8b-11eb-9b51-ca5aba673466.jpg",
            "orientation": {"value": None, "confidence": None},
            "language": {"value": None, "confidence": None},
            "dimensions": [2339, 1654],
            "layout": [],
            "predictions": [
                {
                    "class_name": "words",
                    "items": [
                        {
                            "confidence": 1.0,
                            "crop_orientation": {"confidence": None, "value": 0},
                            "geometry": [0.7513426258313181, 0.18359375, 0.8203927977629988, 0.2021484375],
                            "objectness_score": 0.61,
                            "value": "Hello",
                        },
                        {
                            "confidence": 1.0,
                            "crop_orientation": {"confidence": None, "value": 0},
                            "geometry": [0.823154804640266, 0.1845703125, 0.9046340075196493, 0.2021484375],
                            "objectness_score": 0.62,
                            "value": "world!",
                        },
                    ],
                }
            ],
        },
        "poly": {
            "name": "117319856-fc35bf00-ae8b-11eb-9b51-ca5aba673466.jpg",
            "orientation": {"value": None, "confidence": None},
            "language": {"value": None, "confidence": None},
            "dimensions": [2339, 1654],
            "layout": [],
            "predictions": [
                {
                    "class_name": "words",
                    "items": [
                        {
                            "confidence": 1.0,
                            "crop_orientation": {"confidence": 1.0, "value": 0},
                            "geometry": [
                                0.7513426258313181,
                                0.18359375,
                                0.8176307908857315,
                                0.18359375,
                                0.8176307908857315,
                                0.2001953125,
                                0.7513426258313181,
                                0.2001953125,
                            ],
                            "objectness_score": 0.71,
                            "value": "Hello",
                        },
                        {
                            "confidence": 1.0,
                            "crop_orientation": {"confidence": 0.98, "value": 0},
                            "geometry": [
                                0.8217737169118717,
                                0.1845702975988388,
                                0.9004909129139878,
                                0.1845702975988388,
                                0.9004909129139878,
                                0.2001952975988388,
                                0.8217737169118717,
                                0.2001952975988388,
                            ],
                            "objectness_score": 0.69,
                            "value": "world!",
                        },
                    ],
                }
            ],
        },
    }


@pytest_asyncio.fixture(scope="function")
def mock_ocr_response():
    return {
        "box": {
            "name": "117319856-fc35bf00-ae8b-11eb-9b51-ca5aba673466.jpg",
            "orientation": {"value": None, "confidence": None},
            "language": {"value": None, "confidence": None},
            "dimensions": [2339, 1654],
            "layout": [],
            "tables": [],
            "items": [
                {
                    "blocks": [
                        {
                            "geometry": [0.7513426258313181, 0.18359375, 0.9046340075196493, 0.2021484375],
                            "lines": [
                                {
                                    "geometry": [0.7513426258313181, 0.18359375, 0.9046340075196493, 0.2021484375],
                                    "objectness_score": 0.61,
                                    "words": [
                                        {
                                            "confidence": 1.0,
                                            "crop_orientation": {"confidence": None, "value": 0},
                                            "geometry": [
                                                0.7513426258313181,
                                                0.18359375,
                                                0.8203927977629988,
                                                0.2021484375,
                                            ],
                                            "objectness_score": 0.61,
                                            "value": "Hello",
                                        },
                                        {
                                            "confidence": 1.0,
                                            "crop_orientation": {"confidence": None, "value": 0},
                                            "geometry": [
                                                0.823154804640266,
                                                0.1845703125,
                                                0.9046340075196493,
                                                0.2021484375,
                                            ],
                                            "objectness_score": 0.62,
                                            "value": "world!",
                                        },
                                    ],
                                }
                            ],
                            "objectness_score": 0.61,
                        }
                    ]
                }
            ],
        },
        "poly": {
            "name": "117319856-fc35bf00-ae8b-11eb-9b51-ca5aba673466.jpg",
            "orientation": {"value": None, "confidence": None},
            "language": {"value": None, "confidence": None},
            "dimensions": [2339, 1654],
            "layout": [],
            "tables": [],
            "items": [
                {
                    "blocks": [
                        {
                            "geometry": [
                                0.7513426542282104,
                                0.18359375,
                                0.9004908800125122,
                                0.18359375,
                                0.9004908800125122,
                                0.2001953125,
                                0.7513426542282104,
                                0.2001953125,
                            ],
                            "lines": [
                                {
                                    "geometry": [
                                        0.7513426542282104,
                                        0.18359375,
                                        0.9004908800125122,
                                        0.18359375,
                                        0.9004908800125122,
                                        0.2001953125,
                                        0.7513426542282104,
                                        0.2001953125,
                                    ],
                                    "objectness_score": 0.7,
                                    "words": [
                                        {
                                            "confidence": 1.0,
                                            "crop_orientation": {"confidence": 1.0, "value": 0},
                                            "geometry": [
                                                0.7513426258313181,
                                                0.18359375,
                                                0.8176307908857315,
                                                0.18359375,
                                                0.8176307908857315,
                                                0.2001953125,
                                                0.7513426258313181,
                                                0.2001953125,
                                            ],
                                            "objectness_score": 0.71,
                                            "value": "Hello",
                                        },
                                        {
                                            "confidence": 1.0,
                                            "crop_orientation": {"confidence": 0.98, "value": 0},
                                            "geometry": [
                                                0.8217737169118717,
                                                0.1845702975988388,
                                                0.9004909129139878,
                                                0.1845702975988388,
                                                0.9004909129139878,
                                                0.2001952975988388,
                                                0.8217737169118717,
                                                0.2001952975988388,
                                            ],
                                            "objectness_score": 0.69,
                                            "value": "world!",
                                        },
                                    ],
                                }
                            ],
                            "objectness_score": 0.7,
                        }
                    ]
                }
            ],
        },
    }
