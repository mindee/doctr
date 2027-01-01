# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import os
import pickle
import shutil
from array import array
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, NoReturn, overload

from doctr.io.image import get_img_shape
from doctr.utils import Sample, download_from_url
from doctr.utils.data import file_name_from_url

__all__ = ["_AbstractDataset", "_VisionDataset"]


class _PackedSamples(Sequence):
    """List-like storage of the samples of a dataset, pickled into a single byte buffer.

    A list of Python objects is copied into every DataLoader worker: a worker updates the reference count of each
    sample it reads, which writes to the memory pages of the list (copy-on-write), so that each worker ends up with its
    own copy (several GB with millions of samples). The bytes of a buffer are only read, and stay shared.

    It reads like a list (index, slice, iteration), and samples are added with `append` / `extend`. Each read returns a
    new object: modifying it does not change the stored sample. Stored samples cannot be replaced or removed: assign a
    new list to `dataset.data` instead.

    Args:
        samples: the samples to store
    """

    def __init__(self, samples: Iterable[Any] = ()) -> None:
        self._buffer = bytearray()
        self._offsets = array("q", [0])
        self.extend(samples)

    def append(self, sample: Any) -> None:
        self._buffer += pickle.dumps(sample, protocol=pickle.HIGHEST_PROTOCOL)
        self._offsets.append(len(self._buffer))

    def extend(self, samples: Iterable[Any]) -> None:
        for sample in samples:
            self.append(sample)

    def __len__(self) -> int:
        return len(self._offsets) - 1

    @overload
    def __getitem__(self, index: int) -> Any: ...

    @overload
    def __getitem__(self, index: slice) -> list[Any]: ...

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("sample index out of range")
        return pickle.loads(memoryview(self._buffer)[self._offsets[index] : self._offsets[index + 1]])

    def _read_only(self, *args: Any) -> NoReturn:
        raise TypeError(
            "the samples of a dataset cannot be changed in place: add samples with `dataset.data.append` / "
            "`dataset.data.extend`, or assign a new list to `dataset.data`"
        )

    __setitem__ = __delitem__ = __iadd__ = _read_only

    def __iter__(self) -> Iterator[Any]:
        for index in range(len(self)):
            yield self[index]


class _AbstractDataset:
    _pre_transforms: Callable[[Any, Any], tuple[Any, Any]] | None = None

    def __init__(
        self,
        root: str | Path,
        img_transforms: Callable[[Sample], Sample] | None = None,
        sample_transforms: Callable[[Sample], Sample] | None = None,
        pre_transforms: Callable[[Any, Any], tuple[Any, Any]] | None = None,
    ) -> None:
        if not Path(root).is_dir():
            raise ValueError(f"expected a path to a reachable folder: {root}")

        self.root = root
        self.img_transforms = img_transforms
        self.sample_transforms = sample_transforms
        self._pre_transforms = pre_transforms
        self._get_img_shape = get_img_shape

    @property
    def data(self) -> _PackedSamples:
        """The (image, target) samples of the dataset, shared by the DataLoader workers instead of copied into each"""
        if "_samples" not in self.__dict__:
            self._samples = _PackedSamples()
        return self._samples

    @data.setter
    def data(self, samples: Iterable[Any]) -> None:
        self._samples = samples if isinstance(samples, _PackedSamples) else _PackedSamples(samples)

    def _merge_samples(self, ds: "_AbstractDataset") -> None:
        """Append the samples of another dataset of image files: the image paths become absolute and the root '/'"""
        if Path(self.root) != Path("/"):
            # Once: our own paths become absolute (a relative one would be read from the new root)
            root = Path(self.root).absolute()
            self.data = [(str(root.joinpath(img_path)), target) for img_path, target in self.data]
            self.root = Path("/")
        root = Path(ds.root).absolute()
        self.data.extend((str(root.joinpath(img_path)), target) for img_path, target in ds.data)

    def __len__(self) -> int:
        return len(self.data)

    def _read_sample(self, index: int) -> tuple[Any, Any]:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Sample:
        # Read image
        img, target = self._read_sample(index)
        mask = None

        # Pre-transforms (format conversion at run-time etc.)
        if self._pre_transforms is not None:
            img, target = self._pre_transforms(img, target)

        sample = Sample(image=img, mask=mask, target=target)

        if self.img_transforms is not None:
            sample = self.img_transforms(sample)

        if self.sample_transforms is not None:
            sample = self.sample_transforms(sample)

        return sample

    def extra_repr(self) -> str:
        return ""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.extra_repr()})"


class _VisionDataset(_AbstractDataset):
    """Implements an abstract dataset

    Args:
        url: URL of the dataset
        file_name: name of the file once downloaded
        file_hash: expected SHA256 of the file
        extract_archive: whether the downloaded file is an archive to be extracted
        download: whether the dataset should be downloaded if not present on disk
        overwrite: whether the archive should be re-extracted
        cache_dir: cache directory
        cache_subdir: subfolder to use in the cache
    """

    def __init__(
        self,
        url: str,
        file_name: str | None = None,
        file_hash: str | None = None,
        extract_archive: bool = False,
        download: bool = False,
        overwrite: bool = False,
        cache_dir: str | None = None,
        cache_subdir: str | None = None,
        **kwargs: Any,
    ) -> None:
        cache_dir = (
            str(os.environ.get("DOCTR_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "doctr")))
            if cache_dir is None
            else cache_dir
        )

        cache_subdir = "datasets" if cache_subdir is None else cache_subdir

        file_name = file_name if isinstance(file_name, str) else file_name_from_url(url)
        # Download the file if not present
        archive_path: str | Path = os.path.join(cache_dir, cache_subdir, file_name)

        if not os.path.exists(archive_path) and not download:
            raise ValueError("the dataset needs to be downloaded first with download=True")

        archive_path = download_from_url(url, file_name, file_hash, cache_dir=cache_dir, cache_subdir=cache_subdir)

        # Extract the archive
        if extract_archive:
            archive_path = Path(archive_path)
            dataset_path = archive_path.parent.joinpath(archive_path.stem)
            if not dataset_path.is_dir() or overwrite:
                if archive_path.suffix == ".zip":
                    shutil.unpack_archive(archive_path, dataset_path)
                else:
                    # Keep tar members inside the dataset folder (the default from Python 3.14)
                    shutil.unpack_archive(archive_path, dataset_path, filter="data")

        super().__init__(dataset_path if extract_archive else archive_path, **kwargs)
