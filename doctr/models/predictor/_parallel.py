# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

"""Run OCR chunks on CPU workers while keeping all models in the calling process."""

# Each worker handles one chunk and requests one model batch at a time. The caller
# services requests as they arrive, but yields predictions in the original order.
# Keep the attributes mirrored in _ModelClient in sync with what predictors read
# from their models. New model output formats also need a matching _infer path.

import atexit
import multiprocessing as mp
import os
import sys
import threading
import traceback
import warnings
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext, suppress
from copy import copy, deepcopy
from itertools import groupby
from math import ceil
from multiprocessing.connection import wait
from pickle import PicklingError  # nosec B403
from typing import Any, NamedTuple

import cv2
import numpy as np
import torch
from langdetect import DetectorFactory
from torch import nn
from torchvision.transforms import Normalize, v2

from doctr.file_utils import ENV_VARS_TRUE_VALUES
from doctr.io.sources import ImageSource, PageSource, PDFSource, _SourcePage, _UnreadablePage
from doctr.models.builder import DocumentBuilder, KIEDocumentBuilder
from doctr.models.detection._utils.pytorch import _postprocess_maps
from doctr.models.preprocessor import PreProcessor
from doctr.models.recognition.crnn.pytorch import CTCPostProcessor
from doctr.models.utils import _CompiledModule
from doctr.transforms import Resize
from doctr.utils.multithreading import _until_stopped, chunked

if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection as Connection
else:
    from multiprocessing.connection import Connection

__all__ = ["PageWorkerWarning"]

_pool_start_lock = threading.Lock()


class PageWorkerWarning(UserWarning):
    """docTR cannot start all the requested page workers."""


def _warn_workers(message: str) -> None:
    """Point to the caller for both direct PyTorch calls and stream iteration."""
    level = 2
    frame = sys._getframe(1)
    while frame and frame.f_globals.get("__name__", "").startswith(("doctr.", "torch.", "contextlib")):
        level += 1
        frame = frame.f_back
    warnings.warn(message, PageWorkerWarning, stacklevel=level)


class _Batch(NamedTuple):
    """The worker sends its shared buffer only on allocation or growth."""

    model: str
    shape: torch.Size
    buffer: torch.Tensor | None


class _ModelClient(nn.Module):
    """CPU end of a synchronous batch request. No weights cross the process boundary."""

    postprocessor: Any
    class_names: list[str]
    decoder: CTCPostProcessor | None = None

    def __init__(self, name: str, model: nn.Module) -> None:
        super().__init__()
        self.name = name
        decoder = getattr(model, "postprocessor", None)
        # This split bypasses ctc_best_path. Route any future docTR override to the sequential path.
        if name == "reco_predictor" and isinstance(decoder, CTCPostProcessor):
            self.decoder = decoder
        # Predictors look up their input device and dtype on the first parameter.
        self.input_spec = nn.Parameter(torch.empty(0, device="cpu", dtype=torch.float32), requires_grad=False)
        self.buffer = torch.empty(0, device="cpu")
        self.pipe: Connection
        keys = (
            ("assume_straight_pages", "class_names", "postprocessor")
            if name == "det_predictor"
            else ("max_length", "cfg")
        )
        for key in keys:
            if hasattr(model, key):
                setattr(self, key, getattr(model, key))

    def forward(self, batch: torch.Tensor, **kwargs: Any) -> Any:
        # The caller overwrites the input with the maps, which can have more channels than the image.
        size = batch.numel()
        if self.name == "det_predictor":
            size = max(
                size,
                len(self.class_names) * batch.shape[0] * batch.shape[2] * batch.shape[3],
            )
        grow = self.buffer.numel() < size
        if grow:
            self.buffer = batch.new_empty(size).share_memory_()
        self.buffer[: batch.numel()].copy_(batch.flatten())
        self.pipe.send(_Batch(self.name, batch.shape, self.buffer if grow else None))
        result = self.pipe.recv()
        if self.decoder is not None:
            return {"preds": self.decoder._decode(*result, **self.decoder._decoding_options())}
        if self.name != "det_predictor":
            return result
        maps = self.buffer[: result.numel()].view(result)
        output: dict[str, Any] = {"preds": _postprocess_maps(maps, self.postprocessor, self.class_names)}
        if kwargs.get("return_model_output"):
            output["out_map"] = maps.clone()
        return output


@torch.inference_mode()
def _work(  # pragma: no cover
    pipe: Connection, predictor: Any, others: tuple[Connection, ...], language_seed: int | None
) -> None:
    """Run one CPU predictor, requesting model batches from the caller."""
    # Close inherited pipes so the caller sees EOF if the coordinator or another worker dies.
    for other in others:
        other.close()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    os.environ["DOCTR_MULTIPROCESSING_DISABLE"] = "TRUE"
    if language_seed is not None:
        DetectorFactory.seed = language_seed
    for module in predictor.modules():
        if isinstance(module, _ModelClient):
            module.pipe = pipe
    try:
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA initialized in an OCR worker. Create the model inside the __main__ guard.")
        while True:
            items = list(_decode(pipe.recv()))
            result = predictor._predict_chunk(items)
            for page in result:
                if isinstance(page, _UnreadablePage):
                    # Pickling an exception drops its traceback and cause.
                    page.error.add_note("".join(traceback.format_exception(page.error)))
                else:
                    # Restore the original image or a lazy reference in the parent.
                    page.page = np.empty(0, dtype=np.uint8)
            pipe.send(result)
            del items, result  # Release decoded images before waiting for another chunk.
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return
    except Exception as exc:
        exc.add_note(traceback.format_exc())
        try:
            pipe.send(exc)
        except Exception:
            pipe.send(RuntimeError(f"OCR worker failed: {exc!r}"))
    finally:
        pipe.close()


def _pool(  # pragma: no cover
    control: Connection, pipes: tuple[Connection, ...], predictor: Any, language_seed: int | None
) -> None:
    """Own the workers so closing the control pipe can interrupt even a blocked decoder."""
    if torch.cuda.is_initialized():
        control.send("CUDA initialized on import. Create the model inside the __main__ guard.")
        return

    # Only fork this isolated, single-threaded CPU interpreter. Never fork the caller.
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    can_fork = sys.platform == "linux" and os.path.isdir("/proc/self/task") and len(os.listdir("/proc/self/task")) == 1
    ctx = mp.get_context("fork") if can_fork else mp.get_context("spawn")
    jobs = []
    try:
        for i, pipe in enumerate(pipes):
            inherited = (control, *pipes[i + 1 :]) if can_fork else ()
            child = ctx.Process(target=_work, args=(pipe, predictor, inherited, language_seed), daemon=True)
            try:
                child.start()
            except Exception:
                control.send(f"Could not start OCR worker {i + 1}.\n{traceback.format_exc()}")
                return
            jobs.append(child)
            pipe.close()
        control.send(None)
        control.poll(None)  # Stop message or EOF if the caller exits.
    finally:
        for child in jobs:
            if child.is_alive():
                child.terminate()
        for child in jobs:
            child.join(timeout=1)
            if child.is_alive():  # An imported application may have installed a SIGTERM handler.
                child.kill()
                child.join()


@contextmanager
def _single_threaded_env() -> Generator[None, None, None]:
    """Limit BLAS threads before the Linux pool imports NumPy so it can safely fork."""
    # Serialize docTR launches. Unrelated threads can still see the temporary process-wide values.
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    with _pool_start_lock:
        previous = {name: os.environ.get(name) for name in names}
        try:
            os.environ.update(dict.fromkeys(names, "1"))
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _wait_for_pool(control: Connection) -> None:
    """Distinguish a reported worker error from a coordinator that died during startup."""
    try:
        error = control.recv()
    except EOFError as exc:
        raise RuntimeError(
            "OCR workers exited during startup. Check stderr for import or initialization errors "
            "and use a __main__ guard in scripts."
        ) from exc
    if error is not None:
        raise RuntimeError(error)


@contextmanager
def _transfer_errors() -> Generator[None, None, None]:
    """Normalize errors raised when copying the predictor or pickling it for spawn."""
    try:
        yield
    except (TypeError, AttributeError) as exc:
        raise PicklingError(str(exc)) from exc


@contextmanager
def _workers(predictor: Any, count: int) -> Generator[tuple[Connection, ...], None, None]:
    """Start an isolated pool and release it on completion, failure or early close."""
    ctx = mp.get_context("spawn")
    control, remote = ctx.Pipe()
    parents, children = zip(*(ctx.Pipe() for _ in range(count)))
    # Spawned processes do not inherit a seed configured by the application.
    language_seed = DetectorFactory.seed if getattr(predictor, "detect_language", False) else None
    pool = ctx.Process(target=_pool, args=(remote, children, predictor, language_seed))

    def stop() -> None:
        # Another process may have inherited the caller's pipe, delaying EOF.
        with suppress(OSError):
            control.send(None)
        control.close()

    try:
        try:
            limits = _single_threaded_env() if sys.platform == "linux" else nullcontext()
            with limits, _transfer_errors():
                pool.start()
        finally:
            remote.close()
            for pipe in children:
                pipe.close()
        # A retained stream can outlive the main program. Wake the coordinator before Python joins it.
        atexit.register(stop)
        _wait_for_pool(control)
        yield parents
    finally:
        atexit.unregister(stop)
        for pipe in parents:
            pipe.close()
        stop()
        if pool.pid is not None:
            pool.join()
        pool.close()


def _send(pipe: Connection, value: Any) -> None:
    try:
        pipe.send(value)
    except (BrokenPipeError, ConnectionResetError) as exc:
        raise RuntimeError("An OCR worker exited unexpectedly") from exc


class _Reply(NamedTuple):
    """The host tensors are ready to read only after the CUDA event completes."""

    pipe: Connection
    result: Any
    event: torch.cuda.Event | None = None
    map_buffer: torch.Tensor | None = None

    def send(self) -> None:
        if self.event is not None:
            self.event.synchronize()
        if self.map_buffer is not None:
            # The worker is waiting for the shape before it can read or reuse this buffer.
            self.map_buffer[: self.result.numel()].copy_(self.result.flatten())
            _send(self.pipe, self.result.shape)
        elif isinstance(self.result, tuple):  # CTC paths and probabilities
            _send(self.pipe, tuple(t.numpy() for t in self.result))
        else:
            _send(self.pipe, self.result)


@torch.inference_mode()
def _infer(pipe: Connection, models: dict[str, Any], slots: dict[str, torch.Tensor], request: _Batch) -> _Reply:
    """Submit one batch without waiting for preceding transfers on the same CUDA stream."""
    name, shape, buffer = request
    if buffer is not None:
        slots[name] = buffer
    model = models[name]
    batch = slots[name][: shape.numel()].view(shape)
    param = next(model.parameters())
    cuda = param.is_cuda
    if cuda:
        batch = batch.pin_memory()
    batch = batch.to(param, non_blocking=cuda)

    if name == "det_predictor":
        maps = model._compute_probability_map(model(batch)["logits"])
        result = maps.to("cpu", non_blocking=cuda)
    elif name == "reco_predictor":
        if not isinstance(getattr(model, "postprocessor", None), CTCPostProcessor):
            return _Reply(pipe, {"preds": model(batch, return_preds=True)["preds"]})
        result = model.postprocessor._best_paths(model(batch)["logits"], non_blocking=cuda)
    else:
        return _Reply(pipe, model(batch).cpu())

    event = torch.cuda.current_stream(param.device).record_event() if cuda else None
    return _Reply(pipe, result, event, slots[name] if name == "det_predictor" else None)


def _has_custom_postprocessing(predictor: Any) -> bool:
    """Keep user-defined callbacks and CTC overrides in the calling process."""
    detector = getattr(predictor.det_predictor.model, "postprocessor", None)
    decoder = getattr(predictor.reco_predictor.model, "postprocessor", None)
    if type(predictor.doc_builder) not in (DocumentBuilder, KIEDocumentBuilder):
        return True
    # A CTC subclass can override decoding that the split inference path would bypass.
    decoder_type = type(decoder)
    if issubclass(decoder_type, CTCPostProcessor) and decoder_type is not CTCPostProcessor:
        return True
    # Plain Python objects are outside the module tree. Instance callbacks may carry state or be unpicklable.
    for obj in (detector, decoder, predictor.doc_builder):
        if not type(obj).__module__.startswith("doctr.") or any(callable(value) for value in vars(obj).values()):
            return True
    return callable(predictor.reco_predictor.split_confidence_aggregation)


def _unsupported_reason(predictor: Any, kwargs: dict[str, Any], prefetch: bool) -> str | None:
    """Use the original pipeline whenever a caller's options or state cannot be shared."""
    if kwargs:
        return "extra model arguments"
    if not prefetch:
        return "prefetch_pages=False"
    if predictor.hooks:
        return "predictor hooks"
    if predictor.straighten_pages or predictor.layout_predictor is not None:
        return "page straightening or layout detection"
    if mp.current_process().daemon:
        return "a daemonic process"
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if str(main_file).startswith("<"):
        return "an interactive session"
    return _unsupported_model(predictor)


def _has_custom_transforms(predictor: Any) -> bool:
    """Only copy deterministic preprocessing. Worker-local counters or random state can change predictions."""
    supported = (PreProcessor, Resize, Normalize, v2.Normalize, nn.Sequential, nn.Identity)
    for child in predictor.children():
        pre = getattr(child, "pre_processor", None)
        if isinstance(pre, PreProcessor) and any(type(transform) not in supported for transform in pre.modules()):
            return True
    return False


def _unsupported_model(predictor: Any) -> str | None:
    """Check that splitting the predictor preserves model behavior."""
    # Global hooks, like hooks on individual modules, would miss calls in spawned processes.
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        return "global forward hooks"
    for module in predictor.modules():
        if module._forward_hooks or module._forward_pre_hooks:
            return "forward hooks"
        # torch.compile wraps a module. Module.compile sets a callable that copy() would discard.
        if isinstance(module, _CompiledModule) or getattr(module, "_compiled_call_impl", None) is not None:
            return "a compiled module"
        if not type(module).__module__.startswith(("doctr.", "torch.", "torchvision.")):
            return "a custom module"
    for child in predictor.children():
        model = getattr(child, "model", None)
        if model is not None and any(module.training for module in model.modules()):
            return "a model in training mode"
        if getattr(model, "exportable", False):
            return "a model in export mode"
    if _has_custom_transforms(predictor):
        return "custom or random preprocessing transforms"
    if _has_custom_postprocessing(predictor):
        return "custom postprocessing or confidence aggregation"
    param = next(predictor.det_predictor.model.parameters())
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled(param.device.type):
        return "automatic mixed precision"
    # The shared buffer holds FP32 maps. docTR converts BF16 maps to FP32 but preserves FP16 maps.
    if param.dtype != torch.float32 and not (param.is_cuda and param.dtype == torch.bfloat16):
        return "this detector precision (use FP32 or CUDA BF16)"
    return None


def check_workers(workers: int) -> None:
    """Validate the public option before reading any input."""
    # Require a plain Python integer. In particular, bool is a subclass of int.
    worker_type = type(workers)
    if worker_type is not int or workers < 0:
        raise ValueError("workers must be a non-negative integer")


def worker_count(
    predictor: Any,
    pages: Iterable[np.ndarray],
    size: int,
    workers: int,
    kwargs: dict[str, Any],
    prefetch: bool = True,
) -> int:
    """Choose the pool size without reading ahead from an iterator."""
    if workers < 2 or os.environ.get("DOCTR_MULTIPROCESSING_DISABLE", "").upper() in ENV_VARS_TRUE_VALUES:
        return 0
    if size < 1:
        raise ValueError("the chunk size must be a positive integer")

    count = workers
    if isinstance(pages, (list, tuple, np.ndarray, PageSource)):
        count = min(workers, ceil(len(pages) / size))
        if count == 0:
            return 0

    reason = _unsupported_reason(predictor, kwargs, prefetch)
    if reason is not None:
        _warn_workers(f"Parallel OCR does not support {reason}. Ignoring workers={workers}.")
        return 0
    if count == 1:
        _warn_workers("All pages fit in one chunk. No page workers will start.")
        return 0
    if count < workers:
        _warn_workers(f"There are fewer page chunks than requested workers. Starting {count} of {workers} workers.")
    return count


def _split_predictor(predictor: Any) -> tuple[Any, dict[str, Any]]:
    """Copy the CPU pipeline with lightweight clients in place of its original models."""
    models = {k: p.model for k, p in predictor.named_children() if getattr(p, "model", None) is not None}
    memo: dict[int, Any] = {id(m): _ModelClient(k, m) for k, m in models.items()}
    # Inference never saves or loads weights or runs backward. Keep these hooks (and any
    # unpicklable state they capture) on the original modules, without modifying them.
    for module in predictor.modules():
        for hooks in (
            module._state_dict_pre_hooks,
            module._state_dict_hooks,
            module._load_state_dict_pre_hooks,
            module._load_state_dict_post_hooks,
            module._backward_pre_hooks,
            module._backward_hooks,
        ):
            if hooks:
                memo[id(hooks)] = type(hooks)()
    with _transfer_errors():
        cpu = deepcopy(predictor, memo)
    # Prepare one detection batch at a time instead of retaining a full chunk of resized pages per process.
    cpu.det_predictor.chunk_size = cpu.det_predictor.pre_processor.batch_size
    # The worker extracts boxes, using the original postprocessor on the probability map.
    det = copy(models["det_predictor"])
    det.exportable = True
    models["det_predictor"] = det
    rec = models["reco_predictor"]
    if isinstance(getattr(rec, "postprocessor", None), CTCPostProcessor):
        models["reco_predictor"] = copy(rec)
        models["reco_predictor"].exportable = True
    return cpu, models


def _inputs(source: PageSource) -> Iterator[Any]:
    """Send only file references to the workers. Keep user callbacks and in-memory documents local."""

    def can_send(idx: int) -> bool:
        ref = source._page_ref(idx)
        if ref is None:
            return False
        page = ref.source
        # Subclasses may override loading or contain unpicklable callbacks.
        if type(page) not in (ImageSource, PDFSource):
            return False
        if isinstance(page, ImageSource):
            return not isinstance(page.files[0], bytes)
        return isinstance(page, PDFSource) and not isinstance(page.file, bytes) and not page.render_kwargs

    for by_reference, indices in groupby(range(len(source)), can_send):
        if by_reference:
            yield from map(source._page_ref, indices)
        else:
            yield from source._iter_indices(indices, skip_errors=True)


def _decode(items: list[Any]) -> Iterator[Any]:
    """Open each PDF once per run of consecutive pages, including slices and mixed sources."""
    for source, run in groupby(items, lambda item: item.source if isinstance(item, _SourcePage) else None):
        if source is None:
            yield from run
        else:
            yield from source._iter_indices((ref.idx for ref in run), skip_errors=True)


@contextmanager
def parallel_pages(
    predictor: Any, pages: Iterable[np.ndarray], size: int, workers: int, on_error: Any
) -> Generator[Iterator[Any] | None, None, None]:
    """Start workers before consuming input. Only setup errors can fall back to the original path."""
    with ExitStack() as stack:
        try:
            cpu, models = _split_predictor(predictor)
            pipes = stack.enter_context(_workers(cpu, workers))
        except PicklingError as exc:
            _warn_workers(f"Cannot transfer the predictor to page workers ({exc}). Ignoring workers={workers}.")
            yield None
            return

        source = pages if isinstance(pages, PageSource) else None
        inputs = _inputs(source) if source is not None else pages
        chunks = stack.enter_context(closing(_run_chunks(pipes, models, inputs, size)))
        yield _ordered_pages(predictor, source, chunks, on_error)


def _ordered_pages(
    predictor: Any, source: PageSource | None, chunks: Iterable[tuple[int, list[Any], list[Any]]], on_error: Any
) -> Iterator[Any]:
    """Restore the caller's page references and report read errors in input order."""
    for start, chunk, results in chunks:
        results = predictor._restore_errors(chunk, results)
        for page in predictor._number_pages(results, start, on_error):
            ref = source._page_ref(page.page_idx) if source is not None else None
            page.page = chunk[page.page_idx - start] if ref is None else ref
            yield page


def _run_chunks(
    pipes: tuple[Connection, ...], models: dict[str, Any], inputs: Iterable[Any], size: int
) -> Generator[tuple[int, list[Any], list[Any]], None, None]:
    """Read one chunk ahead without blocking model requests or the delivery of completed pages."""
    stop = threading.Event()
    pages = _until_stopped(inputs, stop)
    chunks = chunked(pages, size)
    reader, writer = mp.Pipe(duplex=False)

    def submit() -> Future[list[Any] | None]:
        future = executor.submit(lambda: next(chunks, None))
        # Wake the same wait() as model requests, including on EOF or error.
        future.add_done_callback(lambda _: writer.send_bytes(b""))
        return future

    with reader, writer, closing(pages), ThreadPoolExecutor(max_workers=1) as executor:
        try:
            yield from _dispatch(pipes, models, reader, submit)
        finally:
            stop.set()


def _receive(pipe: Connection) -> Any:
    try:
        return pipe.recv()
    except (EOFError, OSError) as exc:
        raise RuntimeError("An OCR worker exited unexpectedly") from exc
    except Exception as exc:
        raise RuntimeError("Could not deserialize an OCR worker response") from exc


def _handle_requests(
    pipes: Iterable[Connection],
    models: dict[str, Any],
    buffers: dict[Connection, dict[str, torch.Tensor]],
    replies: deque[_Reply],
    finish: Callable[[Connection, Any], None],
) -> None:
    """Queue model replies and report completed chunks or failures to the caller."""
    for pipe in pipes:
        try:
            msg = _receive(pipe)
            if isinstance(msg, _Batch):
                replies.append(_infer(pipe, models, buffers[pipe], msg))
                continue
        except Exception as exc:
            msg = exc
        finish(pipe, msg)


def _dispatch(
    pipes: tuple[Connection, ...],
    models: dict[str, Any],
    reader: Connection,
    submit: Callable[[], Future[list[Any] | None]],
) -> Generator[tuple[int, list[Any], list[Any]], None, None]:
    """Serve model requests as they arrive, but deliver results and errors in input order."""
    buffers: dict[Connection, dict[str, torch.Tensor]] = {pipe: {} for pipe in pipes}
    busy: dict[Connection, tuple[int, Any]] = {}
    ready: dict[int, tuple[Any, Any]] = {}
    idle = list(pipes)
    replies: deque[_Reply] = deque()
    submitted = offset = 0
    pending = submit()

    def finish(pipe: Connection, result: Any) -> None:
        nonlocal pending
        start, task = busy.pop(pipe)
        ready[start] = (task, result)
        if isinstance(result, Exception):
            pending = None
        else:
            idle.append(pipe)

    while busy or pending is not None:
        # A slow first chunk must not stall every other process or grow the queue without limit.
        connections = list(busy)
        if pending is not None and idle and len(busy) + len(ready) < 2 * len(pipes):
            connections.append(reader)
        readable = wait(connections, timeout=0 if replies else None)
        _handle_requests(busy.keys() & readable, models, buffers, replies, finish)
        if pending is not None and reader in readable:
            reader.recv_bytes()
            try:
                task = pending.result()
                if task is not None:
                    worker = idle.pop()
                    _send(worker, [item for item in task if not isinstance(item, _UnreadablePage)])
                    busy[worker] = (submitted, task)
                    submitted += len(task)
                pending = submit() if task is not None else None
            except Exception as exc:
                ready[submitted] = (None, exc)
                pending = None
        if replies:
            reply = replies.popleft()
            if reply.pipe in busy:  # EOF may have completed this job while its reply was queued.
                try:
                    reply.send()
                except Exception as exc:
                    finish(reply.pipe, exc)
        while offset in ready:
            task, result = ready.pop(offset)
            if isinstance(result, Exception):
                raise result
            yield offset, task, result
            offset += len(task)
