# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import datetime
import hashlib
import logging
import math
import multiprocessing
import os
import time
from collections import Counter

import numpy as np
import torch

# The following import is required for DDP
import torch.distributed as dist
import validators
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    MultiplicativeLR,
    OneCycleLR,
    PolynomialLR,
    SequentialLR,
)
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms.v2 import Normalize, RandomGrayscale, RandomPhotometricDistort

if os.getenv("TQDM_SLACK_TOKEN") and os.getenv("TQDM_SLACK_CHANNEL"):
    from tqdm.contrib.slack import tqdm
else:
    from tqdm.auto import tqdm

from ddp_utils import ShardSampler, barrier_download, is_main_rank, reduce_sum, sync_val_metric

from doctr import transforms as T
from doctr.datasets import LayoutDataset
from doctr.models import layout, login_to_hub, push_to_hf_hub
from doctr.utils.data import download_from_url
from doctr.utils.metrics import ObjectDetectionMetric
from utils import (
    EarlyStopper,
    amp_dtype,
    build_param_groups,
    convert_target,
    model_device,
    plot_recorder,
    plot_samples,
    resolve_device,
    run_metadata,
    save_checkpoint,
    save_run_metadata,
)

AMP_DTYPE = torch.float16  # set from --amp-dtype in main()


def _autocast():
    return torch.amp.autocast("cuda", dtype=AMP_DTYPE)


def _scaler():
    # bfloat16 has the range of float32: no loss scaling needed (GradScaler only makes sense for float16)
    return torch.amp.GradScaler("cuda", enabled=AMP_DTYPE == torch.float16)


def train_transforms(input_size: int, rotation: bool = False) -> T.SampleCompose:
    """Augmentations of the training pages, applied to the page fitted to (S, S) and padded at the end.

    Args:
        input_size: side S of the square model input
        rotation: whether the model predicts rotated boxes (polygons): rotate the pages by up to 90 degrees
    """
    size = (input_size, input_size)
    return T.SampleCompose([
        # Crop on the full page, without cutting a layout region in half
        T.RandomApply(T.RandomCrop(scale=(0.4, 1.0), ratio=(0.75, 1.33), min_visible=0.9), 0.2),
        # Fit the page into (S, S) without padding: the augmentations work at the scale the model sees
        T.Resize(size, preserve_aspect_ratio=True, pad=False),
        # A page smaller in the frame (a receipt or a photographed page): margins of its background color
        T.RandomPad(max_ratio=0.3, p=0.1),
        # Colors
        T.RandomApply(T.ColorInversion(), 0.05),
        T.ImageTorchvisionTransform(RandomGrayscale(p=0.1)),
        T.RandomColorCast(max_gain=0.1, p=0.2),
        T.ImageTorchvisionTransform(RandomPhotometricDistort(p=0.1)),
        # Light
        T.RandomApply(T.RandomLighting((0.1, 0.3)), 0.15),
        T.RandomApply(T.RandomShadow((0.2, 0.6)), 0.2),
        T.RandomApply(T.RandomGlare((0.1, 0.4)), 0.05),
        # Geometry: a photographed or skewed page. Axis-aligned boxes become the bounds of the moved corners, so the
        # distortions stay small
        T.RandomApply(T.RandomPerspective(distortion=0.05), 0.1),
        *(
            [T.RandomApply(T.RandomRotate(90, expand=True), 0.5)]
            if rotation
            else [T.RandomApply(T.RandomRotate(2, expand=True), 0.1)]
        ),
        # One degradation at most
        T.RandomApply(
            T.OneOf([
                T.GaussianBlur(sigma=(0.3, 1.0)),
                T.GaussianNoise(mean=0, std=0.04),
                T.JPEGCompression(quality_range=(30, 80), p=1),
            ]),
            0.25,
        ),
        # A page scanned or rendered at low resolution, upscaled back to the input size by the final resize
        T.RandomLowResolution(height_range=(input_size // 2, 7 * input_size // 8), p=0.1),
        # Important to return padding masks for layout models
        T.Resize(size, preserve_aspect_ratio=True, symmetric_pad=True, return_padding_mask=True),
    ])


def record_lr(
    model: torch.nn.Module,
    train_loader: DataLoader,
    batch_transforms,
    optimizer,
    start_lr: float = 1e-7,
    end_lr: float = 1,
    num_it: int = 100,
    amp: bool = False,
):
    """Gridsearch the optimal learning rate for the training.
    Adapted from https://github.com/frgfm/Holocron/blob/master/holocron/trainer/core.py
    """
    if num_it > len(train_loader):
        raise ValueError("the value of `num_it` needs to be lower than the number of available batches")

    model = model.train()
    # Update param groups & LR
    optimizer.defaults["lr"] = start_lr
    for pgroup in optimizer.param_groups:
        pgroup["lr"] = start_lr

    gamma = (end_lr / start_lr) ** (1 / (num_it - 1))
    scheduler = MultiplicativeLR(optimizer, lambda step: gamma)

    lr_recorder = [start_lr * gamma**idx for idx in range(num_it)]
    loss_recorder = []

    if amp:
        scaler = _scaler()

    for batch_idx, (images, targets) in enumerate(train_loader):
        imgs, padding_masks = images

        imgs = imgs.to(model_device(model), non_blocking=True)
        padding_masks = padding_masks.to(model_device(model), non_blocking=True)

        imgs = batch_transforms(imgs)

        # Forward, Backward & update
        optimizer.zero_grad()
        if amp:
            with _autocast():
                train_loss = model(imgs, padding_masks, targets)["loss"]
            scaler.scale(train_loss).backward()
            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            # Update the params
            scaler.step(optimizer)
            scaler.update()
        else:
            train_loss = model(imgs, padding_masks, targets)["loss"]
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            optimizer.step()
        # Update LR
        scheduler.step()

        # Record
        if not torch.isfinite(train_loss):
            if batch_idx == 0:
                raise ValueError("loss value is NaN or inf.")
            else:
                break
        loss_recorder.append(train_loss.item())
        # Stop after the number of iterations
        if batch_idx + 1 == num_it:
            break

    return lr_recorder[: len(loss_recorder)], loss_recorder


def repeat_factors(data, thresh):
    """Repeat factor of every image (LVIS): r_c = max(1, sqrt(thresh / f_c)), with f_c the fraction of images that
    contain class c. An image takes the largest r_c of its classes, a page without regions keeps 1."""
    classes_per_img = [set(classes) for _, (_, classes) in data]
    freq = Counter(c for classes in classes_per_img for c in classes)
    factor = {c: max(1.0, math.sqrt(thresh / (n / len(data)))) for c, n in freq.items()}
    return [max((factor[c] for c in classes), default=1.0) for classes in classes_per_img]


def adapt_class_head(model, state_dict, old_classes=None):
    """Fit the class head of a state_dict to the classes of the model: with old_classes (the class names of the
    state_dict, in the order of its class head), rows are copied by class name and new classes keep their
    initialization.
    Returns the adapted tensors, the other keys are left to the regular loading.
    """
    params = model.state_dict()
    adapted = {}
    for key, value in state_dict.items():
        param = params.get(key)
        if "class_embed" not in key or param is None:
            continue
        if old_classes is None:
            if param.shape == value.shape:
                continue
            raise ValueError(
                f"{key} has {value.shape[0]} classes and the model {param.shape[0]}: "
                "pass the class names of the checkpoint with --resume-classes"
            )
        if value.shape[0] != len(old_classes):
            raise ValueError(f"{key} has {value.shape[0]} classes, --resume-classes {len(old_classes)}")
        adapted[key] = param.clone()
        for idx, name in enumerate(model.class_names):
            if name in old_classes:
                adapted[key][idx] = value[old_classes.index(name)]
    return adapted


def resume(model, path_or_url, old_classes=None):
    """Load a checkpoint, also one trained on other classes"""
    path = download_from_url(path_or_url, cache_subdir="models") if validators.url(path_or_url) else path_or_url
    adapted = adapt_class_head(model, torch.load(path, map_location="cpu", weights_only=True), old_classes)
    model.from_pretrained(path, ignore_keys=list(adapted))
    model.load_state_dict(adapted, strict=False)
    if adapted:
        kept = sorted(set(model.class_names) & set(old_classes))
        print(f"Class head rows kept for {kept}, new classes: {sorted(set(model.class_names) - set(kept))}")


def fit_one_epoch(model, train_loader, batch_transforms, optimizer, scheduler, amp=False, log=None, rank=0):
    if amp:
        scaler = _scaler()

    model.train()
    # Iterate over the batches of the dataset
    epoch_train_loss, batch_cnt = 0, 0
    pbar = tqdm(train_loader, dynamic_ncols=True, disable=(rank != 0))
    for images, targets in pbar:
        imgs, padding_masks = images
        imgs = imgs.to(model_device(model), non_blocking=True)
        padding_masks = padding_masks.to(model_device(model), non_blocking=True)
        imgs = batch_transforms(imgs)

        optimizer.zero_grad()
        if amp:
            with _autocast():
                train_loss = model(imgs, padding_masks, targets)["loss"]
            scaler.scale(train_loss).backward()
            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            # Update the params
            scaler.step(optimizer)
            scaler.update()
        else:
            train_loss = model(imgs, padding_masks, targets)["loss"]
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            optimizer.step()

        scheduler.step()
        last_lr = scheduler.get_last_lr()[0]

        pbar.set_description(f"Training loss: {train_loss.item():.6f} | LR: {last_lr:.6f}")
        if log:
            log(train_loss=train_loss.item(), lr=last_lr)

        epoch_train_loss += train_loss.item()
        batch_cnt += 1

    epoch_train_loss /= batch_cnt
    return epoch_train_loss, last_lr


@torch.no_grad()
def evaluate(model, val_loader, batch_transforms, val_metric, amp=False, log=None):
    # Evaluate the underlying module: DDP's forward hooks add nothing under no_grad and
    # would otherwise tie every rank to an identical number of batches.
    model = model.module if hasattr(model, "module") else model
    # Model in eval mode
    model.eval()
    # Reset val metric
    val_metric.reset()
    # Validation loop
    # Weight by samples, not batches, so the result is independent of the sharding
    val_loss, sample_cnt = 0, 0
    pbar = tqdm(val_loader, dynamic_ncols=True, disable=not is_main_rank())
    for images, targets in pbar:
        imgs, padding_masks = images
        imgs = imgs.to(model_device(model), non_blocking=True)
        padding_masks = padding_masks.to(model_device(model), non_blocking=True)
        imgs = batch_transforms(imgs)
        if amp:
            with _autocast():
                out = model(imgs, padding_masks, targets, return_preds=True)
        else:
            out = model(imgs, padding_masks, targets, return_preds=True)
        # Compute metric
        loc_preds = out["preds"]
        for target, pred in zip(targets, loc_preds):
            target_boxes, target_labels = convert_target(target, model.class_names)
            pred_labels = np.asarray(pred[0], dtype=np.int64)
            pred_boxes = np.asarray(pred[1], dtype=np.float32)
            pred_scores = np.asarray(pred[2], dtype=np.float32)
            val_metric.update(
                gt_boxes=target_boxes,
                pred_boxes=pred_boxes,
                gt_labels=target_labels,
                pred_labels=pred_labels,
                pred_scores=pred_scores,
            )

        pbar.set_description(f"Validation loss: {out['loss'].item():.6f}")
        if log:
            log(val_loss=out["loss"].item())

        val_loss += out["loss"].item() * imgs.shape[0]
        sample_cnt += imgs.shape[0]

    val_loss, sample_cnt = reduce_sum([val_loss, float(sample_cnt)])
    sync_val_metric(
        val_metric,
        buffers=("_gts", "_preds"),
    )
    val_loss /= sample_cnt
    metrics = val_metric.summary()
    return (
        val_loss,
        metrics["mAP@[.5:.95]"],
        metrics["AP@[.5]"],
        metrics["AP@[.75]"],
    )


def main(args):
    global AMP_DTYPE
    AMP_DTYPE = amp_dtype(args.amp_dtype)
    # Detect distributed setup
    # variable is set by torchrun
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1
    if distributed and args.rfs_thresh > 0:
        raise ValueError("--rfs-thresh is not supported with distributed training")

    # GPU setup
    if distributed:
        rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        dist.init_process_group(backend=args.backend, device_id=device)
    else:
        # single process
        rank = 0
        device = resolve_device(args.device)
        if device.type == "cpu":
            logging.warning("No accessible GPU, target device set to CPU.")  # noqa: LOG015
    if args.amp and device.type != "cuda":
        raise ValueError("--amp (automatic mixed precision) is only supported on CUDA devices")
    use_cuda = device.type == "cuda"

    slack_token = os.getenv("TQDM_SLACK_TOKEN")
    slack_channel = os.getenv("TQDM_SLACK_CHANNEL")

    pbar = tqdm(disable=False if (slack_token and slack_channel) and (rank == 0) else True)
    if slack_token and slack_channel:
        # Monkey patch tqdm write method to send messages directly to Slack
        pbar.write = lambda msg: pbar.sio.client.chat_postMessage(channel=slack_channel, text=msg)
    pbar.write(str(args))

    if rank == 0 and args.push_to_hub:
        login_to_hub()

    if not isinstance(args.workers, int):
        args.workers = min(16, multiprocessing.cpu_count())

    if use_cuda:
        torch.backends.cudnn.benchmark = True

    # Temporary model to recover configuration
    tmp_model = layout.__dict__[args.arch](
        pretrained=False,
        assume_straight_pages=not args.rotation,
    )

    mean, std = tmp_model.cfg["mean"], tmp_model.cfg["std"]

    # placeholder for class names
    cls_container = [None]
    # validation dataset related code
    st = time.time()
    val_set = LayoutDataset(
        img_folder=os.path.join(args.val_path, "images"),
        label_path=os.path.join(args.val_path, "labels.json"),
        sample_transforms=T.SampleCompose(
            (
                # Important to return padding masks for layout models
                [
                    T.Resize(
                        (args.input_size, args.input_size),
                        preserve_aspect_ratio=True,
                        symmetric_pad=True,
                        return_padding_mask=True,
                    )
                ]
                if not args.rotation or args.eval_straight
                else []
            )
            + (
                [
                    T.Resize(
                        args.input_size, preserve_aspect_ratio=True, return_padding_mask=True
                    ),  # This does not pad
                    T.RandomApply(T.RandomRotate(90, expand=True), 0.5),
                    T.Resize(
                        (args.input_size, args.input_size),
                        preserve_aspect_ratio=True,
                        symmetric_pad=True,
                        return_padding_mask=True,
                    ),
                ]
                if args.rotation and not args.eval_straight
                else []
            )
        ),
        use_polygons=args.rotation and not args.eval_straight,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        drop_last=False,
        num_workers=args.workers,
        # Shard without padding so no sample is validated twice (see ShardSampler)
        sampler=ShardSampler(val_set, rank=rank) if distributed else SequentialSampler(val_set),
        pin_memory=use_cuda,
        collate_fn=val_set.collate_fn,
    )
    if rank == 0:
        batch_info = f"{len(val_loader)} batches/rank" if distributed else f"{len(val_loader)} batches"
        pbar.write(f"Validation set loaded in {time.time() - st:.4f}s ({len(val_set)} samples in {batch_info})")
    with open(os.path.join(args.val_path, "labels.json"), "rb") as f:
        val_hash = hashlib.sha256(f.read()).hexdigest()

    cls_container[0] = val_set.class_names
    if distributed:
        # broadcast class names to all ranks
        dist.broadcast_object_list(cls_container, src=0)
    # unpack class names on all ranks
    class_names = cls_container[0]

    batch_transforms = Normalize(mean=mean, std=std)

    # Load docTR model
    with barrier_download(rank, distributed):
        model = layout.__dict__[args.arch](
            pretrained=args.pretrained,
            assume_straight_pages=not args.rotation,
            input_shape=(3, args.input_size, args.input_size),
            class_names=class_names,
        )

    # Resume weights
    if isinstance(args.resume, str):
        pbar.write(f"Resuming {args.resume}")
        resume(model, args.resume, args.resume_classes.split(",") if args.resume_classes else None)

    # Metrics
    val_metric = ObjectDetectionMetric(
        num_classes=len(class_names),
        use_polygons=args.rotation and not args.eval_straight,
    )

    if args.test_only:
        if rank == 0:
            pbar.write("Running evaluation")
        # Only moved further down, past this early return
        if use_cuda:
            torch.cuda.set_device(device)
        model = model.to(device)
        val_loss, map5095, ap50, ap75 = evaluate(
            model,
            val_loader,
            batch_transforms,
            val_metric,
            amp=args.amp,
        )
        if rank == 0:
            pbar.write(
                f"Validation loss: {val_loss:.6f} | "
                f"mAP@[.5:.95]: {map5095:.2%} | "
                f"AP@[.5]: {ap50:.2%} | "
                f"AP@[.75]: {ap75:.2%}"
            )
        if distributed:
            dist.destroy_process_group()
        return

    st = time.time()
    # Load both train and val data generators
    train_set = LayoutDataset(
        img_folder=os.path.join(args.train_path, "images"),
        label_path=os.path.join(args.train_path, "labels.json"),
        sample_transforms=train_transforms(args.input_size, rotation=args.rotation),
        use_polygons=args.rotation,
    )

    if distributed:
        sampler = DistributedSampler(train_set, rank=rank, shuffle=True, drop_last=True)
    elif args.rfs_thresh > 0:
        weights = repeat_factors(train_set.data, args.rfs_thresh)
        sampler = WeightedRandomSampler(weights, num_samples=round(sum(weights)), replacement=True)
    else:
        sampler = RandomSampler(train_set)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        drop_last=True,
        num_workers=args.workers,
        sampler=sampler,
        pin_memory=use_cuda,
        collate_fn=train_set.collate_fn,
    )

    # Sanity class names check between train and val sets
    if set(class_names) != set(train_set.class_names):
        raise ValueError(
            "Class names mismatch between train and val sets. "
            f"Train classes: {train_set.class_names}, Val classes: {class_names}"
        )

    if rank == 0:
        pbar.write(
            f"Train set loaded in {time.time() - st:.4f}s ({len(train_set)} samples in {len(train_loader)} batches)"
        )

    with open(os.path.join(args.train_path, "labels.json"), "rb") as f:
        train_hash = hashlib.sha256(f.read()).hexdigest()

    if args.show_samples:
        if rank == 0:
            x, target = next(iter(train_loader))
            img, masks = x
            plot_samples(img, target, masks)
        # Rank 0 arrives late here, so rendezvous before every rank leaves
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        return

    # Backbone freezing
    if args.freeze_backbone:
        for p in model.feat_extractor.parameters():
            p.requires_grad = False

    if use_cuda:
        torch.cuda.set_device(device)
    model = model.to(device)

    if distributed:
        # construct DDP model
        model = DDP(model, device_ids=[rank])

    param_groups = build_param_groups(
        model,
        lr=args.lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay or 1e-4,
    )

    # Optimizer
    if args.optim == "adam":
        optimizer = torch.optim.Adam(param_groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    elif args.optim == "adamw":
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    # LR Finder
    if args.find_lr:
        if rank == 0:
            # Unwrap DDP: rank 0 runs alone here, gradient sync would deadlock
            lrs, losses = record_lr(
                model.module if hasattr(model, "module") else model,
                train_loader,
                batch_transforms,
                optimizer,
                amp=args.amp,
            )
            plot_recorder(lrs, losses)
        # Rank 0 arrives late here, so rendezvous before every rank leaves
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        return

    # Scheduler
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, min(2000, int(0.05 * total_steps)))

    if args.sched == "cosine":
        warmup = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_steps - warmup_steps),
            eta_min=args.lr * 0.01,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_steps],
        )

    elif args.sched == "onecycle":
        scheduler = OneCycleLR(
            optimizer,
            max_lr=[g["lr"] for g in optimizer.param_groups],
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            div_factor=100,
            final_div_factor=100,
            anneal_strategy="cos",
        )

    elif args.sched == "poly":
        warmup = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        poly = PolynomialLR(
            optimizer,
            total_iters=total_steps - warmup_steps,
            power=1.0,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, poly],
            milestones=[warmup_steps],
        )

    # Training monitoring
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_name = f"{args.arch}_{current_time}" if args.name is None else args.name

    if rank == 0:
        config = {
            "learning_rate": args.lr,
            "backbone_learning_rate": args.backbone_lr,
            "epochs": args.epochs,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "architecture": args.arch,
            "input_size": args.input_size,
            "optimizer": args.optim,
            "framework": "pytorch",
            "scheduler": args.sched,
            "train_hash": train_hash,
            "val_hash": val_hash,
            "pretrained": args.pretrained,
            "rotation": args.rotation,
            "amp": args.amp,
        }
        # the run metadata describes the whole run: written once, next to the checkpoint `<exp_name>.pt`
        save_run_metadata(
            args.output_dir,
            exp_name,
            {
                **config,
                **run_metadata(
                    args, task="layout", class_names=list(class_names), assume_straight_pages=not args.rotation
                ),
            },
        )

    global global_step
    global_step = 0  # Shared global step counter

    # W&B
    if rank == 0 and args.wb:
        import wandb

        run = wandb.init(name=exp_name, project="layout-detection", config=config)

        def wandb_log_at_step(train_loss=None, val_loss=None, lr=None):
            wandb.log({
                **({"train_loss_step": train_loss} if train_loss is not None else {}),
                **({"val_loss_step": val_loss} if val_loss is not None else {}),
                **({"step_lr": lr} if lr is not None else {}),
            })

    # ClearML
    if rank == 0 and args.clearml:
        from clearml import Logger, Task

        task = Task.init(project_name="docTR/layout-detection", task_name=exp_name, reuse_last_task_id=False)
        task.upload_artifact("config", config)

        def clearml_log_at_step(train_loss=None, val_loss=None, lr=None):
            logger = Logger.current_logger()

            if train_loss is not None:
                logger.report_scalar(
                    title="Training Step Loss",
                    series="train_loss_step",
                    iteration=global_step,
                    value=train_loss,
                )
            if val_loss is not None:
                logger.report_scalar(
                    title="Validation Step Loss",
                    series="val_loss_step",
                    iteration=global_step,
                    value=val_loss,
                )
            if lr is not None:
                logger.report_scalar(
                    title="Step Learning Rate",
                    series="step_lr",
                    iteration=global_step,
                    value=lr,
                )

    # Unified logger
    def log_at_step(train_loss=None, val_loss=None, lr=None):
        global global_step
        if args.wb and rank == 0:
            wandb_log_at_step(train_loss, val_loss, lr)
        if args.clearml and rank == 0:
            clearml_log_at_step(train_loss, val_loss, lr)
        global_step += 1  # Increment the shared global step counter

    # Create loss queue
    min_loss = np.inf
    if args.early_stop:
        early_stopper = EarlyStopper(patience=args.early_stop_epochs, min_delta=args.early_stop_delta)

    # Training loop
    for epoch in range(args.epochs):
        if distributed:
            sampler.set_epoch(epoch)
        train_loss, actual_lr = fit_one_epoch(
            model,
            train_loader,
            batch_transforms,
            optimizer,
            scheduler,
            amp=args.amp,
            log=log_at_step,
            rank=rank,
        )
        # Validation loop at the end of each epoch
        val_loss, map5095, ap50, ap75 = evaluate(
            model,
            val_loader,
            batch_transforms,
            val_metric,
            amp=args.amp,
            log=log_at_step,
        )

        if rank == 0:
            pbar.write(f"Epoch {epoch + 1}/{args.epochs} - Training loss: {train_loss:.6f} | LR: {actual_lr:.6f}")
            params = model.module if hasattr(model, "module") else model
            if val_loss < min_loss:
                pbar.write(f"Validation loss decreased {min_loss:.6f} --> {val_loss:.6f}: saving state...")
                save_checkpoint(params, args.output_dir, exp_name)
                min_loss = val_loss
            if args.save_interval_epoch:
                pbar.write(f"Saving state at epoch: {epoch + 1}")
                save_checkpoint(params, args.output_dir, f"{exp_name}_epoch{epoch + 1}")
            log_msg = f"Epoch {epoch + 1}/{args.epochs} - Validation loss: {val_loss:.6} "
            if any(val is None for val in (map5095, ap50, ap75)):
                log_msg += "(Undefined metric value, caused by empty GTs or predictions)"
            else:
                log_msg += f"| mAP@[.5:.95]: {map5095:.2%} | AP@[.5]: {ap50:.2%} | AP@[.75]: {ap75:.2%}"
            pbar.write(log_msg)
            # W&B
            if args.wb:
                wandb.log({
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "learning_rate": actual_lr,
                    "mAP@[.5:.95]": map5095,
                    "AP@[.5]": ap50,
                    "AP@[.75]": ap75,
                })

            # ClearML
            if args.clearml:
                from clearml import Logger

                logger = Logger.current_logger()
                logger.report_scalar(title="Training Loss", series="train_loss", value=train_loss, iteration=epoch)
                logger.report_scalar(title="Validation Loss", series="val_loss", value=val_loss, iteration=epoch)
                logger.report_scalar(title="Learning Rate", series="lr", value=actual_lr, iteration=epoch)
                logger.report_scalar(title="mAP@[.5:.95]", series="mAP@[.5:.95]", value=map5095, iteration=epoch)
                logger.report_scalar(title="AP@[.5]", series="AP@[.5]", value=ap50, iteration=epoch)
                logger.report_scalar(title="AP@[.75]", series="AP@[.75]", value=ap75, iteration=epoch)

        if args.early_stop and early_stopper.early_stop(val_loss):
            if rank == 0:
                pbar.write("Training halted early due to reaching patience limit.")
            break

    if rank == 0:
        if args.wb:
            run.finish()

        if args.push_to_hub:
            push_to_hf_hub(model, exp_name, task="layout", run_config=args, license=args.hub_license)

    if distributed:
        dist.destroy_process_group()


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="DocTR training script for layout detection (PyTorch)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # DDP related args
    parser.add_argument("--backend", default="nccl", type=str, help="Backend to use for torch.distributed")
    parser.add_argument(
        "--device",
        default=None,
        type=str,
        help="Device for single-process runs: a CUDA index (e.g. 0), 'cuda:N', 'mps' (Apple Silicon) or 'cpu'. "
        "Default: CUDA if available, else MPS, else CPU.",
    )
    parser.add_argument("arch", type=str, help="text-detection model to train")
    parser.add_argument("--output_dir", type=str, default=".", help="path to save checkpoints and final model")
    parser.add_argument("--train_path", type=str, required=True, help="path to training data folder")
    parser.add_argument("--val_path", type=str, required=True, help="path to validation data folder")
    parser.add_argument("--name", type=str, default=None, help="Name of your training experiment")
    parser.add_argument("--epochs", type=int, default=10, help="number of epochs to train the model on")
    parser.add_argument("-b", "--batch_size", type=int, default=2, help="batch size for training")
    parser.add_argument(
        "--save-interval-epoch", dest="save_interval_epoch", action="store_true", help="Save model every epoch"
    )
    parser.add_argument("--input_size", type=int, default=1024, help="model input size, H = W")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate for the optimizer (Adam or AdamW)")
    parser.add_argument("--backbone-lr", type=float, default=0.001, help="learning rate for the backbone")
    parser.add_argument("--wd", "--weight-decay", default=1e-4, type=float, help="weight decay", dest="weight_decay")
    parser.add_argument("-j", "--workers", type=int, default=None, help="number of workers used for dataloading")
    parser.add_argument("--resume", type=str, default=None, help="Path to your checkpoint")
    parser.add_argument("--test-only", dest="test_only", action="store_true", help="Run the validation loop")
    parser.add_argument(
        "--freeze-backbone", dest="freeze_backbone", action="store_true", help="freeze model backbone for fine-tuning"
    )
    parser.add_argument(
        "--show-samples", dest="show_samples", action="store_true", help="Display unormalized training samples"
    )
    parser.add_argument("--wb", dest="wb", action="store_true", help="Log to Weights & Biases")
    parser.add_argument("--clearml", dest="clearml", action="store_true", help="Log to ClearML")
    parser.add_argument("--push-to-hub", dest="push_to_hub", action="store_true", help="Push to Huggingface Hub")
    parser.add_argument(
        "--hub-license",
        dest="hub_license",
        default="apache-2.0",
        choices=["apache-2.0", "cc-by-nc-nd-4.0"],
        help="license of the model pushed to the Hub: open (Apache 2.0) or non-commercial without derivatives",
    )
    parser.add_argument(
        "--pretrained",
        dest="pretrained",
        action="store_true",
        help="Load pretrained parameters before starting the training",
    )
    parser.add_argument("--rotation", dest="rotation", action="store_true", help="train with rotated documents")
    parser.add_argument(
        "--resume-classes",
        type=str,
        default=None,
        help="comma-separated class names of the --resume checkpoint, in its order, when they differ from the dataset",
    )
    parser.add_argument(
        "--rfs-thresh",
        type=float,
        default=0.0,
        help="repeat factor sampling of the pages with rare classes, e.g. 0.1 (default: 0, off; single process only)",
    )
    parser.add_argument(
        "--eval-straight",
        action="store_true",
        help="metrics evaluation with straight boxes instead of polygons to save time + memory",
    )
    parser.add_argument("--optim", type=str, default="adamw", choices=["adam", "adamw"], help="optimizer to use")
    parser.add_argument(
        "--sched", type=str, default="cosine", choices=["cosine", "onecycle", "poly"], help="scheduler to use"
    )
    parser.add_argument("--amp", dest="amp", help="Use Automatic Mixed Precision", action="store_true")
    parser.add_argument(
        "--amp-dtype",
        choices=["float16", "bfloat16"],
        default="float16",
        help="autocast dtype for --amp; bfloat16 (Ampere+ GPUs) avoids float16 overflows, no loss scaling",
    )
    parser.add_argument("--find-lr", action="store_true", help="Gridsearch the optimal LR")
    parser.add_argument("--early-stop", action="store_true", help="Enable early stopping")
    parser.add_argument("--early-stop-epochs", type=int, default=5, help="Patience for early stopping")
    parser.add_argument("--early-stop-delta", type=float, default=0.01, help="Minimum Delta for early stopping")
    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
