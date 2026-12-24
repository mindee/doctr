# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import datetime
import functools
import logging
import multiprocessing as mp
import os
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiplicativeLR, OneCycleLR, PolynomialLR
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torchvision.transforms import functional as F
from torchvision.transforms.v2 import (
    Compose,
    Normalize,
    RandomGrayscale,
    RandomPerspective,
    RandomPhotometricDistort,
)

if os.getenv("TQDM_SLACK_TOKEN") and os.getenv("TQDM_SLACK_CHANNEL"):
    from tqdm.contrib.slack import tqdm
else:
    from tqdm.auto import tqdm

from doctr import transforms as T
from doctr.datasets import OrientationDataset
from doctr.models import classification, login_to_hub, push_to_hf_hub
from doctr.models.factory.hub import AVAILABLE_ARCHS
from doctr.models.utils import export_model_to_onnx
from doctr.utils import Sample
from utils import (
    EarlyStopper,
    amp_dtype,
    model_device,
    plot_recorder,
    plot_samples,
    resolve_device,
    run_metadata,
    save_checkpoint,
    save_run_metadata,
)

CLASSES = [0, -90, 180, 90]


AMP_DTYPE = torch.float16  # set from --amp-dtype in main()


def _autocast():
    return torch.amp.autocast("cuda", dtype=AMP_DTYPE)


def _scaler():
    # bfloat16 has the range of float32: no loss scaling needed (GradScaler only makes sense for float16)
    return torch.amp.GradScaler("cuda", enabled=AMP_DTYPE == torch.float16)


def rnd_rotate(sample: Sample, class_prior: list[float] | None = None) -> Sample:
    """Rotate the image before it is resized and padded, like the crops / pages at inference.

    The orientation is drawn with the probabilities `class_prior` (uniform by default): a prior favoring the upright
    class teaches the model the real-world distribution, so that ambiguous inputs (digits, short tokens, single
    CJK characters...) are not rotated at random.

    Rotating an already padded image leaks the label: the odd remainder of the symmetric padding always goes to the
    top / left (cf. `Resize`), so a rotation moves it to the bottom / right and the model learns that cue instead of
    the text orientation (unseen at inference, where the input is padded after being rotated).
    """
    idx = int(np.random.choice(len(CLASSES), p=class_prior))
    # class index k <=> rotated counter-clockwise by k * 90 degrees (cf. `rectify_crops`): exact, no interpolation
    rotated_img = torch.rot90(sample.image, idx, dims=(-2, -1))
    # augment the angle randomly with a probability of 0.5
    if np.random.rand() < 0.5:
        rotated_img = F.rotate(rotated_img, angle=float(np.random.choice(np.arange(-25, 30, 5))), fill=0, expand=True)
    return Sample(image=rotated_img[:3], target=idx)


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
        targets = torch.tensor(targets)
        images = images.to(model_device(model), non_blocking=True)
        targets = targets.to(model_device(model), non_blocking=True)

        images = batch_transforms(images)

        # Forward, Backward & update
        optimizer.zero_grad()
        if amp:
            with _autocast():
                out = model(images)
                train_loss = cross_entropy(out, targets)
            scaler.scale(train_loss).backward()
            # Update the params
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(images)
            train_loss = cross_entropy(out, targets)
            train_loss.backward()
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


def fit_one_epoch(model, train_loader, batch_transforms, optimizer, scheduler, amp=False, log=None):
    if amp:
        scaler = _scaler()

    model.train()
    # Iterate over the batches of the dataset
    epoch_train_loss, batch_cnt = 0.0, 0.0
    pbar = tqdm(train_loader, dynamic_ncols=True)
    for images, targets in pbar:
        targets = torch.tensor(targets)
        images = images.to(model_device(model), non_blocking=True)
        targets = targets.to(model_device(model), non_blocking=True)

        images = batch_transforms(images)

        optimizer.zero_grad()
        if amp:
            with _autocast():
                out = model(images)
                train_loss = cross_entropy(out, targets)
            scaler.scale(train_loss).backward()
            # Update the params
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(images)
            train_loss = cross_entropy(out, targets)
            train_loss.backward()
            optimizer.step()

        scheduler.step()
        last_lr = scheduler.get_last_lr()[0]

        pbar.set_description(f"Training loss: {train_loss.item():.6} | LR: {last_lr:.6}")
        log(train_loss=train_loss.item(), lr=last_lr)

        epoch_train_loss += train_loss.item()
        batch_cnt += 1

    epoch_train_loss /= batch_cnt
    return epoch_train_loss, last_lr


@torch.no_grad()
def evaluate(model, val_loader, batch_transforms, amp=False, log=None):
    # Model in eval mode
    model.eval()
    # Validation loop
    val_loss, correct, samples, batch_cnt = 0.0, 0.0, 0.0, 0.0
    pbar = tqdm(val_loader, dynamic_ncols=True)
    for images, targets in pbar:
        targets = torch.tensor(targets)
        images = batch_transforms(images)

        images = images.to(model_device(model), non_blocking=True)
        targets = targets.to(model_device(model), non_blocking=True)

        if amp:
            with _autocast():
                out = model(images)
                loss = cross_entropy(out, targets)
        else:
            out = model(images)
            loss = cross_entropy(out, targets)
        # Compute metric
        correct += (out.argmax(dim=1) == targets).sum().item()

        pbar.set_description(f"Validation loss: {loss.item():.6}")
        log(val_loss=loss.item())

        val_loss += loss.item()
        batch_cnt += 1
        samples += images.shape[0]

    val_loss /= batch_cnt
    acc = correct / samples
    return val_loss, acc


def main(args):
    global AMP_DTYPE
    AMP_DTYPE = amp_dtype(args.amp_dtype)
    slack_token = os.getenv("TQDM_SLACK_TOKEN")
    slack_channel = os.getenv("TQDM_SLACK_CHANNEL")

    pbar = tqdm(disable=False if slack_token and slack_channel else True)
    if slack_token and slack_channel:
        # Monkey patch tqdm write method to send messages directly to Slack
        pbar.write = lambda msg: pbar.sio.client.chat_postMessage(channel=slack_channel, text=msg)
    pbar.write(str(args))
    device = resolve_device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp (automatic mixed precision) is only supported on CUDA devices")

    if args.push_to_hub:
        # fail before the training: the orientation predictors only take MobileNetV3 models
        if args.arch not in AVAILABLE_ARCHS[f"{args.type}_orientation"]:
            raise ValueError(f"--push-to-hub: {args.arch} can't be shared as a {args.type} orientation classifier")
        login_to_hub()

    if not isinstance(args.workers, int):
        args.workers = min(16, mp.cpu_count())

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # The input size of the model: by default 512 x 512 for the pages, 256 x 256 for the word crops
    input_size = tuple(args.input_size) if args.input_size else (512, 512) if args.type == "page" else (256, 256)

    # Load val data generator
    st = time.time()
    val_set = OrientationDataset(
        img_folder=os.path.join(args.val_path, "images"),
        # rotate first, then resize & pad: same order as at inference (cf. `rnd_rotate`)
        sample_transforms=T.SampleCompose([
            rnd_rotate,
            T.Resize(input_size, preserve_aspect_ratio=True, symmetric_pad=True),
        ]),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        drop_last=False,
        num_workers=args.workers,
        sampler=SequentialSampler(val_set),
        pin_memory=device.type == "cuda",
        collate_fn=val_set.collate_fn,
    )
    pbar.write(f"Validation set loaded in {time.time() - st:.4}s ({len(val_set)} samples in {len(val_loader)} batches)")

    batch_transforms = Normalize(mean=(0.694, 0.695, 0.693), std=(0.299, 0.296, 0.301))

    # Load doctr model
    model = classification.__dict__[args.arch](
        pretrained=args.pretrained, num_classes=len(CLASSES), classes=CLASSES, input_shape=(3, *input_size)
    )

    # Resume weights
    if isinstance(args.resume, str):
        pbar.write(f"Resuming {args.resume}")
        model.from_pretrained(args.resume)

    # GPU
    if device.type == "cpu":
        logging.warning("No accessible GPU, target device set to CPU.")  # noqa: LOG015
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = model.to(device)

    if args.test_only:
        pbar.write("Running evaluation")
        val_loss, acc = evaluate(model, val_loader, batch_transforms)
        pbar.write(f"Validation loss: {val_loss:.6} (Acc: {acc:.2%})")
        return

    st = time.time()
    train_set = OrientationDataset(
        img_folder=os.path.join(args.train_path, "images"),
        # rotate first, then resize & pad: same order as at inference (cf. `rnd_rotate`)
        sample_transforms=T.SampleCompose([
            functools.partial(rnd_rotate, class_prior=args.class_prior),
            Compose([
                T.Resize(input_size, preserve_aspect_ratio=True, symmetric_pad=True),
                # Augmentations (independent of the orientation)
                T.RandomApply(T.ColorInversion(), 0.1),
                T.RandomApply(T.GaussianNoise(mean=0.1, std=0.058), 0.1),
                T.RandomApply(T.RandomShadow(), 0.2),
                T.RandomApply(T.GaussianBlur(sigma=(0.5, 1.5)), 0.3),
                T.ImageTorchvisionTransform(RandomPhotometricDistort(p=0.1)),
                T.ImageTorchvisionTransform(RandomGrayscale(p=0.1)),
                T.ImageTorchvisionTransform(RandomPerspective(distortion_scale=0.1, p=0.3)),
            ]),
        ]),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        drop_last=True,
        num_workers=args.workers,
        sampler=RandomSampler(train_set),
        pin_memory=device.type == "cuda",
        collate_fn=train_set.collate_fn,
    )
    pbar.write(f"Train set loaded in {time.time() - st:.4}s ({len(train_set)} samples in {len(train_loader)} batches)")

    if args.show_samples:
        x, target = next(iter(train_loader))
        plot_samples(x, [CLASSES[t] for t in target])
        return

    # Optimizer
    if args.optim == "adam":
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            args.lr,
            betas=(0.95, 0.999),
            eps=1e-6,
            weight_decay=args.weight_decay,
        )
    elif args.optim == "adamw":
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            args.lr,
            betas=(0.9, 0.999),
            eps=1e-6,
            weight_decay=args.weight_decay or 1e-4,
        )

    # LR Finder
    if args.find_lr:
        lrs, losses = record_lr(model, train_loader, batch_transforms, optimizer, amp=args.amp)
        plot_recorder(lrs, losses)
        return

    # Scheduler
    if args.sched == "cosine":
        scheduler = CosineAnnealingLR(optimizer, args.epochs * len(train_loader), eta_min=args.lr / 25e4)
    elif args.sched == "onecycle":
        scheduler = OneCycleLR(optimizer, args.lr, args.epochs * len(train_loader))
    elif args.sched == "poly":
        scheduler = PolynomialLR(optimizer, args.epochs * len(train_loader))

    # Training monitoring
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_name = f"{args.arch}_{current_time}" if args.name is None else args.name

    config = {
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "architecture": args.arch,
        "input_size": input_size,
        "optimizer": args.optim,
        "framework": "pytorch",
        "classes": CLASSES,
        "class_prior": args.class_prior,
        "scheduler": args.sched,
        "pretrained": args.pretrained,
    }
    # the run metadata describes the whole run: written once, next to the checkpoint `<exp_name>.pt`
    save_run_metadata(
        args.output_dir,
        exp_name,
        {**config, **run_metadata(args, task=f"{args.type}_orientation", classes=CLASSES, input_size=input_size)},
    )

    global global_step
    global_step = 0  # Shared global step counter

    # W&B
    if args.wb:
        import wandb

        run = wandb.init(name=exp_name, project="orientation-classification", config=config)

        def wandb_log_at_step(train_loss=None, val_loss=None, lr=None):
            wandb.log({
                **({"train_loss_step": train_loss} if train_loss is not None else {}),
                **({"val_loss_step": val_loss} if val_loss is not None else {}),
                **({"step_lr": lr} if lr is not None else {}),
            })

    # ClearML
    if args.clearml:
        from clearml import Logger, Task

        task = Task.init(project_name="docTR/orientation-classification", task_name=exp_name, reuse_last_task_id=False)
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
        if args.wb:
            wandb_log_at_step(train_loss, val_loss, lr)
        if args.clearml:
            clearml_log_at_step(train_loss, val_loss, lr)
        global_step += 1  # Increment the shared global step counter

    # Create loss queue
    min_loss = np.inf
    # Training loop
    if args.early_stop:
        early_stopper = EarlyStopper(patience=args.early_stop_epochs, min_delta=args.early_stop_delta)
    for epoch in range(args.epochs):
        train_loss, actual_lr = fit_one_epoch(
            model, train_loader, batch_transforms, optimizer, scheduler, amp=args.amp, log=log_at_step
        )
        pbar.write(f"Epoch {epoch + 1}/{args.epochs} - Training loss: {train_loss:.6} | LR: {actual_lr:.6}")

        # Validation loop at the end of each epoch
        val_loss, acc = evaluate(model, val_loader, batch_transforms, log=log_at_step)
        if val_loss < min_loss:
            pbar.write(f"Validation loss decreased {min_loss:.6} --> {val_loss:.6}: saving state...")
            save_checkpoint(model, args.output_dir, exp_name)
            min_loss = val_loss
        pbar.write(f"Epoch {epoch + 1}/{args.epochs} - Validation loss: {val_loss:.6} (Acc: {acc:.2%})")

        # W&B
        if args.wb:
            wandb.log({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": actual_lr,
                "acc": acc,
            })

        # ClearML
        if args.clearml:
            from clearml import Logger

            logger = Logger.current_logger()
            logger.report_scalar(title="Training Loss", series="train_loss", value=train_loss, iteration=epoch)
            logger.report_scalar(title="Validation Loss", series="val_loss", value=val_loss, iteration=epoch)
            logger.report_scalar(title="Learning Rate", series="lr", value=actual_lr, iteration=epoch)
            logger.report_scalar(title="Accuracy", series="acc", value=acc, iteration=epoch)

        if args.early_stop and early_stopper.early_stop(val_loss):
            pbar.write("Training halted early due to reaching patience limit.")
            break

    if args.wb:
        run.finish()

    if args.push_to_hub:
        push_to_hf_hub(model, exp_name, task=f"{args.type}_orientation", run_config=args, license=args.hub_license)

    if args.export_onnx:
        pbar.write("Exporting model to ONNX...")
        dummy_batch = next(iter(val_loader))
        dummy_input = dummy_batch[0].to(device)
        model_path = export_model_to_onnx(model, exp_name, dummy_input)
        pbar.write(f"Exported model saved in {model_path}")


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="DocTR training script for orientation classification (PyTorch)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("arch", type=str, help="classification model to train")
    parser.add_argument("--output_dir", type=str, default=".", help="path to save checkpoints and final model")
    parser.add_argument("--type", type=str, required=True, choices=["page", "crop"], help="type of data to train on")
    parser.add_argument("--train_path", type=str, required=True, help="path to training data folder")
    parser.add_argument("--val_path", type=str, required=True, help="path to validation data folder")
    parser.add_argument("--name", type=str, default=None, help="Name of your training experiment")
    parser.add_argument("--epochs", type=int, default=10, help="number of epochs to train the model on")
    parser.add_argument("-b", "--batch_size", type=int, default=2, help="batch size for training")
    parser.add_argument(
        "--device",
        default=None,
        type=str,
        help="Device for single-process runs: a CUDA index (e.g. 0), 'cuda:N', 'mps' (Apple Silicon) or 'cpu'. "
        "Default: CUDA if available, else MPS, else CPU.",
    )
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate for the optimizer (Adam or AdamW)")
    parser.add_argument("--wd", "--weight-decay", default=0, type=float, help="weight decay", dest="weight_decay")
    parser.add_argument("-j", "--workers", type=int, default=None, help="number of workers used for dataloading")
    parser.add_argument("--resume", type=str, default=None, help="Path to your checkpoint")
    parser.add_argument(
        "--input_size",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="input size (H, W) of the model (default: 512 512 for --type page, 256 256 for --type crop)",
    )
    parser.add_argument("--test-only", dest="test_only", action="store_true", help="Run the validation loop")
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
    parser.add_argument("--export-onnx", dest="export_onnx", action="store_true", help="Export the model to ONNX")
    parser.add_argument("--optim", type=str, default="adam", choices=["adam", "adamw"], help="optimizer to use")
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
    parser.add_argument(
        "--class-prior",
        type=float,
        nargs=4,
        default=None,
        help="probabilities of the training orientations [0, -90, 180, 90] (default: uniform), e.g. 0.4 0.2 0.2 0.2",
    )
    parser.add_argument("--early-stop", action="store_true", help="Enable early stopping")
    parser.add_argument("--early-stop-epochs", type=int, default=5, help="Patience for early stopping")
    parser.add_argument("--early-stop-delta", type=float, default=0.01, help="Minimum Delta for early stopping")
    args = parser.parse_args()
    if args.class_prior is not None:
        if any(p < 0 for p in args.class_prior) or abs(sum(args.class_prior) - 1) > 1e-6:
            parser.error("--class-prior must be 4 non-negative probabilities summing to 1")

    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
