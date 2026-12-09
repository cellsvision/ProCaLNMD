import argparse
import csv
import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import PatchDataset, labeled_pools, names, negative_pool
from model import ProstateSegmenter, load_weights
from objective import batch_ious, segmentation_loss
from radam import RAdam


def learning_rate(epoch):
    phase = epoch % 20
    if phase < 5:
        fraction = phase / 5
    else:
        fraction = (1 + math.cos(math.pi * (phase - 5) / 15)) / 2
    return 1e-5 + (1e-4 - 1e-5) * fraction


def run_epoch(model, loader, device, alpha, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    totals = [0.0, 0.0, 0.0]
    count = 0
    with torch.set_grad_enabled(training):
        for image, target in loader:
            image, target = image.to(device), target.to(device)
            if training:
                optimizer.zero_grad()
            amp = training and device.type == "cuda"
            with torch.cuda.amp.autocast() if amp else nullcontext():
                output = model(image)
                loss = segmentation_loss(output, target, alpha)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            values = [loss.item()] + batch_ious(output, target)
            for i, value in enumerate(values):
                totals[i] += value * len(image)
            count += len(image)
    return dict(zip(("loss", "bg_iou", "ca_iou"), (value / count for value in totals)))


def train(config_file):
    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    base = config_file.resolve().parent
    size, batch = cfg["crop_size"], cfg["batch_size"]
    if size <= 0 or size % 16:
        raise ValueError("crop_size must be a positive multiple of 16")
    if batch < 2 or cfg["train_samples"] < batch:
        raise ValueError("Training needs at least one full batch of two or more patches")
    if cfg["epochs"] < 1 or cfg["val_samples"] < 1 or not 0 <= cfg["focal_alpha"] <= 1:
        raise ValueError("Check epochs, val_samples and focal_alpha")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = base / cfg["labeled_root"]
    details = base / cfg["details_dir"] if cfg.get("details_dir") else None
    train_ids, val_ids = [names(base / cfg[key]) for key in ("train_slides", "val_slides")]
    if set(train_ids) & set(val_ids):
        raise ValueError("Labeled slide IDs overlap between training and validation")
    train_neg, val_neg = [names(base / cfg[key]) for key in ("train_negative_slides", "val_negative_slides")]
    overlap = (set(train_ids) | set(train_neg)) & (set(val_ids) | set(val_neg))
    if overlap:
        print(f"Shared slide IDs across sampling pools: {len(overlap)}", flush=True)
    train_pools = labeled_pools(root, train_ids, details)
    val_pools = labeled_pools(root, val_ids, details)
    negative_root = base / cfg["negative_root"]
    train_negative = negative_pool(negative_root, train_neg)
    val_negative = negative_pool(negative_root, val_neg)

    def loader(pools, negative, samples, training=False):
        ds = PatchDataset(root, negative_root, pools, negative,
                          samples, size, training)
        return DataLoader(ds, batch_size=batch, drop_last=training,
                          num_workers=cfg["workers"])

    train_loader = loader(train_pools, train_negative, cfg["train_samples"], training=True)
    monitor_loader = loader(train_pools, train_negative, max(1, cfg["train_samples"] // 10))
    val_loader = loader(val_pools, val_negative, cfg["val_samples"])

    run_dir = base / cfg["output_dir"]
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"Select an empty output_dir: {run_dir}")
    weights = cfg.get("initial_weights")
    model = ProstateSegmenter(imagenet=cfg.get("imagenet", True) and not weights)
    if weights:
        load_weights(model, base / weights)
    model.to(device)
    network = model
    if device.type == "cuda":
        # BatchNorm in the pooled ASPP branch needs at least two samples per GPU.
        count = min(torch.cuda.device_count(), batch // 2)
        while count > 1 and batch % math.ceil(batch / count) == 1:
            count -= 1
        if count > 1:
            network = torch.nn.DataParallel(model, device_ids=list(range(count)))
    optimizer = RAdam(model.parameters(), weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    alpha = cfg["focal_alpha"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    best = -1
    with (run_dir / "metrics.csv").open("w", newline="") as stream:
        for epoch in range(cfg["epochs"]):
            lr = learning_rate(epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            row = {"epoch": epoch, "lr": lr}
            for name, metrics in (
                ("train", run_epoch(network, train_loader, device, alpha, optimizer, scaler)),
                ("train_monitor", run_epoch(network, monitor_loader, device, alpha)),
                ("val", run_epoch(network, val_loader, device, alpha)),
            ):
                row.update({f"{name}_{key}": value for key, value in metrics.items()})
            miou = (row["val_ca_iou"] + row["val_bg_iou"]) / 2
            row["val_mean_iou"] = miou
            if epoch == 0:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"Epoch {epoch + 1}: loss {row['train_loss']:.4f}, val mean IoU {miou:.4f}", flush=True)
            for filename in (["last.pth", "best.pth"] if miou > best else ["last.pth"]):
                temporary = run_dir / (filename + ".tmp")
                # Use the DataParallel prefix for checkpoint compatibility.
                torch.save(model.state_dict(prefix="module."), temporary)
                temporary.replace(run_dir / filename)
            best = max(best, miou)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a prostate lymph-node metastasis segmenter.")
    parser.add_argument("--config", required=True, type=Path, help="Training configuration (JSON)")
    train(parser.parse_args().config)
