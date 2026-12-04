"""Measure actual decode/collate/transfer throughput, with no model training."""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

# Conda MKL + torch/libgomp must agree when DataLoader spawns workers.
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.tcam_retrieval import build_tcam_train_loader, DevicePrefetcher


def benchmark(args):
    torch.set_num_threads(2)
    started = time.perf_counter()
    loader = build_tcam_train_loader(
        args.index, hotels_per_batch=args.hotels_per_batch,
        steps_per_epoch=args.warmup + args.batches, workers=args.workers,
        prefetch_factor=args.prefetch_factor, decoder=args.decoder,
        image_size=args.image_size, seed=args.seed, pin_memory=args.device.startswith("cuda"),
        app_fraction=args.app_fraction, paired_fraction=args.paired_fraction)
    prepared = time.perf_counter() - started
    wrapped = DevicePrefetcher(loader, args.device)
    images = 0
    sources = np.zeros(2, dtype=np.int64)
    episodes = np.zeros(2, dtype=np.int64)
    cross = 0
    waits = []
    iterator = iter(wrapped)
    for step in range(args.warmup + args.batches):
        if step == args.warmup:
            measured_start = time.perf_counter()
        before = time.perf_counter()
        batch = next(iterator)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - before
        if step < args.warmup:
            continue
        waits.append(elapsed)
        for prefix in ("query", "gallery"):
            mask = batch[prefix + "_mask"]
            selected = batch[prefix + "_sources"][mask]
            count = torch.bincount(selected, minlength=2).cpu().numpy()
            sources += count
            images += int(mask.sum())
        domains = batch["query_sources"][:, 0]
        episodes += torch.bincount(domains, minlength=2).cpu().numpy()
        cross += int(((batch["gallery_sources"] != domains[:, None]) & batch["gallery_mask"]).any(1).sum())
        if not torch.isfinite(batch["query_images"]).all() or not torch.isfinite(batch["gallery_images"]).all():
            raise AssertionError("Nonfinite normalized batch")
        if any(len(set(q[qm].tolist()) & set(g[gm].tolist())) for q, qm, g, gm in zip(
                batch["query_ids"], batch["query_mask"], batch["gallery_ids"], batch["gallery_mask"])):
            raise AssertionError("Query/gallery asset leakage")
    wall_seconds = time.perf_counter() - measured_start
    seconds = sum(waits)
    report = {"workers": args.workers, "decoder": args.decoder, "device": args.device,
              "index_directory": str(args.index.resolve()),
              "index_manifest_sha256": hashlib.sha256((args.index / "manifest.json").read_bytes()).hexdigest(),
              "seed": args.seed, "prefetch_factor": args.prefetch_factor,
              "app_fraction": args.app_fraction, "paired_fraction": args.paired_fraction,
              "batch_hotels": args.hotels_per_batch, "image_size": args.image_size,
              "warmup_batches": args.warmup, "measured_batches": args.batches,
              "construction_seconds": prepared, "batch_wait_seconds_mean": seconds / args.batches,
              "batch_wait_seconds_p95": float(np.percentile(waits, 95)),
              "images": images, "images_per_second": images / wall_seconds,
              "measured_wall_seconds": wall_seconds,
              "query_episodes_by_source": episodes.tolist(), "images_by_source": sources.tolist(),
              "cross_source_positive_episode_fraction": cross / int(episodes.sum()),
              "max_parent_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "scope": "warm wall throughput including decode/resize/collate/H2D/normalization and batch integrity checks; excludes model compute"}
    print(json.dumps(report, indent=2), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--decoder", choices=["pil", "pil-draft"], default="pil-draft")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--hotels-per-batch", type=int, default=48)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--warmup", type=int, default=64)
    p.add_argument("--batches", type=int, default=256)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--app-fraction", type=float, default=.5)
    p.add_argument("--paired-fraction", type=float, default=.5)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.batches < 1 or args.warmup < 0:
        p.error("Need positive measured batches and nonnegative warmup")
    if args.batches < 4 * args.workers * args.prefetch_factor:
        print("Short diagnostic run: queued batches can inflate throughput; use >=4x the prefetch queue for sustained measurements.", file=sys.stderr)
    benchmark(args)


if __name__ == "__main__":
    main()
