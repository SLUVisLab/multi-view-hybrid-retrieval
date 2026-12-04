"""Exercise pretrained DINOv3, source mining, negative memory and GPU backward on real images."""
import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from datasets.tcam_retrieval import TcamIndex, build_tcam_train_loader, DevicePrefetcher
from engine.tcam_trainer import TcamTrainer
from loss.source_retrieval import SourceRetrievalObjective
from tcam_main import parse_args, make_model, build_optimizer, build_scheduler, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", default="/scratch/astylianou/tcam-retrieval-v1/index-v2")
    p.add_argument("--architecture", default="vit_base_patch16_dinov3.lvd1689m")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--hotels", type=int, default=8)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--positive-gallery-size", type=int, default=4)
    p.add_argument("--queue-size", type=int, default=128)
    p.add_argument("--prefill-queue", action="store_true",
                   help="Fill memory with repeated real gallery descriptors to stress its full capacity")
    p.add_argument("--output", required=True)
    parsed = p.parse_args()
    args = parse_args(["--architecture", parsed.architecture, "--index", parsed.index,
                       "--device", parsed.device, "--hotels-per-batch", str(parsed.hotels),
                       "--steps-per-epoch", str(parsed.steps), "--epochs", "2", "--warmup-steps", "1",
                       "--queue-warmup", "0", "--image-size", str(parsed.image_size)])
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(2)
    torch.manual_seed(7)
    index = TcamIndex(args.index)
    raw = build_tcam_train_loader(index, hotels_per_batch=args.hotels_per_batch,
                                  steps_per_epoch=args.steps_per_epoch, workers=4,
                                  image_size=args.image_size, augmentation="robust",
                                  positive_gallery_size=parsed.positive_gallery_size,
                                  single_view_probability=.25, view_dropout=.15, seed=7)
    model = make_model(args).to(args.device)
    normalization = model.backbone.pretrained_cfg
    loader = DevicePrefetcher(raw, args.device, mean=normalization["mean"], std=normalization["std"])
    objective = SourceRetrievalObjective(queue_size=parsed.queue_size, queue_warmup=0).to(args.device)
    if parsed.prefill_queue and parsed.queue_size:
        sample = next(iter(loader))
        mask = sample["gallery_mask"].to(args.device)
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=torch.device(args.device).type,
                                             dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
            embeddings = model(sample["gallery_images"][mask][:, None], return_collection=False)["single"]["embeddings"]
        take = torch.arange(parsed.queue_size, device=args.device) % len(embeddings)
        objective.memory.enqueue(embeddings[take], sample["gallery_labels"].to(args.device)[mask][take],
                                  sample["gallery_sources"].to(args.device)[mask][take],
                                  sample["gallery_ids"].to(args.device)[mask][take], 0)
        del sample, embeddings, mask, take
    optimizer = build_optimizer(model, args)
    with tempfile.TemporaryDirectory() as tmp:
        trainer = TcamTrainer(model, objective, optimizer, args.device, logging.getLogger("smoke"), tmp,
                               scheduler=build_scheduler(optimizer, args), freeze_epochs=1,
                               grad_clip_norm=5, log_interval=1, checkpoint_metadata={"config": vars(args)})
        trainer.train_epoch(loader, 1)
        trainer.train_epoch(loader, 2)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise AssertionError("Nonfinite trained parameters")
        model.eval()
        batch = next(iter(loader))
        images = batch["query_images"]
        mask = batch["query_mask"].to(args.device)
        with torch.inference_mode():
            original = model(images, mask)
            order = torch.arange(images.shape[1] - 1, -1, -1, device=args.device)
            permuted = model(images[:, order], mask[:, order])
            torch.testing.assert_close(original["mv_collection"]["embeddings"],
                                       permuted["mv_collection"]["embeddings"], rtol=1e-4, atol=1e-5)
            filled = images.clone()
            filled[~mask] = float("nan")
            padding = model(filled, mask)
            torch.testing.assert_close(original["mv_collection"]["embeddings"],
                                       padding["mv_collection"]["embeddings"], rtol=1e-4, atol=1e-5)
            singleton = images[mask][:4, None]
            result = model(singleton)
            torch.testing.assert_close(result["mv_collection"]["embeddings"], result["single"]["embeddings"])
        report = {"architecture": args.architecture, "pretrained": True, "image_size": args.image_size,
                  "hotels_per_batch": args.hotels_per_batch, "training_batches": objective.step,
                  "positive_gallery_size": parsed.positive_gallery_size,
                  "queue_size": parsed.queue_size, "queue_prefilled": parsed.prefill_queue,
                  "frozen_and_unfrozen_backward": "passed", "permutation_padding_singleton": "passed",
                  "training_seconds": trainer.training_seconds,
                  "peak_allocated_gib": torch.cuda.max_memory_allocated(args.device) / 2**30
                  if args.device.startswith("cuda") else None}
        write_json(parsed.output, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
