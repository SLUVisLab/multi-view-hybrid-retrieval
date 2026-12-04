"""Check real TraffickCam batches with the existing trainer and evaluator."""
import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import (build_tcam_train_loader, DevicePrefetcher, TcamIndex,
                      TcamQueryDataset, TcamGalleryDataset, tcam_collate)
from engine.retrieval_trainer import RetrievalTrainer
from engine.retrieval_evaluator import RetrievalEvaluator
from loss import EasyPositiveLoss
from model import MultiImageHybrid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    index = TcamIndex(args.index)
    loader = build_tcam_train_loader(index, hotels_per_batch=4, steps_per_epoch=1,
                                    workers=2, image_size=32)
    batch = next(iter(DevicePrefetcher(loader, args.device)))
    model = MultiImageHybrid("vit_tiny_patch16_224", num_classes=8, n=4,
                             pretrained_weights=False, image_size=32).to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    with tempfile.TemporaryDirectory() as tmp:
        trainer = RetrievalTrainer(model, EasyPositiveLoss(), optimizer, args.device,
                                   logging.getLogger("smoke"), tmp, classification_loss_weight=0)
        with torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16,
                            enabled=args.device.startswith("cuda")):
            loss, _ = trainer._forward_batch(batch, epoch=6)
        if not torch.isfinite(loss):
            raise AssertionError("Nonfinite retrieval training loss")
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise AssertionError("Nonfinite retrieval gradients")
        optimizer.step()
    model.eval()
    query = TcamQueryDataset(index, "val", image_size=32)
    gallery = TcamGalleryDataset(index, "val", image_size=32)
    evaluator = RetrievalEvaluator(model, args.device)
    qloader = DevicePrefetcher(DataLoader(Subset(query, range(min(4, len(query)))),
                              batch_size=4, collate_fn=tcam_collate), args.device)
    gloader = DevicePrefetcher(DataLoader(Subset(gallery, range(min(8, len(gallery)))), batch_size=8), args.device)
    queries = evaluator.extract_queries(qloader)
    references = evaluator.extract_gallery(gloader)
    print("TRAINER LOSS", float(loss.detach()))
    print("QUERY CACHE KEYS", sorted(queries))
    print("GALLERY CACHE KEYS", sorted(references))
    print("TCAM TRAINER/EVALUATOR SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
