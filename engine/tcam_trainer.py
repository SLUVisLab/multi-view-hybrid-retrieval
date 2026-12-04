"""Training adapter for shared/set encoders and source-aware retrieval."""
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .retrieval_trainer import RetrievalTrainer, _branch_embedding


class TcamTrainer(RetrievalTrainer):
    def __init__(self, *args, freeze_epochs=1, **kwargs):
        super().__init__(*args, classification_loss_weight=0, **kwargs)
        self.device = torch.device(self.device)
        self.freeze_epochs = freeze_epochs
        self.training_seconds = 0.0

    def _forward_batch(self, batch, epoch):
        keys = ("query_mask", "query_label", "gallery_mask", "gallery_labels",
                "query_sources", "gallery_sources", "query_ids", "gallery_ids")
        metadata = {k: batch[k].to(self.device, non_blocking=True) for k in keys}
        query_mask, gallery_mask = metadata["query_mask"], metadata["gallery_mask"]
        query = self.model(batch["query_images"].to(self.device, non_blocking=True),
                           view_mask=query_mask, return_embeddings=True, return_logits=False)
        gallery = self.model(batch["gallery_images"].to(self.device, non_blocking=True)[gallery_mask].unsqueeze(1),
                             return_embeddings=True, return_logits=False, return_collection=False)
        views = _branch_embedding(query, "single").reshape(*query_mask.shape, -1)
        loss, stats = self.criterion(
            _branch_embedding(query, "mv_collection"), views, metadata["query_label"],
            query_mask, metadata["query_sources"], _branch_embedding(gallery, "single"),
            metadata["gallery_labels"][gallery_mask], metadata["gallery_sources"][gallery_mask],
            metadata["gallery_ids"][gallery_mask], metadata["query_ids"])
        stats.update(classification=0, classification_weight=0)
        return loss, stats

    def train_epoch(self, dataloader, epoch):
        if hasattr(self.model, "freeze_backbone"):
            self.model.freeze_backbone(epoch <= self.freeze_epochs)
        self.criterion.train()
        started = time.perf_counter()
        if torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        super().train_epoch(dataloader, epoch)
        elapsed = time.perf_counter() - started
        self.training_seconds += elapsed
        self.logger.info("Epoch %d seconds=%.3f cumulative_training_seconds=%.3f optimizer_steps=%d peak_gpu_GiB=%.3f",
                         epoch, elapsed, self.training_seconds,
                         self.scheduler.last_epoch if self.scheduler else -1,
                         torch.cuda.max_memory_allocated(self.device) / 2**30
                         if torch.device(self.device).type == "cuda" else 0)

    def save_checkpoint(self, path, epoch, best_score, metrics=None):
        # One atomic write, including memory and RNG state for epoch-boundary resume.
        payload = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                   "objective": self.criterion.state_dict(), "epoch": epoch,
                   "best_score": best_score, "metrics": metrics or {},
                   "config": self.checkpoint_metadata["config"],
                   "training_seconds": self.training_seconds,
                   "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                           "python": random.getstate(),
                           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        if self.scheduler is not None:
            payload["scheduler"] = self.scheduler.state_dict()
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)
        self.logger.info("Saved retrieval checkpoint to %s", path)

    def restore_training_state(self, checkpoint):
        if "objective" not in checkpoint or "rng" not in checkpoint:
            raise ValueError("Resume requires a full TraffickCam training checkpoint")
        start_epoch, score = super().restore_training_state(checkpoint)
        self.criterion.load_state_dict(checkpoint["objective"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.training_seconds = checkpoint.get("training_seconds", 0)
        rng = checkpoint["rng"]
        torch.set_rng_state(rng["torch"].cpu())
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            if len(rng["cuda"]) != torch.cuda.device_count():
                raise ValueError("Exact resume requires the same visible CUDA device count")
            torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
        return start_epoch, score
