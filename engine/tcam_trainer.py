"""Training adapter for shared/set encoders and source-aware retrieval."""
import os
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .retrieval_trainer import RetrievalTrainer, _branch_embedding
from .tensorboard_logging import log_scalar_tree, training_metric_tag


class TcamTrainer(RetrievalTrainer):
    def __init__(self, *args, freeze_epochs=1, summary_writer=None, num_training_hotels=None, **kwargs):
        super().__init__(*args, classification_loss_weight=0, **kwargs)
        self.device = torch.device(self.device)
        self.freeze_epochs = freeze_epochs
        self.training_seconds = 0.0
        self.summary_writer = summary_writer
        self.global_step = 0
        self.images_seen = self.episodes_seen = self.coverage_start_step = 0
        self.hotel_seen = np.zeros(num_training_hotels, dtype=bool) if num_training_hotels is not None else None
        self.best_validation_score = float("-inf")
        self._tb_values = {}
        self._tb_counts = {}
        self._tb_window_started = time.perf_counter()
        self._tb_images = self._tb_episodes = self._tb_queries = self._tb_gallery = 0
        self._tb_app_queries = self._tb_app_images = 0
        self._epoch_images = 0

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

    def _on_train_batch_end(self, values, batch, epoch, batch_index, num_batches,
                            optimizer_stepped, grad_norm, learning_rates):
        if optimizer_stepped:
            self.global_step += 1
        queries = batch["query_mask"].detach().cpu().bool()
        gallery = batch["gallery_mask"].detach().cpu().bool()
        qcount, gcount, episodes = int(queries.sum()), int(gallery.sum()), len(queries)
        self.images_seen += qcount + gcount
        self.episodes_seen += episodes
        self._epoch_images += qcount + gcount
        if self.hotel_seen is not None:
            labels = np.unique(batch["query_label"].detach().cpu().numpy())
            if labels.min() < 0 or labels.max() >= len(self.hotel_seen):
                raise ValueError("Training labels exceed the hotel coverage table")
            self.hotel_seen[labels] = True
        if self.summary_writer is None:
            return
        for name, value in values.items():
            if name.startswith("classification") or not math.isfinite(value):
                continue
            tag = training_metric_tag(name)
            self._tb_values[tag] = self._tb_values.get(tag, 0) + value
            self._tb_counts[tag] = self._tb_counts.get(tag, 0) + 1
        if grad_norm is not None:
            norm = float(grad_norm.detach())
            for tag, value in (("optimizer/grad_norm_before_clip", norm),
                               ("optimizer/clipped_fraction", float(norm > self.grad_clip_norm))):
                self._tb_values[tag] = self._tb_values.get(tag, 0) + value
                self._tb_counts[tag] = self._tb_counts.get(tag, 0) + 1
        sources = batch["query_sources"].detach().cpu()
        gallery_sources = batch["gallery_sources"].detach().cpu()
        first_source = sources.gather(1, queries.long().argmax(1)[:, None])[:, 0]
        self._tb_app_queries += int((first_source == 0).sum())
        self._tb_app_images += int((sources[queries] == 0).sum() + (gallery_sources[gallery] == 0).sum())
        self._tb_images += qcount + gcount
        self._tb_episodes += episodes
        self._tb_queries += qcount
        self._tb_gallery += gcount
        if not ((optimizer_stepped and self.global_step % self.log_interval == 0) or batch_index == num_batches):
            return
        writer, step = self.summary_writer, self.global_step
        for tag, total in self._tb_values.items():
            writer.add_scalar(tag, total / self._tb_counts[tag], step)
        elapsed = max(time.perf_counter() - self._tb_window_started, 1e-9)
        log_scalar_tree(writer, "train/data", {
            "mean_query_views": self._tb_queries / max(1, self._tb_episodes),
            "mean_gallery_views": self._tb_gallery / max(1, self._tb_episodes),
            "app_query_episode_fraction": self._tb_app_queries / max(1, self._tb_episodes),
            "app_image_fraction": self._tb_app_images / max(1, self._tb_images)}, step)
        log_scalar_tree(writer, "train/performance", {
            "images_per_second": self._tb_images / elapsed,
            "episodes_per_second": self._tb_episodes / elapsed}, step)
        log_scalar_tree(writer, "progress", {"epoch": epoch, "images_seen": self.images_seen,
                                             "episodes_seen": self.episodes_seen,
                                             "coverage_start_step": self.coverage_start_step}, step)
        if self.hotel_seen is not None:
            log_scalar_tree(writer, "progress", {"unique_hotels_seen": int(self.hotel_seen.sum()),
                                                 "hotel_coverage_fraction": float(self.hotel_seen.mean())}, step)
        for i, lr in enumerate(learning_rates):
            name = ("backbone", "head")[i] if i < 2 else f"group_{i}"
            writer.add_scalar(f"optimizer/lr_{name}", lr, step)
        writer.add_scalar("optimizer/backbone_frozen", int(getattr(self.model, "backbone_frozen", False)), step)
        if self.grad_clip_norm is not None:
            writer.add_scalar("optimizer/clip_threshold", self.grad_clip_norm, step)
        self._tb_values.clear()
        self._tb_counts.clear()
        self._tb_images = self._tb_episodes = self._tb_queries = self._tb_gallery = 0
        self._tb_app_queries = self._tb_app_images = 0
        self._tb_window_started = time.perf_counter()

    def record_validation(self, score, elapsed_seconds):
        self.best_validation_score = max(self.best_validation_score, score)
        log_scalar_tree(self.summary_writer, "val", {
            "duration_seconds": elapsed_seconds,
            "selection": {"best_hotel_recall@1": self.best_validation_score}}, self.global_step)

    def train_epoch(self, dataloader, epoch):
        if hasattr(self.model, "freeze_backbone"):
            self.model.freeze_backbone(epoch <= self.freeze_epochs)
        self.criterion.train()
        started = time.perf_counter()
        self._tb_window_started = started
        self._epoch_images = 0
        if torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        super().train_epoch(dataloader, epoch)
        elapsed = time.perf_counter() - started
        self.training_seconds += elapsed
        log_scalar_tree(self.summary_writer, "train/performance", {
            "epoch_seconds": elapsed, "cumulative_seconds": self.training_seconds,
            "epoch_images_per_second": self._epoch_images / max(elapsed, 1e-9)}, self.global_step)
        if self.device.type == "cuda":
            log_scalar_tree(self.summary_writer, "resources", {
                "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(self.device) / 2**30,
                "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved(self.device) / 2**30}, self.global_step)
        if self.summary_writer is not None:
            try:
                import resource
                peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                self.summary_writer.add_scalar("resources/main_process_peak_rss_gib",
                                                peak_rss / (2**30 if sys.platform == "darwin" else 2**20), self.global_step)
            except ImportError:
                pass
            self.summary_writer.flush()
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
                   "global_step": self.global_step,
                   "logging_state": {"images_seen": self.images_seen, "episodes_seen": self.episodes_seen,
                                     "hotel_seen": self.hotel_seen, "coverage_start_step": self.coverage_start_step},
                   "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                           "python": random.getstate(),
                           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        if self.scheduler is not None:
            payload["scheduler"] = self.scheduler.state_dict()
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)
        if self.summary_writer is not None:
            self.summary_writer.flush()
        self.logger.info("Saved retrieval checkpoint to %s", path)

    def restore_training_state(self, checkpoint):
        if "objective" not in checkpoint or "rng" not in checkpoint:
            raise ValueError("Resume requires a full TraffickCam training checkpoint")
        start_epoch, score = super().restore_training_state(checkpoint)
        self.criterion.load_state_dict(checkpoint["objective"])
        self.global_step = checkpoint.get("global_step", self.criterion.step)
        self.best_validation_score = score
        logging_state = checkpoint.get("logging_state", {})
        self.images_seen = logging_state.get("images_seen", 0)
        self.episodes_seen = logging_state.get("episodes_seen", 0)
        self.coverage_start_step = logging_state.get("coverage_start_step", self.global_step)
        if logging_state.get("hotel_seen") is not None:
            restored = np.asarray(logging_state["hotel_seen"], dtype=bool)
            if self.hotel_seen is not None and self.hotel_seen.shape != restored.shape:
                raise ValueError("Checkpoint hotel coverage table has a different size")
            self.hotel_seen = restored.copy()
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
