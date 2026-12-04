"""Train and evaluate hotel-disjoint, source-aware TraffickCam retrieval."""
import argparse
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Subset

from datasets.tcam_retrieval import (DevicePrefetcher, TcamGalleryDataset, TcamIndex,
                                     TcamQueryDataset, build_tcam_train_loader,
                                     loader_options, tcam_collate)
from engine.retrieval_evaluator import RetrievalEvaluator
from engine.retrieval_reports import hotel_bootstrap, paired_bootstrap
from engine.tcam_trainer import TcamTrainer
from engine.tensorboard_logging import create_summary_writer, require_tensorboard, log_run_configuration, log_evaluation
from loss.source_retrieval import SourceRetrievalObjective
from model import MultiImageHybrid, SetRetrievalModel


MODEL_KEYS = ("model", "architecture", "fusion", "embedding_dim", "spatial_grid",
              "fusion_depth", "fusion_heads", "image_size", "max_query_views")
RUNTIME_KEYS = {"config", "output", "index", "device", "workers", "threads", "log_interval",
                "checkpoint", "resume", "eval_only", "split", "eval_every", "bootstrap",
                "nested", "query_batch_size", "gallery_batch_size", "query_chunk_size",
                "gallery_chunk_size", "embedding_cache", "cache_gallery_on_device",
                "pretrained", "pretrained_path", "stop_after_epoch",
                "tensorboard", "tensorboard_dir", "tensorboard_flush_secs"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON defaults; explicit command-line options override them")
    parser.add_argument("--index", default="/scratch/astylianou/tcam-retrieval-v1/index-v2")
    parser.add_argument("--output", default="output/tcam-retrieval")
    parser.add_argument("--model", choices=("legacy", "set"), default="set")
    parser.add_argument("--architecture", default="vit_base_patch16_dinov3.lvd1689m")
    parser.add_argument("--fusion", choices=("mean", "attention"), default="attention")
    for name, default in (("embedding_dim", 512), ("max_query_views", 4), ("image_size", 224),
                          ("spatial_grid", 2), ("fusion_depth", 2), ("fusion_heads", 8),
                          ("hotels_per_batch", 48), ("positive_gallery_size", 4),
                          ("steps_per_epoch", 1000), ("epochs", 20), ("freeze_epochs", 1),
                          ("warmup_steps", 500), ("queue_size", 16384), ("queue_max_age", 128),
                          ("queue_warmup", 100), ("seed", 0), ("prefetch_factor", 2),
                          ("threads", 2), ("eval_every", 1), ("bootstrap", 1000),
                          ("distractor_hotels", 10000), ("distractor_images_per_hotel", 4),
                          ("query_batch_size", 16), ("gallery_batch_size", 128),
                          ("query_chunk_size", 16), ("gallery_chunk_size", 32768),
                          ("max_eval_queries", 0), ("log_interval", 20), ("stop_after_epoch", 0),
                          ("tensorboard_flush_secs", 30)):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in (("lr", 1e-4), ("backbone_lr", 1e-5), ("weight_decay", 0.05),
                          ("grad_clip", 5.0), ("app_fraction", 0.5), ("paired_fraction", 0.5),
                          ("within_weight", 0.25), ("view_loss_weight", 0.5), ("temperature", 0.1),
                          ("single_view_probability", 0.25), ("view_dropout", 0.15),
                          ("hybrid_alpha", 0.5)):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    for name, default in (("pretrained", True), ("source_aware", True), ("balanced_views", True),
                          ("nested", True), ("cache_gallery_on_device", True), ("tensorboard", True)):
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction,
                            default=default)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--decoder", choices=("pil", "pil-draft"), default="pil-draft")
    parser.add_argument("--augmentation", choices=("basic", "robust"), default="robust")
    parser.add_argument("--loss-mode", choices=("epshn", "ep", "ephn"), default="epshn")
    parser.add_argument("--pretrained-path", help="Local backbone weights accepted by timm's pretrained loader")
    parser.add_argument("--checkpoint", help="Initialize weights from a compatible new-pipeline checkpoint")
    parser.add_argument("--resume", help="Restore the complete new-pipeline training state")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--embedding-cache", help="Optional destination for extraction caches; always refreshed")
    parser.add_argument("--tensorboard-dir", help="Event directory; defaults to OUTPUT/tensorboard")
    parser.add_argument("--eval-seed", type=int, default=None,
                        help="Fixed gallery/subsampling/bootstrap seed; defaults to the training seed")
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        defaults = json.loads(Path(preliminary.config).read_text())
        unknown = set(defaults) - {a.dest for a in parser._actions}
        if unknown:
            parser.error(f"Unknown configuration keys: {sorted(unknown)}")
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.eval_seed is None:
        args.eval_seed = args.seed
    # argparse does not check choices/types of JSON defaults.
    for action in parser._actions:
        value = getattr(args, action.dest, None)
        if value is not None and action.choices and value not in action.choices:
            parser.error(f"Invalid {action.dest}: {value!r}")
        if value is not None and action.type in {int, float}:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (
                    action.type is int and not isinstance(value, int)) or not math.isfinite(value):
                parser.error(f"Invalid numeric {action.dest}: {value!r}")
        if isinstance(action, argparse.BooleanOptionalAction) and not isinstance(value, bool):
            parser.error(f"{action.dest} must be boolean")
    for key in ("embedding_dim", "max_query_views", "image_size", "fusion_depth", "fusion_heads",
                "hotels_per_batch", "positive_gallery_size", "steps_per_epoch", "epochs", "threads",
                "prefetch_factor", "queue_max_age", "eval_every", "bootstrap", "query_batch_size",
                "gallery_batch_size", "query_chunk_size", "gallery_chunk_size", "log_interval", "tensorboard_flush_secs"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    for key in ("spatial_grid", "freeze_epochs", "warmup_steps", "queue_size", "queue_warmup",
                "max_eval_queries", "distractor_images_per_hotel", "stop_after_epoch",
                "within_weight", "view_loss_weight", "weight_decay"):
        if getattr(args, key) < 0:
            parser.error(f"{key} must be non-negative")
    if args.workers is not None and args.workers < 0 or args.distractor_hotels < -1:
        parser.error("Invalid worker/distractor count")
    if args.max_query_views < 2 or args.hotels_per_batch < 2:
        parser.error("Multi-image evaluation needs >=2 max views and training needs >=2 hotels")
    if not 0 < args.app_fraction < 1 or not 0 <= args.paired_fraction <= 1:
        parser.error("Invalid source quotas")
    if not 0 <= args.single_view_probability <= 1 or not 0 <= args.view_dropout < 1:
        parser.error("Invalid singleton/dropout probability")
    if min(args.lr, args.backbone_lr, args.temperature, args.grad_clip) <= 0:
        parser.error("Learning rates, temperature, and gradient clipping must be positive")
    if not 0 <= args.hybrid_alpha <= 1 or args.embedding_dim % args.fusion_heads:
        parser.error("Invalid hybrid weight or attention dimension")
    if args.checkpoint and args.resume:
        parser.error("Use either --checkpoint or --resume")
    if args.eval_only and not (args.checkpoint or args.resume):
        parser.error("Evaluation requires a checkpoint")
    if not args.eval_only and args.split != "val":
        parser.error("Training selection must use validation; test is evaluation-only")
    if args.model == "legacy" and args.freeze_epochs:
        parser.error("Legacy control requires --freeze-epochs 0")
    if args.model == "legacy" and args.pretrained_path:
        parser.error("--pretrained-path is supported by the shared encoder; legacy uses its timm pretrained tag")
    if args.source_aware and not args.balanced_views:
        parser.error("Source-aware training requires balanced per-collection view losses")
    if args.resume and not args.eval_only and Path(args.resume).resolve().parent != Path(args.output).resolve():
        parser.error("Resume in the original output directory to preserve its selected best checkpoint")
    return args


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def model_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def compact_report(reports, report_path):
    """Keep logs/checkpoints small; full query-level evidence is in the JSON report."""
    return {"report": str(report_path), "protocol": reports["protocol"], "recall_at_1": {
        name: {"hotel_hybrid": report["hotel_bootstrap"]["metrics"]["hotel/max/hybrid/recall@1"],
               "direct_image": report["image"]["joint"]["recall@1"],
               "queries": report["num_queries"], "gallery_images": report["num_gallery_images"]}
        for name, report in reports.items() if isinstance(report, dict) and "hotel_bootstrap" in report}}


def make_model(args, load_pretrained=True):
    if args.model == "legacy":
        return MultiImageHybrid(args.architecture, num_classes=1, n=args.max_query_views,
                                pretrained_weights=args.pretrained and load_pretrained,
                                image_size=args.image_size)
    return SetRetrievalModel(args.architecture, args.embedding_dim, args.max_query_views,
                             args.image_size, args.fusion, args.spatial_grid,
                             args.fusion_depth, args.fusion_heads,
                             pretrained=args.pretrained and load_pretrained,
                             pretrained_path=args.pretrained_path if load_pretrained else None)


def validate_checkpoint(payload, config, resume=False):
    saved = payload.get("config", {})
    keys = set(config) - RUNTIME_KEYS if resume else set(MODEL_KEYS) | {"index_sha256", "train_hotels_sha256"}
    for key in sorted(keys):
        # Older checkpoints used the training seed for evaluation too.
        value = saved.get(key, saved.get("seed") if key == "eval_seed" else None)
        if value != config[key] or (key not in saved and key != "eval_seed"):
            raise ValueError(f"Checkpoint configuration mismatch for {key}: {value!r} != {config[key]!r}")


def build_optimizer(model, args):
    backbone = getattr(model, "backbone", getattr(model, "model", None))
    backbone_ids = {id(p) for p in backbone.parameters()}
    groups = [{"params": list(backbone.parameters()), "lr": args.backbone_lr},
              {"params": [p for p in model.parameters() if id(p) not in backbone_ids], "lr": args.lr}]
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def build_scheduler(optimizer, args):
    total = args.epochs * args.steps_per_epoch
    warmup = min(args.warmup_steps, max(0, total - 1))
    def multiplier(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def evaluate(model, index, args, logger, tag, normalization, summary_writer=None, global_step=0):
    evaluator = RetrievalEvaluator(model, args.device, logger=logger)
    gallery_dataset = TcamGalleryDataset(index, args.split, include_train_distractors=args.distractor_hotels != 0,
                                         image_size=args.image_size,
                                         distractor_hotels=None if args.distractor_hotels == -1 else args.distractor_hotels,
                                         distractor_images_per_hotel=args.distractor_images_per_hotel, seed=args.eval_seed)
    options = loader_options(args.workers, args.prefetch_factor, torch.device(args.device).type == "cuda")
    def loader(dataset, batch_size, query=False):
        raw = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         collate_fn=tcam_collate if query else None,
                         generator=torch.Generator().manual_seed(args.eval_seed), **options)
        return DevicePrefetcher(raw, args.device, **normalization)
    cache = Path(args.embedding_cache) / tag if args.embedding_cache else None
    gallery = evaluator.extract_gallery(loader(gallery_dataset, args.gallery_batch_size),
                                         cache_path=cache / "gallery.pt" if cache else None, overwrite_cache=True)
    settings = dict(ks=(1, 5, 10, 100), hotel_top_m=(1,), hybrid_alpha=args.hybrid_alpha,
                    query_chunk_size=args.query_chunk_size, gallery_chunk_size=args.gallery_chunk_size,
                    cache_gallery_on_device=args.cache_gallery_on_device, return_per_query=True)
    def score(queries):
        report = evaluator.evaluate_embeddings(queries["joint_embeddings"], queries["view_embeddings"],
                                                queries["labels"], gallery["embeddings"], gallery["labels"],
                                                query_view_mask=queries["view_mask"], **settings)
        report["hotel_bootstrap"] = hotel_bootstrap(report["per_query"], args.bootstrap, args.eval_seed)
        return report

    protocols = [("multi", None)] + ([("nested", n) for n in range(1, args.max_query_views + 1)] if args.nested else [])
    reports = {}
    for mode, count in protocols:
        dataset = TcamQueryDataset(index, args.split, max_views=args.max_query_views,
                                    image_size=args.image_size, mode=mode, nested_views=count)
        name = mode if count is None else f"nested_{count}"
        if not len(dataset):
            reports[name] = {"skipped": "No eligible collections"}
            continue
        if args.max_eval_queries and len(dataset) > args.max_eval_queries:
            chosen = np.random.default_rng(args.eval_seed).choice(len(dataset), args.max_eval_queries, replace=False)
            dataset = Subset(dataset, np.sort(chosen).tolist())
        queries = evaluator.extract_queries(loader(dataset, args.query_batch_size, query=True),
                                             cache_path=cache / f"{name}.pt" if cache else None, overwrite_cache=True)
        reports[name] = score(queries)
        reports[name]["query_paths_sha256"] = hashlib.sha256(json.dumps(queries["paths"]).encode()).hexdigest()
        reports[name]["query_view_counts"] = queries["view_mask"].sum(1).tolist()
        if mode == "multi":
            mask = queries["view_mask"]
            singles = queries["view_embeddings"][mask]
            labels = queries["labels"][:, None].expand_as(mask)[mask]
            reports["single_paired"] = score({"joint_embeddings": singles, "view_embeddings": singles[:, None],
                                                "labels": labels, "view_mask": torch.ones(len(singles), 1, dtype=torch.bool)})
    if "per_query" in reports.get("nested_1", {}):
        reports["paired_gains_over_one_view"] = {
            str(n): paired_bootstrap(reports["nested_1"]["per_query"], reports[f"nested_{n}"]["per_query"],
                                      args.bootstrap, args.eval_seed)
            for n in range(2, args.max_query_views + 1)}
    reports["protocol"] = {"split": args.split, "query_source": "TraffickCam", "gallery_source": "website",
                            "distractor_hotels_requested": args.distractor_hotels,
                            "distractor_images_per_hotel": args.distractor_images_per_hotel,
                            "gallery_ids_sha256": hashlib.sha256(index.records["id"][gallery_dataset.rows].tobytes()).hexdigest(),
                            "max_eval_queries": args.max_eval_queries, "seed": args.eval_seed,
                            "nested_population": f"Same selected {args.max_query_views}-image sessions, truncated in fixed random order",
                            "selection_metric": "multi/hotel_bootstrap/metrics/hotel/max/hybrid/recall@1/estimate"}
    report_path = Path(args.output) / f"{tag}.json"
    write_json(report_path, reports)
    log_evaluation(summary_writer, reports, step=global_step, split=args.split)
    selection = reports["multi"]["hotel_bootstrap"]["metrics"]["hotel/max/hybrid/recall@1"]["estimate"]
    return compact_report(reports, report_path), selection


def main(argv=None):
    args = parse_args(argv)
    if args.tensorboard:
        require_tensorboard()  # Fail before creating a run or loading model weights.
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    output = Path(args.output)
    if not args.eval_only and not args.resume and (output / "config.json").exists():
        raise FileExistsError(f"Run exists at {output}; use --resume or a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                         handlers=[logging.StreamHandler(), logging.FileHandler(output / "retrieval.log")], force=True)
    logger = logging.getLogger("tcam")
    index = TcamIndex(args.index)
    config = vars(args).copy()
    config["index_sha256"] = file_digest(Path(args.index) / "manifest.json")
    config["train_hotels_sha256"] = hashlib.sha256(index.hotels[index.train_hotels].tobytes()).hexdigest()
    checkpoint_path = args.resume or args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path else None
    if checkpoint:
        validate_checkpoint(checkpoint, config, resume=bool(args.resume and not args.eval_only))
    model = make_model(args, load_pretrained=checkpoint is None).to(args.device)
    if checkpoint:
        model.load_state_dict(checkpoint["model"], strict=True)
    backbone = getattr(model, "backbone", getattr(model, "model", None))
    pretrained_config = getattr(backbone, "pretrained_cfg", {})
    normalization = {"mean": pretrained_config.get("mean", (0.485, 0.456, 0.406)),
                     "std": pretrained_config.get("std", (0.229, 0.224, 0.225))}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    logger.info("torch=%s timm=%s model=%s architecture=%s", torch.__version__, timm.__version__, args.model, args.architecture)
    provenance = {"config": config, "torch": torch.__version__, "timm": timm.__version__,
                  "git_commit": commit, "git_dirty": dirty, "normalization": normalization,
                  "initial_backbone_sha256": model_digest(backbone),
                  "source_sha256": {str(p): file_digest(p) for directory in ("model", "loss", "engine", "datasets")
                                    for p in sorted(Path(directory).glob("*.py"))},
                  "runner_sha256": file_digest(Path(__file__))}
    if args.eval_only:
        digest = file_digest(checkpoint_path)[:16]
        protocol_digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
        tag = f"evaluation-{args.split}-{digest}-{protocol_digest}"
        write_json(output / f"{tag}-config.json", provenance)
        step = checkpoint.get("global_step", checkpoint.get("objective", {}).get("_extra_state", {}).get("step", 0))
        writer = create_summary_writer(args.tensorboard_dir or output / "tensorboard" / tag,
                                        enabled=args.tensorboard, flush_secs=args.tensorboard_flush_secs)
        try:
            log_run_configuration(writer, provenance, step)
            evaluate(model, index, args, logger, tag, normalization, writer, step)
        finally:
            if writer is not None:
                writer.close()
        return
    if not args.resume:
        write_json(output / "config.json", provenance)
    raw_loader = build_tcam_train_loader(
        index, hotels_per_batch=args.hotels_per_batch, steps_per_epoch=args.steps_per_epoch,
        workers=args.workers, prefetch_factor=args.prefetch_factor,
        pin_memory=torch.device(args.device).type == "cuda", app_fraction=args.app_fraction,
        paired_fraction=args.paired_fraction, seed=args.seed, image_size=args.image_size,
        max_query_views=args.max_query_views, positive_gallery_size=args.positive_gallery_size,
        decoder=args.decoder, augmentation=args.augmentation,
        single_view_probability=args.single_view_probability, view_dropout=args.view_dropout)
    train_loader = DevicePrefetcher(raw_loader, args.device, **normalization)
    objective = SourceRetrievalObjective(args.loss_mode, args.temperature, args.source_aware,
                                          args.within_weight, args.view_loss_weight, args.balanced_views,
                                          args.queue_size, args.queue_max_age, args.queue_warmup).to(args.device)
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    trainer = TcamTrainer(model, objective, optimizer, args.device, logger, output,
                           scheduler=scheduler, freeze_epochs=args.freeze_epochs,
                           grad_clip_norm=args.grad_clip, log_interval=args.log_interval,
                           num_training_hotels=len(index.train_hotels),
                           checkpoint_metadata={"config": config})
    start_epoch, best_score = (trainer.restore_training_state(checkpoint) if args.resume else (1, float("-inf")))
    if args.resume:
        provenance["resumed_checkpoint_sha256"] = file_digest(args.resume)
        write_json(output / f"resume-epoch-{start_epoch:03d}-config.json", provenance)
    final_epoch = min(args.epochs, args.stop_after_epoch) if args.stop_after_epoch else args.epochs
    # Stop after an epoch without altering the original optimizer schedule; resume
    # uses the same total budget. This is also useful for inexpensive resume tests.
    writer = create_summary_writer(args.tensorboard_dir or output / "tensorboard",
                                    enabled=args.tensorboard,
                                    purge_step=trainer.global_step + 1 if args.resume else None,
                                    flush_secs=args.tensorboard_flush_secs)
    trainer.summary_writer = writer
    try:
        log_run_configuration(writer, provenance, trainer.global_step)
        if writer is not None:
            logger.info("TensorBoard events: %s", writer.log_dir)
        def validate(model, epoch):
            started = time.perf_counter()
            metrics, score = evaluate(model, index, args, logger, f"validation-epoch-{epoch:03d}",
                                      normalization, writer, trainer.global_step)
            trainer.record_validation(score, time.perf_counter() - started)
            return metrics, score
        trainer.fit(train_loader, final_epoch, start_epoch=start_epoch, best_score=best_score,
                    eval_every=args.eval_every, validate_fn=validate)
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
