"""Small scalar/text TensorBoard interface; optional when logging is disabled."""
import json
import math


def require_tensorboard():
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise RuntimeError(
            "TensorBoard is enabled but unavailable. Install requirements-tcam.txt "
            "or use --no-tensorboard. On gpu3 include the TensorBoard overlay in PYTHONPATH."
        ) from error
    return SummaryWriter


def create_summary_writer(directory, *, enabled=True, purge_step=None, flush_secs=30):
    if not enabled:
        return None
    SummaryWriter = require_tensorboard()
    return SummaryWriter(log_dir=str(directory), purge_step=purge_step,
                         max_queue=1000, flush_secs=flush_secs)


def log_run_configuration(writer, provenance, step=0):
    if writer is not None:
        writer.add_text("run/configuration", "```json\n" + json.dumps(
            provenance, indent=2, sort_keys=True) + "\n```", step)


def log_scalar_tree(writer, prefix, values, step):
    """Log only finite numeric leaves; never serialize per-image rows as scalars."""
    if writer is None:
        return
    for name, value in values.items():
        tag = f"{prefix}/{name}"
        if isinstance(value, dict):
            log_scalar_tree(writer, tag, value, step)
        elif isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
            writer.add_scalar(tag, value, step)


def log_evaluation(writer, reports, *, step, split):
    if writer is None:
        return
    for name, report in reports.items():
        if not isinstance(report, dict) or "hotel" not in report:
            continue
        prefix = f"{split}/{name}"
        log_scalar_tree(writer, f"{prefix}/hotel", report["hotel"], step)
        log_scalar_tree(writer, f"{prefix}/image", report["image"], step)
        log_scalar_tree(writer, f"{prefix}/hotel_macro_ci95", report["hotel_bootstrap"]["metrics"], step)
        log_scalar_tree(writer, f"{prefix}/population", {
            key: report[key] for key in ("num_queries", "num_gallery_images", "num_gallery_hotels",
                                         "num_queries_with_gallery_match")}, step)
        counts = report.get("query_view_counts", [])
        if counts:
            writer.add_scalar(f"{prefix}/population/mean_query_views", sum(counts) / len(counts), step)
    for count, report in reports.get("paired_gains_over_one_view", {}).items():
        log_scalar_tree(writer, f"{split}/paired_gain/{count}_vs_1", report["metrics"], step)
    selection = reports["multi"]["hotel_bootstrap"]["metrics"]["hotel/max/hybrid/recall@1"]["estimate"]
    writer.add_scalar(f"{split}/selection/hotel_recall@1", selection, step)
    writer.add_text(f"{split}/protocol", "```json\n" + json.dumps(
        reports["protocol"], indent=2, sort_keys=True) + "\n```", step)
    writer.flush()


def training_metric_tag(name):
    if name in {"total", "joint", "view"}:
        return f"train/loss/{name}"
    if name.endswith("_loss"):
        return f"train/loss/{name.removesuffix('_loss')}"
    if name.endswith("_candidate_r1"):
        return f"train_candidates/{name.removesuffix('_candidate_r1')}/recall@1"
    return f"train/mining/{name}"
