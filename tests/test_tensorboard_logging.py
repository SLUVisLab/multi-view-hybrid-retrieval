import copy
import importlib.util
import logging
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from engine.tcam_trainer import TcamTrainer
from engine.tensorboard_logging import (create_summary_writer, log_evaluation,
                                         log_run_configuration, log_scalar_tree)
from loss.easy_positive import EasyPositiveLoss
from loss.source_retrieval import SourceRetrievalObjective
from tcam_main import parse_args, build_optimizer, build_scheduler, validate_checkpoint


HAS_TENSORBOARD = importlib.util.find_spec("tensorboard") is not None


class TrainingDiagnosticsTests(unittest.TestCase):
    def test_candidate_accuracy_checks_hardest_not_mined_negative(self):
        query = torch.tensor([[1., 0]])
        gallery = torch.tensor([[.8, .6], [.9, math.sqrt(.19)], [.5, math.sqrt(.75)]])
        _, info = EasyPositiveLoss()(query, gallery, torch.tensor([1]),
                                     torch.tensor([1, 2, 3]), return_details=True)
        self.assertTrue(info["has_semi_hard"].item())
        self.assertAlmostEqual(info["negative_similarity"].item(), .5, places=6)
        self.assertAlmostEqual(info["hard_negative_similarity"].item(), .9, places=6)
        self.assertFalse(info["candidate_top1_correct"].item())

    def test_candidate_accuracy_respects_gallery_order_for_ties(self):
        embeddings = torch.tensor([[1., 0], [1., 0]])
        for labels, expected in (([1, 2], True), ([2, 1], False)):
            _, info = EasyPositiveLoss()(embeddings[:1], embeddings, torch.tensor([1]),
                                         torch.tensor(labels), return_details=True)
            self.assertEqual(info["candidate_top1_correct"].item(), expected)

    def test_loss_breakdown_reconstructs_objective(self):
        from test_tcam_model_design import SourceObjectiveTests
        for cross_source in (True, False):
            batch = SourceObjectiveTests().make_batch()
            if not cross_source:
                batch[4].zero_()
                batch[7].zero_()
            objective = SourceRetrievalObjective(queue_size=0)
            loss, stats = objective(*batch)
            expected = (stats["joint_cross_loss"] + .25 * stats["joint_within_loss"]
                        + .5 * (stats["view_cross_loss"] + .25 * stats["view_within_loss"]))
            torch.testing.assert_close(loss.detach(), expected)
            for key in ("joint_candidate_r1", "view_candidate_r1"):
                self.assertTrue(0 <= float(stats[key]) <= 1)

    def test_no_valid_negatives_does_not_report_false_accuracy(self):
        from test_tcam_model_design import SourceObjectiveTests
        batch = SourceObjectiveTests().make_batch()
        batch[7] = torch.tensor([0, 0, 1, 1])
        loss, stats = SourceRetrievalObjective(queue_size=0)(*batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(stats["valid_fraction"]), 0)
        self.assertNotIn("joint_candidate_r1", stats)
        self.assertNotIn("view_candidate_r1", stats)

    def test_disabled_writer_needs_no_tensorboard_and_creates_no_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "unused"
            with mock.patch("engine.tensorboard_logging.require_tensorboard", side_effect=AssertionError):
                self.assertIsNone(create_summary_writer(output, enabled=False))
            self.assertFalse(output.exists())

    def test_old_checkpoint_accepts_new_logging_options(self):
        config = vars(parse_args([]))
        config.update(index_sha256="index", train_hotels_sha256="classes")
        saved = {k: v for k, v in config.items() if not k.startswith("tensorboard")}
        config.update(tensorboard=False, tensorboard_dir="a/new/log/path", tensorboard_flush_secs=5)
        validate_checkpoint({"config": saved}, config, resume=True)
        self.assertFalse(parse_args(["--no-tensorboard"]).tensorboard)


@unittest.skipUnless(HAS_TENSORBOARD, "Install requirements-tcam.txt to validate actual event files")
class TensorboardEventTests(unittest.TestCase):
    def events(self, directory):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        return EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()

    def test_validation_metrics_confidence_intervals_and_nested_gains(self):
        report = {"num_queries": 2, "num_gallery_images": 10, "num_gallery_hotels": 4,
                  "num_queries_with_gallery_match": 2,
                  "hotel": {"max": {"hybrid": {"recall@1": .5, "recall@5": 1.0}}},
                  "image": {"joint": {"recall@1": .25}},
                  "hotel_bootstrap": {"metrics": {"hotel/max/hybrid/recall@1": {
                      "estimate": .5, "lower": .25, "upper": .75}}},
                  "query_view_counts": [2, 4], "per_query": {"labels": [100, 200], "hits": {}}}
        reports = {"multi": report, "single_paired": copy.deepcopy(report),
                   "paired_gains_over_one_view": {"2": {"metrics": {
                       "hotel/max/hybrid/recall@1": {"estimate": .1, "lower": -.1, "upper": .2}}}},
                   "protocol": {"split": "val", "gallery_ids_sha256": "fixed-gallery"}}
        with tempfile.TemporaryDirectory() as directory:
            writer = create_summary_writer(directory)
            log_run_configuration(writer, {"architecture": "test"})
            log_evaluation(writer, reports, step=12, split="val")
            log_scalar_tree(writer, "filter", {"finite": 1., "nan": float("nan"), "rows": [1, 2]}, 12)
            writer.close()
            events = self.events(directory)
            scalars = events.Tags()["scalars"]
            self.assertEqual(events.Scalars("val/selection/hotel_recall@1")[0].step, 12)
            self.assertEqual(events.Scalars("val/multi/hotel/max/hybrid/recall@1")[0].value, .5)
            self.assertEqual(events.Scalars("val/multi/hotel_macro_ci95/hotel/max/hybrid/recall@1/lower")[0].value, .25)
            self.assertAlmostEqual(events.Scalars("val/paired_gain/2_vs_1/hotel/max/hybrid/recall@1/estimate")[0].value, .1)
            self.assertEqual(events.Scalars("val/multi/population/mean_query_views")[0].value, 3)
            self.assertFalse(any("per_query" in tag or "labels" in tag for tag in scalars))
            self.assertNotIn("filter/nan", scalars)
            self.assertNotIn("filter/rows", scalars)

    def test_training_events_resume_step_purge_and_coverage(self):
        from test_tcam_model_design import tiny_model
        torch.manual_seed(4)
        torch.set_num_threads(2)
        args = parse_args(["--steps-per-epoch", "2", "--epochs", "2", "--warmup-steps", "1"])
        def trainer(directory, writer):
            model = tiny_model()
            optimizer = build_optimizer(model, args)
            return TcamTrainer(model, SourceRetrievalObjective(queue_size=8, queue_warmup=0),
                                optimizer, "cpu", logging.getLogger("test"), directory,
                                scheduler=build_scheduler(optimizer, args), freeze_epochs=1,
                                grad_clip_norm=5, log_interval=3, num_training_hotels=2,
                                summary_writer=writer, checkpoint_metadata={"config": {}})
        batch = {"query_images": torch.randn(2, 2, 3, 16, 16), "query_mask": torch.ones(2, 2, dtype=torch.bool),
                 "query_label": torch.tensor([0, 1]), "gallery_images": torch.randn(2, 2, 3, 16, 16),
                 "gallery_mask": torch.ones(2, 2, dtype=torch.bool), "gallery_labels": torch.tensor([[0, 0], [1, 1]]),
                 "query_sources": torch.tensor([[0, 0], [1, 1]]), "gallery_sources": torch.tensor([[1, 0], [0, 1]]),
                 "query_ids": torch.tensor([[10, 11], [12, 13]]), "gallery_ids": torch.tensor([[20, 21], [22, 23]])}
        with tempfile.TemporaryDirectory() as directory:
            event_dir = Path(directory) / "tensorboard"
            writer = create_summary_writer(event_dir)
            first = trainer(directory, writer)
            first.train_epoch([batch, batch], 1)
            first.record_validation(.25, 1.5)
            path = Path(directory) / "last.pth"
            first.save_checkpoint(path, 1, .25)
            # Simulate a crash after writing a later step but before checkpointing.
            writer.add_scalar("train/loss/total", 999, 3)
            writer.close()
            payload = torch.load(path, weights_only=False)
            resumed = trainer(directory, None)
            resumed.model.load_state_dict(payload["model"])
            self.assertEqual(resumed.restore_training_state(payload), (2, .25))
            self.assertEqual(resumed.global_step, 2)
            self.assertEqual(resumed.images_seen, 16)
            self.assertEqual(int(resumed.hotel_seen.sum()), 2)
            resumed.summary_writer = create_summary_writer(event_dir, purge_step=resumed.global_step + 1)
            resumed.train_epoch([batch, batch], 2)
            resumed.record_validation(.2, 1.)
            resumed.summary_writer.close()
            events = self.events(event_dir)
            losses = events.Scalars("train/loss/total")
            self.assertEqual([item.step for item in losses], [2, 3, 4])
            self.assertTrue(all(math.isfinite(item.value) and item.value != 999 for item in losses))
            self.assertEqual(events.Scalars("progress/images_seen")[-1].value, 32)
            self.assertEqual(events.Scalars("progress/hotel_coverage_fraction")[-1].value, 1.)
            self.assertEqual(events.Scalars("optimizer/backbone_frozen")[-1].value, 0.)
            self.assertEqual(events.Scalars("val/selection/best_hotel_recall@1")[-1].value, .25)
            for tag in ("train/loss/joint_cross", "train/loss/view_within",
                        "train_candidates/joint/recall@1", "train/mining/joint_positive_cosine",
                        "optimizer/lr_head", "optimizer/grad_norm_before_clip",
                        "train/data/app_image_fraction", "train/performance/images_per_second"):
                self.assertIn(tag, events.Tags()["scalars"])
            legacy = dict(payload)
            legacy.pop("global_step")
            legacy.pop("logging_state")
            old_resume = trainer(directory, None)
            old_resume.restore_training_state(legacy)
            self.assertEqual(old_resume.global_step, 2)
            self.assertEqual(old_resume.coverage_start_step, 2)


if __name__ == "__main__":
    unittest.main()
