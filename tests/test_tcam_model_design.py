import copy
import json
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from datasets.tcam_retrieval import ImageReader, TcamQueryDataset, TcamGalleryDataset, TcamRetrievalDataset
from engine.retrieval_evaluator import RetrievalEvaluator
from engine.retrieval_reports import hotel_bootstrap, paired_bootstrap
from engine.tcam_trainer import TcamTrainer
from loss.source_retrieval import NegativeMemory, SourceRetrievalObjective, collection_source_mean
from model.set_retrieval import SetRetrievalModel
from tcam_main import parse_args, validate_checkpoint, build_optimizer, build_scheduler, make_model


class TinyBackbone(nn.Module):
    num_features = 16
    num_prefix_tokens = 5

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 16, 4, 4)
        self.patch_embed.grid_size = (4, 4)
        self.calls = 0

    def forward_features(self, x):
        self.calls += 1
        self.last_batch = len(x)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        return torch.cat((patches.mean(1, keepdim=True).expand(-1, 5, -1), patches), 1)

    def forward_head(self, x, pre_logits=False):
        return x[:, 0]


def tiny_model(fusion="attention"):
    return SetRetrievalModel(embedding_dim=16, fusion_heads=4, fusion_depth=1,
                             fusion=fusion, backbone=TinyBackbone(), pretrained=False)


class SetModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        torch.set_num_threads(2)

    def test_order_padding_and_singleton_invariance(self):
        model = tiny_model().eval()
        images = torch.randn(2, 4, 3, 16, 16)
        mask = torch.tensor([[1, 0, 1, 1], [0, 1, 0, 0]], dtype=torch.bool)
        original = model.forward_embeddings(images, mask)
        self.assertEqual(model.backbone.calls, 1)
        self.assertEqual(model.backbone.last_batch, 4)
        permutation = torch.tensor([3, 0, 2, 1])
        shuffled = model.forward_embeddings(images[:, permutation], mask[:, permutation])
        torch.testing.assert_close(original["mv_collection"]["embeddings"],
                                   shuffled["mv_collection"]["embeddings"], atol=2e-6, rtol=2e-6)
        images[~mask] = float("nan")
        padded = model.forward_embeddings(images, mask)
        torch.testing.assert_close(original["mv_collection"]["embeddings"], padded["mv_collection"]["embeddings"])
        singles = original["single"]["embeddings"].reshape(2, 4, -1)
        self.assertTrue((singles[~mask] == 0).all())
        torch.testing.assert_close(original["mv_collection"]["embeddings"][1], singles[1, 1])
        gallery = model.forward_embeddings(images[1, 1][None, None], return_collection=False)
        torch.testing.assert_close(gallery["single"]["embeddings"][0], singles[1, 1])

    def test_mean_is_normalized_descriptor_mean_and_gallery_skips_fusion(self):
        model = tiny_model("mean").eval()
        result = model(torch.randn(2, 3, 3, 16, 16))
        expected = F.normalize(result["single"]["embeddings"].reshape(2, 3, -1).mean(1), dim=-1)
        torch.testing.assert_close(result["mv_collection"]["embeddings"], expected)
        self.assertNotIn("mv_collection", model(torch.randn(1, 1, 3, 16, 16), return_collection=False))

    def test_freeze_unfreeze_and_fusion_gradients(self):
        model = tiny_model()
        model.freeze_backbone(True)
        model.train()
        self.assertFalse(model.backbone.training)
        model(torch.randn(2, 3, 3, 16, 16))["mv_collection"]["embeddings"][:, 0].sum().backward()
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        self.assertTrue(model.fusion_projection[-1].weight.grad.abs().sum() > 0)
        model.freeze_backbone(False)
        model.zero_grad()
        model(torch.randn(2, 3, 3, 16, 16))["mv_collection"]["embeddings"][:, 0].sum().backward()
        self.assertTrue(model.backbone.patch_embed.weight.grad.abs().sum() > 0)

    def test_invalid_masks(self):
        model = tiny_model()
        with self.assertRaisesRegex(ValueError, "valid view"):
            model(torch.randn(1, 2, 3, 16, 16), torch.zeros(1, 2, dtype=torch.bool))


class SourceObjectiveTests(unittest.TestCase):
    def make_batch(self):
        q = torch.eye(2, requires_grad=True)
        g = torch.tensor([[1., 0], [.6, .8], [0, 1.], [.8, .6]], requires_grad=True)
        return [q, q[:, None], torch.tensor([0, 1]), torch.ones(2, 1, dtype=torch.bool),
                torch.tensor([[0], [1]]), g, torch.tensor([0, 0, 1, 1]),
                torch.tensor([0, 1, 1, 0]), torch.tensor([10, 11, 12, 13]), torch.tensor([[20], [21]])]

    def test_cross_source_positives_and_destination_negatives(self):
        batch = self.make_batch()
        objective = SourceRetrievalObjective(queue_size=0, temperature=1, view_weight=0)
        loss, stats = objective(*batch)
        torch.testing.assert_close(loss, F.softplus(torch.tensor(-0.6)))
        self.assertEqual(float(stats["cross_selected_fraction"]), 1)
        loss.backward()
        self.assertTrue(torch.isfinite(batch[5].grad).all())
        # No attraction to the more similar same-source positive.
        self.assertGreater(batch[5].grad[1].abs().sum().item(), 0)

    def test_same_hotel_memory_is_never_a_negative_or_positive(self):
        batch = self.make_batch()
        objective = SourceRetrievalObjective(queue_size=8, queue_warmup=0, view_weight=0)
        objective.eval()
        baseline, _ = objective(*batch)
        # App image of hotel 0 cannot be a website positive for its own query.
        # It is a legitimate app negative for hotel 1, but duplicates an existing vector.
        objective.memory.enqueue(torch.tensor([[1., 0]]), torch.tensor([0]),
                                  torch.tensor([0]), torch.tensor([99]), 0)
        actual, _ = objective(*batch)
        torch.testing.assert_close(actual, baseline)

    def test_query_asset_exclusion_and_missing_cross_positive(self):
        batch = self.make_batch()
        batch[9][0, 0] = 11  # Exclude the only cross-source positive for query 0.
        objective = SourceRetrievalObjective(queue_size=0, within_weight=0.25)
        loss, stats = objective(*batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(stats["cross_available_fraction"]), 0.5)

    def test_collection_reduction_does_not_weight_four_views_four_times(self):
        losses = torch.tensor([2., 2., 2., 2., 8.], requires_grad=True)
        result = collection_source_mean(losses, torch.ones(5, dtype=torch.bool),
                                         torch.tensor([0, 0, 0, 0, 1]), torch.tensor([0, 1]), 2)
        self.assertEqual(float(result), 5)
        result.backward()
        torch.testing.assert_close(losses.grad, torch.tensor([.125, .125, .125, .125, .5]))

    def test_queue_capacity_age_and_state(self):
        memory = NegativeMemory(3, 2)
        for step in range(3):
            memory.enqueue(torch.ones(2, 4) * step, torch.tensor([step, step]),
                           torch.tensor([0, 1]), torch.tensor([step * 2, step * 2 + 1]), step)
        self.assertEqual(memory.get(3, "cpu")[3].tolist(), [3, 4, 5])
        restored = NegativeMemory(3, 2)
        restored.load_state_dict(memory.state_dict())
        torch.testing.assert_close(restored.get(3, "cpu")[0], memory.get(3, "cpu")[0])
        self.assertIsNone(restored.get(5, "cpu"))

    def test_enqueue_does_not_break_backward_and_resume_restores_step(self):
        objective = SourceRetrievalObjective(queue_size=4, queue_warmup=0)
        for _ in range(3):
            loss, _ = objective(*self.make_batch())
            loss.backward()
        state = copy.deepcopy(objective.state_dict())
        restored = SourceRetrievalObjective(queue_size=4, queue_warmup=0)
        restored.load_state_dict(state)
        self.assertEqual(restored.step, 3)
        objective.eval()
        restored.eval()
        torch.testing.assert_close(objective(*self.make_batch())[0], restored(*self.make_batch())[0])


class ReportingTests(unittest.TestCase):
    def test_per_query_hits_match_aggregate_and_macro_bootstrap(self):
        evaluator = RetrievalEvaluator(device="cpu")
        query = torch.tensor([[1., 0], [1, 0], [0, 1.]])
        labels = torch.tensor([10, 10, 20])
        report = evaluator.evaluate_embeddings(query, query[:, None], labels, torch.eye(2), torch.tensor([10, 20]),
                                                ks=(1,), hotel_top_m=(1,), return_per_query=True)
        boot = hotel_bootstrap(report["per_query"], 20)
        self.assertEqual(boot["num_hotels"], 2)
        self.assertEqual(boot["metrics"]["hotel/max/hybrid/recall@1"]["lower"], 1)
        pair = paired_bootstrap(report["per_query"], report["per_query"], 20)
        self.assertEqual(pair["metrics"]["hotel/max/hybrid/recall@1"]["upper"], 0)

    def test_bootstrap_resamples_hotels_not_photos(self):
        report = {"labels": [1, 1, 1, 2], "hits": {"recall": [1, 1, 1, 0]}}
        self.assertEqual(hotel_bootstrap(report, 50)["metrics"]["recall"]["estimate"], .5)
        with self.assertRaisesRegex(ValueError, "identical ordered"):
            paired_bootstrap(report, {"labels": [2], "hits": {"recall": [1]}})


class DataDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_tcam_pipeline import TcamPipelineTests
        cls.fixture = TcamPipelineTests
        cls.fixture.setUpClass()

    @classmethod
    def tearDownClass(cls):
        cls.fixture.tearDownClass()

    def test_robust_augmentation_reproducible(self):
        index = self.fixture.index
        reader = ImageReader(32, augmentation="robust")
        a = reader(index.path(0), np.random.default_rng(9))
        b = reader(index.path(0), np.random.default_rng(9))
        torch.testing.assert_close(a, b)
        self.assertEqual(a.dtype, torch.uint8)

    def test_nested_queries_share_exact_population_and_prefixes(self):
        index = self.fixture.index
        datasets = [TcamQueryDataset(index, max_views=2, mode="nested", nested_views=n) for n in (1, 2)]
        self.assertEqual(datasets[0].labels, datasets[1].labels)
        self.assertGreater(len(datasets[0]), 0)
        for one, two in zip(datasets[0].queries, datasets[1].queries):
            np.testing.assert_array_equal(one, two[:1])

    def test_singleton_dropout_and_distractor_selection(self):
        index = self.fixture.index
        dataset = TcamRetrievalDataset(index, single_view_probability=1, view_dropout=.5)
        hotels = [h for h in index.train_hotels if index.counts[h, 0] > 0]
        q, g = dataset.sample_indices((hotels[0], 0, 7))
        self.assertEqual(len(q), 1)
        self.assertEqual(len(set(q) & set(g)), 0)
        a = TcamGalleryDataset(index, include_train_distractors=True, distractor_hotels=2,
                               distractor_images_per_hotel=1, seed=8)
        b = TcamGalleryDataset(index, include_train_distractors=True, distractor_hotels=2,
                               distractor_images_per_hotel=1, seed=8)
        np.testing.assert_array_equal(a.rows, b.rows)
        record_hotels = index.records["hotel"][a.rows]
        self.assertFalse((index.splits[record_hotels] == 2).any())
        self.assertEqual(int((index.splits[record_hotels] == 0).sum()), 2)


class RunnerTests(unittest.TestCase):
    def test_legacy_architecture_runs_source_aware_backward(self):
        args = parse_args(["--model", "legacy", "--architecture", "vit_tiny_patch16_224",
                           "--freeze-epochs", "0", "--image-size", "32", "--no-pretrained"])
        model = make_model(args)
        images = torch.randn(2, 2, 3, 32, 32)
        mask = torch.ones(2, 2, dtype=torch.bool)
        query = model(images, view_mask=mask, return_embeddings=True, return_logits=False)
        gallery = model(images.flatten(0, 1)[:, None], return_embeddings=True,
                         return_logits=False, return_collection=False)
        objective = SourceRetrievalObjective(queue_size=0)
        loss, _ = objective(query["mv_collection"]["embeddings"],
                             query["single"]["embeddings"].reshape(2, 2, -1), torch.tensor([0, 1]), mask,
                             torch.tensor([[0, 0], [1, 1]]), gallery["single"]["embeddings"],
                             torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]),
                             torch.arange(4), torch.arange(10, 14).reshape(2, 2))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(model.img_embed_matrix.grad.abs().sum() > 0)

    def test_all_experiment_recipes_parse(self):
        recipes = sorted((Path(__file__).resolve().parents[1] / "configs" / "tcam").glob("*.json"))
        self.assertEqual(len(recipes), 8)
        for recipe in recipes:
            with self.subTest(recipe=recipe.name):
                args = parse_args(["--config", str(recipe)])
                self.assertEqual(args.steps_per_epoch * args.hotels_per_batch * args.epochs, 960000)

    def test_config_overrides_and_test_selection_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps({"epochs": 2, "source_aware": False}))
            args = parse_args(["--config", str(config), "--epochs", "3", "--source-aware"])
            self.assertEqual(args.epochs, 3)
            self.assertTrue(args.source_aware)
        with self.assertRaises(SystemExit):
            parse_args(["--split", "test"])

    def test_resume_rejects_changed_source_recipe(self):
        config = vars(parse_args([]))
        config.update(index_sha256="index", train_hotels_sha256="classes")
        payload = {"config": config.copy()}
        config["app_fraction"] = .75
        with self.assertRaisesRegex(ValueError, "app_fraction"):
            validate_checkpoint(payload, config, resume=True)
        validate_checkpoint(payload, config, resume=False)

    def test_training_resume_preserves_model_optimizer_memory_and_rng(self):
        args = parse_args(["--steps-per-epoch", "2", "--epochs", "2", "--warmup-steps", "1"])
        def create(directory):
            model = tiny_model()
            objective = SourceRetrievalObjective(queue_size=8, queue_warmup=0)
            optimizer = build_optimizer(model, args)
            return TcamTrainer(model, objective, optimizer, "cpu", logging.getLogger("test"), directory,
                                scheduler=build_scheduler(optimizer, args), checkpoint_metadata={"config": {}},
                                freeze_epochs=0)
        batch = {"query_images": torch.randn(2, 2, 3, 16, 16), "query_mask": torch.ones(2, 2, dtype=torch.bool),
                 "query_label": torch.tensor([0, 1]), "gallery_images": torch.randn(2, 2, 3, 16, 16),
                 "gallery_mask": torch.ones(2, 2, dtype=torch.bool), "gallery_labels": torch.tensor([[0, 0], [1, 1]]),
                 "query_sources": torch.tensor([[0, 0], [1, 1]]), "gallery_sources": torch.tensor([[1, 0], [0, 1]]),
                 "query_ids": torch.tensor([[10, 11], [12, 13]]), "gallery_ids": torch.tensor([[20, 21], [22, 23]])}
        with tempfile.TemporaryDirectory() as directory:
            trainer = create(directory)
            trainer.train_epoch([batch, batch], 1)
            path = Path(directory) / "last.pth"
            trainer.save_checkpoint(path, 1, .5)
            payload = torch.load(path, weights_only=False)
            trainer.train_epoch([batch, batch], 2)
            expected = copy.deepcopy(trainer.model.state_dict())
            resumed = create(directory)
            resumed.model.load_state_dict(payload["model"])
            start, score = resumed.restore_training_state(payload)
            self.assertEqual((start, score), (2, .5))
            resumed.train_epoch([batch, batch], 2)
            for name, value in expected.items():
                torch.testing.assert_close(resumed.model.state_dict()[name], value, rtol=0, atol=0)
            self.assertEqual(resumed.criterion.step, trainer.criterion.step)


if __name__ == "__main__":
    unittest.main()
