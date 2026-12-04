import csv
import gzip
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from datasets.tcam_index import APP, WEB, TRAIN, scan_inventory, build_index, tcam_relative_path
from datasets.tcam_retrieval import (
    TcamIndex, TcamRetrievalDataset, SourceBalancedBatchSampler, TcamQueryDataset,
    TcamGalleryDataset, ImageReader, tcam_collate, DevicePrefetcher, loader_options,
)
from scripts.export_tcam_metadata import sql_rows, FIELDS


class TcamPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.images = cls.root / "images"
        cls.images.mkdir()
        metadata = []
        cls.reserved_id = 9000
        def add(asset, hotel, method, room="101", time="2020-01-01T12:00:00", trash=0, url=None):
            path = cls.images / tcam_relative_path(asset, hotel)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (80, 64), ((asset * 7) % 256, 100, 160)).save(path)
            if asset == 1600:
                path.rename(path.with_suffix(".JPG"))
            url_hash = hashlib.blake2b((url or str(asset)).encode(), digest_size=16).hexdigest()
            metadata.append([asset, hotel, method, room, time, trash, 1, url_hash])
        for hotel in range(1, 17):
            for offset in range(6):
                method = 1 if offset < 3 else 30
                if hotel == 15:
                    method = 1
                if hotel == 16:
                    method = 30
                add(hotel * 100 + offset, hotel, method)
        add(7000, 1, 29)  # Unknown bulk must not be relabeled as an app photo.
        add(7001, 1, 1, trash=1)
        add(7002, 1, 1, room="")  # Missing rooms are singleton sessions.
        add(7003, 1, 1, time="2020-01-01T18:00:00")
        add(7004, 1, 30, url="collision")
        add(7005, 2, 30, url="collision")
        add(cls.reserved_id, 1, 1)
        cls.metadata = cls.root / "metadata.csv.gz"
        with gzip.open(cls.metadata, "wt", newline="") as f:
            w = csv.writer(f); w.writerow(FIELDS); w.writerows(metadata)
        oh = cls.root / "openhotels.csv.gz"
        cls.oh_root = cls.root / "openhotels"
        cls.oh_root.mkdir()
        for asset in (100, 9500):
            Image.new("RGB", (64, 80), (20, 30, 40)).save(cls.oh_root / f"{asset}.jpg")
        with gzip.open(oh, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "hotel_id", "subset", "relative_path", "room", "timestamp"])
            w.writerow([cls.reserved_id, 1, "test_room", "unused.jpg", "101", "2020-01-01T12:00:00"])
            w.writerow([100, 1, "gallery", "100.jpg", "101", "2020-01-01T12:00:00"])
            w.writerow([9500, 3, "gallery", "9500.jpg", "101", "2020-01-01T12:00:00"])
        cls.directory = cls.root / "index"
        scan_inventory(cls.images, cls.directory, workers=2)
        build_index(cls.directory, cls.metadata, cls.images, oh, cls.oh_root,
                    val_hotels=2, test_hotels=3, seed=19)
        cls.index = TcamIndex(cls.directory)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_identity_exclusions_and_disjoint_hotels(self):
        ids = set(self.index.records["id"].tolist())
        self.assertTrue(ids.isdisjoint({7000, 7001, 7004, 7005, self.reserved_id}))
        self.assertIn(7002, ids)
        self.assertIn(9500, ids)
        self.assertEqual(int((self.index.records["id"] == 100).sum()), 1)
        for asset in (100, 9500):
            row = int(np.flatnonzero(self.index.records["id"] == asset)[0])
            self.assertEqual(self.index.path(row), self.oh_root / f"{asset}.jpg")
        self.assertEqual(np.bincount(self.index.splits).tolist(), [11, 2, 3])
        cohorts = [set(self.index.hotels[self.index.splits == s]) for s in range(3)]
        for a in range(3):
            for b in range(a + 1, 3):
                self.assertFalse(cohorts[a] & cohorts[b])
        records = self.index.records
        for asset in (7002, 7003):
            group = records["group"][np.flatnonzero(records["id"] == asset)[0]]
            self.assertEqual(int((records["group"] == group).sum()), 1)

    def test_balanced_sampling_and_positive_integrity(self):
        ds = TcamRetrievalDataset(self.index, image_size=32)
        sampler = SourceBalancedBatchSampler(self.index, 4, 40, seed=3)
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))
        for requests in first:
            self.assertEqual(len({r[0] for r in requests}), 4)
            self.assertEqual(sum(r[1] == APP for r in requests), 2)
            for request in requests:
                query, gallery = ds.sample_indices(request)
                self.assertFalse(set(query) & set(gallery))
                self.assertTrue((self.index.records["hotel"][query] == request[0]).all())
                self.assertTrue((self.index.records["hotel"][gallery] == request[0]).all())
                if self.index.counts[request[0], 1 - request[1]]:
                    self.assertEqual(self.index.records["source"][gallery[0]], 1 - request[1])
                if request[1] == APP:
                    self.assertEqual(len(np.unique(self.index.records["group"][query])), 1)
        # Both single-domain hotel types can form legitimate episodes.
        for hotel_id, source in [(15, APP), (16, WEB)]:
            h = int(np.flatnonzero(self.index.hotels == hotel_id)[0])
            self.assertEqual(self.index.splits[h], TRAIN)
            ds.sample_indices((h, source, 1))

    def test_worker_count_does_not_change_samples_or_augmentation(self):
        ds = TcamRetrievalDataset(self.index, image_size=32)
        sampler = SourceBalancedBatchSampler(self.index, 4, 2, seed=9)
        cpu = DataLoader(ds, batch_sampler=sampler, collate_fn=tcam_collate, num_workers=0)
        workers = DataLoader(ds, batch_sampler=sampler, collate_fn=tcam_collate,
                             multiprocessing_context="spawn", **loader_options(2, pin_memory=False))
        for a, b in zip(cpu, workers):
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]), key)
            self.assertEqual(a["query_images"].dtype, torch.uint8)
        del workers

    def test_heldout_paired_protocol_and_gallery(self):
        multi = TcamQueryDataset(self.index, "val", image_size=32)
        single = TcamQueryDataset(self.index, "val", mode="single-paired", image_size=32)
        gallery = TcamGalleryDataset(self.index, "val", image_size=32)
        self.assertEqual(len(multi), 2)
        self.assertEqual(np.concatenate(multi.queries).tolist(), np.concatenate(single.queries).tolist())
        query_ids = set(np.concatenate(multi.queries).tolist())
        self.assertFalse(query_ids & set(gallery.rows.tolist()))
        self.assertTrue((self.index.records["source"][gallery.rows] == WEB).all())
        query = multi[0]
        self.assertEqual(query["query_images"].shape[1:], (3, 32, 32))

    def test_model_ready_normalization_and_trainer_contract(self):
        ds = TcamRetrievalDataset(self.index, image_size=32)
        sampler = SourceBalancedBatchSampler(self.index, 4, 1, seed=4)
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=tcam_collate, num_workers=0)
        raw = next(iter(loader))
        ready = next(iter(DevicePrefetcher(loader, "cpu")))
        expected = raw["query_images"].float().div(255)
        expected = (expected - torch.tensor([.485, .456, .406])[None, None, :, None, None]) / torch.tensor([.229, .224, .225])[None, None, :, None, None]
        torch.testing.assert_close(ready["query_images"], expected)
        scaled = next(iter(DevicePrefetcher(loader, "cpu", mean=(0, 0, 0), std=(1, 1, 1))))
        torch.testing.assert_close(scaled["query_images"], raw["query_images"].float().div(255))
        self.assertTrue(torch.isfinite(ready["gallery_images"]).all())
        labels = ready["gallery_labels"][ready["gallery_mask"]]
        self.assertGreaterEqual(int(labels.min()), 0)
        self.assertLess(int(labels.max()), ds.num_classes)

    def test_sql_parser_handles_escaped_values_without_evaluation(self):
        values = r"(1,'a,()b','it\'s',NULL),(2,'back\\slash','double''quote',0);"
        self.assertEqual(list(sql_rows(values)), [["1", "a,()b", "it's", ""], ["2", "back\\slash", "double'quote", "0"]])

    def test_verified_aliases_and_image_exclusions_precede_splitting(self):
        directory = self.root / "alias-index"
        directory.mkdir()
        for name in ("inventory.npy", "inventory.json"):
            shutil.copyfile(self.directory / name, directory / name)
        aliases = self.root / "aliases.json"
        aliases.write_text(json.dumps({"aliases": {"16": 15}}))
        excluded = self.root / "excluded.json"
        excluded.write_text(json.dumps({"excluded_image_ids": [101]}))
        build_index(directory, self.metadata, self.images, self.root / "openhotels.csv.gz",
                    self.oh_root, val_hotels=1, test_hotels=1,
                    hotel_aliases_path=aliases, exclude_images_path=excluded)
        index = TcamIndex(directory)
        self.assertNotIn(16, index.hotels)
        self.assertNotIn(101, index.records["id"])
        row = int(np.flatnonzero(index.records["id"] == 1600)[0])
        self.assertEqual(int(index.hotels[index.records["hotel"][row]]), 15)
        self.assertEqual(index.path(row).suffix, ".JPG")
        self.assertTrue(index.path(row).is_file())

    def test_conflicting_hotel_corrections_are_quarantined(self):
        directory = self.root / "conflict-index"
        directory.mkdir()
        for name in ("inventory.npy", "inventory.json"):
            shutil.copyfile(self.directory / name, directory / name)
        aliases = self.root / "conflicting-aliases.json"
        aliases.write_text(json.dumps({"aliases": {"1": 2}}))
        identity = self.root / "conflicting-openhotels.csv.gz"
        with gzip.open(identity, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "hotel_id", "subset", "relative_path", "room", "timestamp"])
            w.writerow([9000, 3, "test_room", "unused.jpg", "101", "2020-01-01T12:00:00"])
        build_index(directory, self.metadata, self.images, identity, self.oh_root,
                    val_hotels=1, test_hotels=1, hotel_aliases_path=aliases)
        index = TcamIndex(directory)
        self.assertFalse(set(index.hotels.tolist()) & {1, 2, 3})
        self.assertEqual(index.manifest["report"]["quarantined_hotel_ids"], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
