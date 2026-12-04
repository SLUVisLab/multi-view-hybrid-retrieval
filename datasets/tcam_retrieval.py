"""Memory-mapped, source-balanced multi-image retrieval loading.

CPU workers decode/resize to uint8; DevicePrefetcher transfers and normalizes.
No directory scans, per-worker metadata dictionaries, or model assumptions.
"""
from __future__ import annotations

import json
import io
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .tcam_index import APP, WEB, TRAIN, SPLITS, tcam_relative_path


class TcamIndex:
    TABLES = ("records", "hotels", "bounds", "splits", "counts", "app_groups",
              "app_group_offsets", "openhotels_paths")

    def __init__(self, directory):
        self.directory = str(Path(directory).resolve())
        self._open()

    def _open(self):
        root = Path(self.directory)
        self.manifest = json.loads((root / "manifest.json").read_text())
        if self.manifest["version"] != 1:
            raise ValueError("Unsupported TraffickCam index version")
        for name in self.TABLES:
            setattr(self, name, np.load(root / f"{name}.npy", mmap_mode="r"))
        self.image_root = Path(self.manifest["image_root"])
        self.openhotels_root = Path(self.manifest["openhotels_root"]) if self.manifest["openhotels_root"] else None
        self.train_hotels = np.flatnonzero((self.splits == TRAIN) & (self.counts.sum(1) >= 2))
        self.train_labels = np.full(len(self.hotels), -1, dtype=np.int64)
        self.train_labels[self.train_hotels] = np.arange(len(self.train_hotels))

    def __getstate__(self):
        # Spawn workers reopen mmap files instead of serializing the corpus.
        return {"directory": self.directory}

    def __setstate__(self, state):
        self.directory = state["directory"]
        self._open()

    def path(self, row_index):
        row = self.records[row_index]
        if row["storage"] == 0:
            return self.image_root / tcam_relative_path(int(row["id"]), int(row["path_hotel"]), row["extension"].decode())
        return self.openhotels_root / self.openhotels_paths[int(row["oh_path"])].decode()

    def source_rows(self, hotel, source):
        lo, hi = self.bounds[hotel, source:source + 2]
        return np.arange(lo, hi, dtype=np.int64)


class SourceBalancedBatchSampler(Sampler):
    """Distinct hotels per batch; explicit query-domain and paired-hotel quotas.

Sampling is with replacement across batches. An epoch is a configured number
of episodes, not a promise to visit every image/hotel exactly once. Half of
episodes by default use dual-source hotels, encouraging cross-domain learning;
the remaining episodes retain access to every eligible training hotel.
"""
    def __init__(self, index, hotels_per_batch=48, steps_per_epoch=0,
                 app_fraction=0.5, paired_fraction=0.5, seed=0, rank=0, world_size=1):
        self.index = index
        self.batch_size = hotels_per_batch
        self.seed, self.epoch = seed, 0
        self.rank, self.world_size = rank, world_size
        self.app_fraction, self.paired_fraction = app_fraction, paired_fraction
        if not 0 < app_fraction < 1 or not 0 <= paired_fraction <= 1:
            raise ValueError("app_fraction must be in (0,1), paired_fraction in [0,1]")
        if hotels_per_batch < 2 or not 0 <= rank < world_size:
            raise ValueError("Invalid batch size or distributed rank")
        train = index.train_hotels
        self.pools = [train[index.counts[train, s] > 0] for s in (APP, WEB)]
        self.paired = train[(index.counts[train, APP] > 0) & (index.counts[train, WEB] > 0)]
        if any(len(p) < math.ceil(hotels_per_batch * world_size * f)
               for p, f in zip(self.pools, (app_fraction, 1 - app_fraction))):
            raise ValueError("Too few distinct hotels for requested source quotas")
        if len(train) < hotels_per_batch * world_size or (paired_fraction > 0 and not len(self.paired)):
            raise ValueError("Insufficient eligible training hotels")
        paired_required = 2 * math.ceil(hotels_per_batch * paired_fraction / 2) * world_size
        if len(self.paired) < paired_required:
            raise ValueError("Too few paired hotels for the requested batch quota")
        self.steps = steps_per_epoch or math.ceil(len(train) / (hotels_per_batch * world_size))
        if self.steps <= 0:
            raise ValueError("steps_per_epoch must be positive")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))

        def draw(pool, used):
            for _ in range(32):
                hotel = int(pool[rng.integers(len(pool))])
                if hotel not in used:
                    used.add(hotel)
                    return hotel
            remaining = np.setdiff1d(pool, np.fromiter(used, dtype=np.int64), assume_unique=True)
            if not len(remaining):
                raise ValueError("Cannot satisfy source quotas with distinct hotels; reduce batch or paired_fraction")
            hotel = int(rng.choice(remaining))
            used.add(hotel)
            return hotel

        for _ in range(self.steps):
            used, requests = set(), []
            for replica in range(self.world_size):
                target = self.batch_size * self.app_fraction
                n_app = int(target) + int(rng.random() < target % 1)
                domains = [APP] * n_app + [WEB] * (self.batch_size - n_app)
                # Reserve paired requests before the unrestricted draws.
                paired_counts = {s: int(round(domains.count(s) * self.paired_fraction)) for s in (APP, WEB)}
                batch = []
                for paired in (True, False):
                    for source in sorted((APP, WEB), key=lambda s: len(self.pools[s])):
                        count = paired_counts[source] if paired else domains.count(source) - paired_counts[source]
                        for _ in range(count):
                            hotel = draw(self.paired if paired else self.pools[source], used)
                            batch.append((hotel, source, int(rng.integers(0, 2**63 - 1))))
                rng.shuffle(batch)
                requests.append(batch)
            yield requests[self.rank]


class ImageReader:
    def __init__(self, image_size=224, train=True, decoder="pil-draft", augmentation="basic"):
        if image_size < 1 or decoder not in {"pil", "pil-draft"}:
            raise ValueError("Invalid image size or decoder")
        self.image_size, self.train, self.decoder = image_size, train, decoder
        if augmentation not in {"basic", "robust"}:
            raise ValueError("augmentation must be basic or robust")
        self.augmentation = augmentation
        self.resize_size = round(image_size * 256 / 224)

    @staticmethod
    def _augment(image, rng):
        # All operations run after resizing, on small images, with episode-local RNG.
        if rng.random() < 0.8:
            image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.65, 1.35)))
            image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(0.8, 1.2)))
            image = ImageEnhance.Color(image).enhance(float(rng.uniform(0.8, 1.2)))
        if rng.random() < 0.4:
            pixels = np.array(image, dtype=np.float32)
            pixels *= rng.uniform(0.85, 1.15, size=(1, 1, 3))
            image = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
        if rng.random() < 0.2:
            image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 1.2))))
        if rng.random() < 0.15:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=int(rng.integers(45, 91)))
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                image = compressed.convert("RGB")
        if rng.random() < 0.2:
            pixels = np.array(image, copy=True)
            h, w = pixels.shape[:2]
            rh = max(1, int(h * rng.uniform(0.1, 0.4)))
            rw = max(1, int(w * rng.uniform(0.1, 0.4)))
            y, x = int(rng.integers(h - rh + 1)), int(rng.integers(w - rw + 1))
            pixels[y:y + rh, x:x + rw] = pixels.mean(axis=(0, 1)).astype(np.uint8)
            image = Image.fromarray(pixels)
        return image

    def __call__(self, path, rng):
        try:
            with Image.open(path) as image:
                if self.decoder == "pil-draft":
                    # libjpeg scaled decoding avoids materializing full phone
                    # resolution. Keep >=2x target before the final resize.
                    image.draft("RGB", (self.resize_size * 2, self.resize_size * 2))
                if image.getexif().get(274, 1) != 1:
                    image = ImageOps.exif_transpose(image)
                if image.mode != "RGB":
                    image = image.convert("RGB")
                w, h = image.size
                if w <= h:
                    shape = (self.resize_size, int(self.resize_size * h / w))
                else:
                    shape = (int(self.resize_size * w / h), self.resize_size)
                image = image.resize(shape, Image.Resampling.BILINEAR)
                w, h = shape
                if self.train:
                    x = int(rng.integers(w - self.image_size + 1))
                    y = int(rng.integers(h - self.image_size + 1))
                else:
                    x, y = round((w - self.image_size) / 2), round((h - self.image_size) / 2)
                image = image.crop((x, y, x + self.image_size, y + self.image_size))
                if self.train and rng.random() < 0.5:
                    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if self.train and self.augmentation == "robust":
                    image = self._augment(image, rng)
                return torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot decode training image {path}: {exc}") from exc


class TcamRetrievalDataset(Dataset):
    def __init__(self, index, max_query_views=4, positive_gallery_size=4,
                 website_query_views=1, image_size=224, decoder="pil-draft",
                 single_view_probability=0.0, view_dropout=0.0, augmentation="basic"):
        self.index = index if isinstance(index, TcamIndex) else TcamIndex(index)
        self.max_query_views = max_query_views
        self.positive_gallery_size = positive_gallery_size
        self.website_query_views = website_query_views
        self.single_view_probability, self.view_dropout = single_view_probability, view_dropout
        if not 0 <= single_view_probability <= 1 or not 0 <= view_dropout < 1:
            raise ValueError("Invalid singleton/view dropout probability")
        if min(max_query_views, positive_gallery_size, website_query_views) < 1 or website_query_views > max_query_views:
            raise ValueError("Invalid query/gallery view counts")
        self.reader = ImageReader(image_size, train=True, decoder=decoder, augmentation=augmentation)
        self.num_classes = len(self.index.train_hotels)

    def __len__(self):
        return self.num_classes

    def sample_indices(self, request):
        hotel, source, seed = request
        if self.index.splits[hotel] != TRAIN or self.index.train_labels[hotel] < 0:
            raise ValueError("Only eligible training hotels can enter training episodes")
        rng = np.random.default_rng(seed)
        own = self.index.source_rows(hotel, source)
        other = self.index.source_rows(hotel, 1 - source)
        if not len(own):
            raise ValueError("Requested query source is absent")
        if source == APP:
            lo, hi = self.index.app_group_offsets[hotel:hotel + 2]
            groups = self.index.app_groups[lo:hi]
            multi = groups[groups[:, 1] >= 2]
            options = multi if len(multi) else groups
            start, count = options[int(rng.integers(len(options)))]
            available = np.arange(start, start + count)
            max_views = min(len(available), self.max_query_views, len(own) + len(other) - 1)
            count = int(rng.integers(2 if max_views >= 2 else 1, max_views + 1))
            if self.single_view_probability and rng.random() < self.single_view_probability:
                count = 1
        else:
            available = own
            count = min(self.website_query_views, len(own), len(own) + len(other) - 1)
        query = rng.choice(available, count, replace=False)
        if self.view_dropout and len(query) > 1:
            keep = rng.random(len(query)) >= self.view_dropout
            if not keep.any():
                keep[int(rng.integers(len(query)))] = True
            query = query[keep]
        same = own[~np.isin(own, query)]
        query_groups = self.index.records["group"][query]
        different = same[~np.isin(self.index.records["group"][same], query_groups)]
        remainder = same[np.isin(self.index.records["group"][same], query_groups)]
        # Cross-source first; then other app sessions; never a query image.
        gallery = np.concatenate([rng.permutation(other), rng.permutation(different), rng.permutation(remainder)])[:self.positive_gallery_size]
        if not len(gallery):
            raise ValueError("Episode has no source-disjoint positive")
        return query, gallery

    def __getitem__(self, request):
        query, gallery = self.sample_indices(request)
        rng = np.random.default_rng(request[2])
        index = self.index
        label = int(index.train_labels[request[0]])
        return {"query_images": torch.stack([self.reader(index.path(i), rng) for i in query]),
                "gallery_images": torch.stack([self.reader(index.path(i), rng) for i in gallery]),
                "query_label": label, "hotel_id": int(index.hotels[request[0]]),
                "query_ids": index.records["id"][query].copy(),
                "gallery_ids": index.records["id"][gallery].copy(),
                "query_sources": index.records["source"][query].copy(),
                "gallery_sources": index.records["source"][gallery].copy()}


def _pad(tensors):
    lengths = [len(x) for x in tensors]
    shape = (len(tensors), max(lengths)) + tuple(tensors[0].shape[1:])
    output = torch.zeros(shape, dtype=tensors[0].dtype)
    mask = torch.arange(shape[1])[None, :] < torch.tensor(lengths)[:, None]
    for i, value in enumerate(tensors):
        output[i, :len(value)] = value
    return output, mask


def tcam_collate(batch):
    images, mask = _pad([r["query_images"] for r in batch])
    result = {"query_images": images, "query_mask": mask,
              "query_label": torch.tensor([r["query_label"] for r in batch]),
              "hotel_id": torch.tensor([r["hotel_id"] for r in batch])}
    if "query_paths" in batch[0]:
        result["query_paths"] = [r["query_paths"] for r in batch]
    for key in ("query_ids", "query_sources"):
        if key in batch[0]:
            result[key] = _pad([torch.as_tensor(r[key].astype(np.int64)) for r in batch])[0]
    if "gallery_images" in batch[0]:
        images, mask = _pad([r["gallery_images"] for r in batch])
        result.update(gallery_images=images, gallery_mask=mask,
                      gallery_labels=result["query_label"][:, None].expand_as(mask).masked_fill(~mask, -1))
        for key in ("gallery_ids", "gallery_sources"):
            result[key] = _pad([torch.as_tensor(r[key].astype(np.int64)) for r in batch])[0]
    return result


class TcamQueryDataset(Dataset):
    """Fixed app queries on unseen hotels, with paired constituent-image mode."""
    def __init__(self, index, split="val", max_views=4, mode="multi", image_size=224,
                 decoder="pil", collections_per_hotel=1, nested_views=None):
        if split not in {"val", "test"} or mode not in {"multi", "single-paired", "single-all", "nested"}:
            raise ValueError("Invalid held-out query protocol")
        if max_views < 2 or collections_per_hotel < 1:
            raise ValueError("Grouped evaluation needs >=2 views and >=1 collection")
        if mode == "nested" and (nested_views is None or not 1 <= nested_views <= max_views):
            raise ValueError("Nested queries require 1 <= nested_views <= max_views")
        self.index = index if isinstance(index, TcamIndex) else TcamIndex(index)
        self.reader = ImageReader(image_size, False, decoder)
        self.queries = []
        self.labels = []
        rng = np.random.default_rng(self.index.manifest["seed"] + SPLITS[split])
        for hotel in np.flatnonzero(self.index.splits == SPLITS[split]):
            if mode == "single-all":
                selected = [np.array([r]) for r in self.index.source_rows(hotel, APP)]
            else:
                lo, hi = self.index.app_group_offsets[hotel:hotel + 2]
                groups = self.index.app_groups[lo:hi]
                groups = groups[groups[:, 1] >= (max_views if mode == "nested" else 2)]
                selected = []
                for gi in rng.permutation(len(groups))[:collections_per_hotel]:
                    start, size = groups[gi]
                    collection = rng.choice(np.arange(start, start + size), min(size, max_views), replace=False)
                    # Always draw the full collection before truncating, preserving RNG
                    # and query population across all nested image-count evaluations.
                    selected.append(collection[:nested_views] if mode == "nested" else np.sort(collection))
                if mode == "single-paired":
                    selected = [np.array([r]) for group in selected for r in group]
            self.queries.extend(selected)
            self.labels.extend([int(hotel)] * len(selected))

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, item):
        rows = self.queries[item]
        hotel = self.labels[item]
        paths = [str(self.index.path(r)) for r in rows]
        return {"query_images": torch.stack([self.reader(p, None) for p in paths]),
                "query_label": hotel, "hotel_id": int(self.index.hotels[hotel]),
                "query_paths": paths,
                "query_ids": self.index.records["id"][rows].copy(),
                "query_sources": np.zeros(len(rows), dtype=np.int64)}


class TcamGalleryDataset(Dataset):
    def __init__(self, index, split="val", include_train_distractors=False,
                 image_size=224, decoder="pil", distractor_hotels=None,
                 distractor_images_per_hotel=0, seed=0):
        if split not in {"val", "test"}:
            raise ValueError("Gallery split must be val or test")
        self.index = index if isinstance(index, TcamIndex) else TcamIndex(index)
        selected = self.index.splits == SPLITS[split]
        # Row indices are numeric and mmap-backed metadata remains shared.
        self.rows = np.flatnonzero(selected[self.index.records["hotel"]] & (self.index.records["source"] == WEB))
        if distractor_hotels is not None and distractor_hotels < 0 or distractor_images_per_hotel < 0:
            raise ValueError("Distractor counts must be non-negative (None means all hotels)")
        if include_train_distractors:
            rng = np.random.default_rng(seed)
            hotels = np.flatnonzero((self.index.splits == TRAIN) & (self.index.counts[:, WEB] > 0))
            if distractor_hotels is not None and distractor_hotels < len(hotels):
                hotels = np.sort(rng.choice(hotels, distractor_hotels, replace=False))
            rows = [self.rows]
            for hotel in hotels:
                available = self.index.source_rows(hotel, WEB)
                if distractor_images_per_hotel and len(available) > distractor_images_per_hotel:
                    available = rng.choice(available, distractor_images_per_hotel, replace=False)
                rows.append(available)
            self.rows = np.sort(np.concatenate(rows))
        self.reader = ImageReader(image_size, False, decoder)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        row = int(self.rows[item])
        return {"images": self.reader(self.index.path(row), None),
                "labels": int(self.index.records["hotel"][row]),
                "paths": str(self.index.path(row)),
                "image_id": int(self.index.records["id"][row])}


def _worker_init(worker_id):
    torch.set_num_threads(1)
    random.seed(torch.initial_seed())
    np.random.seed(torch.initial_seed() % 2**32)


def loader_options(workers=8, prefetch_factor=2, pin_memory=True):
    if workers is None:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        workers = min(32, available)
    if workers < 0 or prefetch_factor < 1:
        raise ValueError("Invalid worker/prefetch count")
    options = dict(num_workers=workers, pin_memory=pin_memory, worker_init_fn=_worker_init)
    if workers:
        options.update(persistent_workers=True, prefetch_factor=prefetch_factor)
    return options


def build_tcam_train_loader(index, hotels_per_batch=48, steps_per_epoch=0,
                            workers=None, prefetch_factor=2, pin_memory=True,
                            app_fraction=0.5, paired_fraction=0.5, seed=0,
                            rank=0, world_size=1, **dataset_kwargs):
    dataset = TcamRetrievalDataset(index, **dataset_kwargs)
    sampler = SourceBalancedBatchSampler(dataset.index, hotels_per_batch, steps_per_epoch,
                                         app_fraction, paired_fraction, seed, rank, world_size)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=tcam_collate,
                      generator=torch.Generator().manual_seed(seed),
                      **loader_options(workers, prefetch_factor, pin_memory))


class DevicePrefetcher:
    """Normalize once on the consumer device; overlap CUDA H2D with compute.

Works with the existing RetrievalTrainer and RetrievalEvaluator dictionaries.
Only this wrapper turns uint8 batches into model-ready float32 tensors.
"""
    IMAGE_KEYS = {"query_images", "gallery_images", "images"}

    def __init__(self, loader, device="cuda:0", mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225)):
        self.loader, self.device = loader, torch.device(device)
        self.batch_sampler = getattr(loader, "batch_sampler", None)
        self.dataset = loader.dataset
        if len(mean) != 3 or len(std) != 3 or not all(math.isfinite(x) for x in (*mean, *std)) or min(std) <= 0:
            raise ValueError("Normalization requires three finite means and positive standard deviations")
        self.mean = torch.tensor(mean, dtype=torch.float32, device=self.device).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=self.device).view(3, 1, 1)

    def __len__(self):
        return len(self.loader)

    def _transfer(self, batch):
        result = {}
        for key, value in batch.items():
            # The evaluator indexes CPU labels. Leave metadata and masks on
            # the host; the trainer moves its tiny label/mask tensors itself.
            if torch.is_tensor(value) and key in self.IMAGE_KEYS:
                value = value.to(self.device, non_blocking=True)
                if value.dtype != torch.uint8:
                    raise TypeError("DevicePrefetcher expects uint8 image batches")
                value = value.float().div_(255)
                value.sub_(self.mean).div_(self.std)
            result[key] = value
        return result

    def __iter__(self):
        if self.device.type != "cuda":
            for batch in self.loader:
                yield self._transfer(batch)
            return
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        iterator = iter(self.loader)
        def preload():
            try:
                cpu_batch = next(iterator)
            except StopIteration:
                return None
            with torch.cuda.stream(stream):
                return self._transfer(cpu_batch)
        upcoming = preload()
        while upcoming is not None:
            current_stream = torch.cuda.current_stream(self.device)
            current_stream.wait_stream(stream)
            batch = upcoming
            for value in batch.values():
                if torch.is_tensor(value) and value.is_cuda:
                    value.record_stream(current_stream)
            upcoming = preload()
            yield batch
