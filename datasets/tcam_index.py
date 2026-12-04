"""Offline preparation of compact, immutable TraffickCam retrieval indices.

Only metadata is copied. The 8M-image corpus stays in its existing directories.
All runtime tables are NumPy arrays, memory mapped read-only by loader workers.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

APP, WEB = 0, 1
TRAIN, VAL, TEST = 0, 1, 2
SPLITS = {"train": TRAIN, "val": VAL, "test": TEST}
INVENTORY_DTYPE = np.dtype([("id", "<i8"), ("path_hotel", "<i4"), ("extension", "S4")])
META_DTYPE = np.dtype([("known", "u1"), ("hotel", "<i4"), ("source", "u1"),
                      ("room", "<u8"), ("time", "<i8"), ("trash", "u1"),
                      ("url", "S16")])
RECORD_DTYPE = np.dtype([("id", "<i8"), ("hotel", "<i4"), ("source", "u1"),
                        ("storage", "u1"), ("path_hotel", "<i4"), ("extension", "S4"),
                        ("oh_path", "<i4"), ("group", "<i8")])


def csv_rows(path):
    with gzip.open(path, "rt", newline="") as stream:
        yield from csv.DictReader(stream)


def hash64(value):
    return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "little")


def room_key(room):
    room = room.strip().casefold()
    if room in {"", "none", "null", "n/a", "na", "unknown", "0", "-"} or "\ufffd" in room:
        return 0
    return hash64(room) or 1


def timestamp(value):
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=timezone.utc).timestamp()) if value else 0


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return {"path": str(Path(path).resolve()), "sha256": digest.hexdigest()}


def tcam_relative_path(image_id, hotel, extension=".jpg"):
    prefix = f"{hotel:06d}"
    return f"{prefix[:2]}/{prefix[:4]}/{image_id}_{hotel}{extension}"


def scan_inventory(root, output, workers=12):
    root, output = Path(root), Path(output)
    target = output / "inventory.npy"
    if target.exists():
        raise FileExistsError(target)
    output.mkdir(parents=True, exist_ok=True)

    def scan(directory):
        rows = []
        for current, _, files in os.walk(directory):
            relative = Path(current).relative_to(root).as_posix()
            for name in files:
                if not name.lower().endswith(".jpg"):
                    raise ValueError(f"Unexpected corpus file: {current}/{name}")
                image_id, hotel = map(int, name[:-4].split("_"))
                if f"{relative}/{name}" != tcam_relative_path(image_id, hotel, name[-4:]):
                    raise ValueError(f"Noncanonical image path: {current}/{name}")
                rows.append((image_id, hotel, name[-4:].encode()))
        return np.array(rows, dtype=INVENTORY_DTYPE)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(scan, sorted(p for p in root.iterdir() if p.is_dir())))
    inventory = np.concatenate(chunks)
    inventory.sort(order=["id", "path_hotel"])
    duplicate = inventory["id"][1:] == inventory["id"][:-1]
    if duplicate.any():
        raise ValueError(f"Repeated asset IDs in physical corpus: {inventory['id'][1:][duplicate][:20]}")
    np.save(target, inventory, allow_pickle=False)
    report = {"root": str(root.resolve()), "images": len(inventory),
              "hotels_from_paths": len(np.unique(inventory["path_hotel"])),
              "seconds": time.monotonic() - started}
    (output / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def load_metadata(path, max_id):
    # Dense asset-ID lookup is substantially faster than millions of Python dicts.
    metadata = np.zeros(max_id + 1, dtype=META_DTYPE)
    counts = Counter()
    for row in csv_rows(path):
        image_id = int(row["image_id"])
        if image_id > max_id:
            continue
        if metadata["known"][image_id]:
            raise ValueError(f"Duplicate metadata image ID {image_id}")
        method = int(row["capture_method_id"])
        domain = APP if method == 1 else WEB if 2 <= method <= 28 or method in (30, 31) else 255
        # Room/timestamp grouping matters only for app photos.
        room = room_key(row["room"]) if domain == APP else 0
        ts = timestamp(row["timestamp"]) if domain == APP else 0
        metadata[image_id] = (1, int(row["hotel_id"]), domain, room, ts,
                              int(row["trash"] or 0), bytes.fromhex(row["url_hash"]))
        counts[str(method)] += 1
    return metadata, dict(counts)


def assign_splits(hotels, counts, app_max_group, val_hotels, test_hotels, seed):
    """Stratify the holdout over source abundance; keep all other hotels in train."""
    eligible = np.flatnonzero((counts[:, APP] >= 2) & (counts[:, WEB] >= 1) & (app_max_group >= 2))
    needed = val_hotels + test_hotels
    if min(val_hotels, test_hotels) < 1 or len(eligible) < needed:
        raise ValueError(f"Need {needed} cross-source multi-view hotels; found {len(eligible)}")
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    for label in eligible:
        key = (int(np.log2(counts[label, APP])), int(np.log2(counts[label, WEB])))
        strata[key].append(int(label))
    # Proportional allocation by largest remainder yields exact requested sizes.
    allocations = {k: len(v) * needed / len(eligible) for k, v in strata.items()}
    quotas = {k: int(v) for k, v in allocations.items()}
    for k in sorted(strata, key=lambda k: (-(allocations[k] - quotas[k]), k))[:needed - sum(quotas.values())]:
        quotas[k] += 1
    chosen = []
    for key in sorted(strata):
        chosen.extend(rng.permutation(strata[key])[:quotas[key]])
    rng.shuffle(chosen)
    splits = np.zeros(len(hotels), dtype=np.uint8)
    splits[chosen[:val_hotels]] = VAL
    splits[chosen[val_hotels:]] = TEST
    return splits, len(eligible)


def build_index(output, metadata_path, image_root, openhotels_map=None,
                openhotels_root=None, val_hotels=1000, test_hotels=2000, seed=20261204,
                session_gap_minutes=30, hotel_aliases_path=None, exclude_images_path=None):
    output, image_root = Path(output), Path(image_root)
    if (output / "manifest.json").exists():
        raise FileExistsError("Finalized indices are immutable; choose a new output directory")
    inventory_info = json.loads((output / "inventory.json").read_text())
    if str(image_root.resolve()) != inventory_info["root"]:
        raise ValueError("Inventory root does not match --image-root")
    inventory = np.load(output / "inventory.npy", mmap_mode="r")
    oh_rows = list(csv_rows(openhotels_map)) if openhotels_map else []
    if oh_rows and not openhotels_root:
        raise ValueError("OpenHotels identities require an extracted-image root")
    max_id = max(int(inventory["id"].max()), max((int(r["image_id"]) for r in oh_rows), default=0))
    print("Loading source metadata", flush=True)
    metadata_fingerprint = fingerprint(metadata_path)
    cache_dir = output.parent / "preparation"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"metadata-v1-{metadata_fingerprint['sha256'][:16]}-{max_id}.npy"
    cache_report = cache.with_suffix(".json")
    if cache.exists() and cache_report.exists():
        meta = np.load(cache, mmap_mode="c")
        methods = json.loads(cache_report.read_text())
    else:
        meta, methods = load_metadata(metadata_path, max_id)
        np.save(cache, meta, allow_pickle=False)
        cache_report.write_text(json.dumps(methods))
    report = {"physical_images": len(inventory), "capture_method_counts_in_metadata": methods}
    official_ids = np.array([int(r["image_id"]) for r in oh_rows if r["subset"] != "gallery"], dtype=np.int64)
    gallery_rows = [r for r in oh_rows if r["subset"] == "gallery"]
    gallery_ids = np.array([int(r["image_id"]) for r in gallery_rows], dtype=np.int64)
    if len(np.unique(gallery_ids)) != len(gallery_ids) or np.intersect1d(gallery_ids, official_ids).size:
        raise ValueError("OpenHotels source asset IDs overlap or repeat across protocols")
    # Verified original asset identities reconcile old vs. curated hotel labels.
    verified = json.loads(Path(hotel_aliases_path).read_text()) if hotel_aliases_path else {}
    alias = {int(k): int(v) for k, v in verified.get("aliases", {}).items()}
    def canonical(h):
        seen = set()
        while h in alias:
            if h in seen:
                raise ValueError("Cyclic hotel aliases")
            seen.add(h)
            h = alias[h]
        return h
    aliases = defaultdict(set)
    for r in oh_rows:
        asset, hotel = int(r["image_id"]), int(r["hotel_id"])
        old = int(meta["hotel"][asset])
        if old and old != hotel:
            aliases[old].add(canonical(hotel))
    ambiguous = {k: sorted(v) for k, v in aliases.items() if len(v) > 1}
    if ambiguous:
        (output / "identity_conflicts.json").write_text(json.dumps(ambiguous, indent=2))
        raise ValueError("Ambiguous hotel corrections; see identity_conflicts.json")
    conflicts, quarantined = {}, set()
    for old, values in aliases.items():
        target = next(iter(values))
        if old in alias and canonical(old) != canonical(target):
            conflicts[str(old)] = [canonical(old), canonical(target)]
            quarantined.update([old, canonical(old), canonical(target)])
        elif old != target:
            alias[old] = target
    quarantined |= {canonical(h) for h in list(quarantined)}
    report["conflicting_hotel_aliases_quarantined"] = conflicts
    report["quarantined_hotel_ids"] = sorted(quarantined)
    if alias:
        hotel_lookup = np.arange(max(int(meta["hotel"].max()), max(alias)) + 1, dtype=np.int32)
        for old in alias:
            hotel_lookup[old] = canonical(old)
        meta["hotel"] = hotel_lookup[meta["hotel"]]
    report["hotel_aliases"] = {str(k): canonical(k) for k in alias}
    source_ids = inventory["id"]
    source_meta = meta[source_ids]
    known = source_meta["known"].astype(bool)
    good_source = source_meta["source"] < 2
    clean = source_meta["trash"] == 0
    official = np.isin(source_ids, official_ids)
    exclusion_info = json.loads(Path(exclude_images_path).read_text()) if exclude_images_path else {}
    excluded_ids = np.array(exclusion_info.get("excluded_image_ids", []), dtype=np.int64)
    invalid = np.isin(source_ids, excluded_ids)
    uncertain_hotel = np.isin(source_meta["hotel"], list(quarantined))
    report.update(metadata_missing=int((~known).sum()), unknown_source=int((known & ~good_source).sum()),
                  trashed=int((known & ~clean).sum()), official_test_assets_in_corpus=int(official.sum()))
    report["audited_invalid_images_excluded"] = len(excluded_ids)
    report["corpus_images_in_quarantined_hotels"] = int(uncertain_hotel.sum())
    keep = known & good_source & clean & ~official & ~invalid & ~uncertain_hotel
    records = np.zeros(int(keep.sum()) + len(gallery_rows), dtype=RECORD_DTYPE)
    n = int(keep.sum())
    records["id"][:n] = source_ids[keep]
    records["path_hotel"][:n] = inventory["path_hotel"][keep]
    records["extension"][:n] = inventory["extension"][keep]
    records["hotel"][:n] = source_meta["hotel"][keep]
    records["source"][:n] = source_meta["source"][keep]
    records["oh_path"] = -1
    del source_meta
    # Prefer the curated release representation for overlap, never count it twice.
    overlap = np.isin(records["id"][:n], gallery_ids)
    base = records[:n][~overlap]
    report["openhotels_gallery_already_in_corpus"] = int(np.isin(gallery_ids, source_ids).sum())
    report["openhotels_gallery_new_assets"] = int((~np.isin(gallery_ids, source_ids)).sum())
    paths = []
    supplemental = []
    excluded_set = set(excluded_ids.tolist())
    for r in gallery_rows:
        asset, hotel = int(r["image_id"]), canonical(int(r["hotel_id"]))
        if asset in excluded_set or hotel in quarantined:
            continue
        if meta["known"][asset] and (meta["trash"][asset] or meta["source"][asset] != APP):
            # A curated image cannot override a newer explicit trash/source label.
            continue
        p = Path(openhotels_root) / r["relative_path"]
        if not p.is_file():
            raise FileNotFoundError(p)
        idx = len(paths)
        paths.append(r["relative_path"].encode())
        supplemental.append((asset, hotel, APP, 1, 0, b"", idx, 0))
        meta["hotel"][asset] = hotel
        meta["source"][asset] = APP
        meta["room"][asset] = room_key(r["room"])
        meta["time"][asset] = timestamp(r["timestamp"])
        if not meta["known"][asset]:
            meta["url"][asset] = hashlib.blake2b(f"asset:{asset}".encode(), digest_size=16).digest()
    records = np.concatenate([base, np.array(supplemental, dtype=RECORD_DTYPE)])
    del base, supplemental
    # Remove alternate IDs sharing a reserved test URL and duplicate URLs.
    blocked_urls = meta["url"][official_ids]
    blocked_urls = blocked_urls[blocked_urls != b""]
    url = meta["url"][records["id"]]
    blocked = np.isin(url, blocked_urls)
    report["official_test_url_aliases_removed"] = int(blocked.sum())
    records, url = records[~blocked], url[~blocked]
    order = np.lexsort((records["id"], url))
    records, url = records[order], url[order]
    starts = np.r_[0, np.flatnonzero(url[1:] != url[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(records)])
    low = np.minimum.reduceat(records["hotel"], starts)
    high = np.maximum.reduceat(records["hotel"], starts)
    report["cross_hotel_duplicate_url_images_removed"] = int(sizes[low != high].sum())
    report["same_hotel_duplicate_url_images_removed"] = int((sizes[low == high] - 1).sum())
    records = records[starts[low == high]]
    del url, order, starts, sizes
    # Consecutive timestamps within a known room form conservative app sessions.
    ids = records["id"]
    rooms, times = meta["room"][ids], meta["time"][ids]
    order = np.lexsort((ids, times, rooms, records["source"], records["hotel"]))
    records, rooms, times = records[order], rooms[order], times[order]
    boundary = np.ones(len(records), dtype=bool)
    boundary[1:] = ((records["hotel"][1:] != records["hotel"][:-1]) |
                    (records["source"][1:] != APP) | (records["source"][:-1] != APP) |
                    (rooms[1:] != rooms[:-1]) | (rooms[1:] == 0) |
                    (times[1:] == 0) | (times[:-1] == 0) |
                    (times[1:] - times[:-1] > session_gap_minutes * 60))
    records["group"] = np.cumsum(boundary) - 1
    records.sort(order=["hotel", "source", "group", "id"])
    hotels, hotel_start, hotel_count = np.unique(records["hotel"], return_index=True, return_counts=True)
    counts = np.zeros((len(hotels), 2), dtype=np.int32)
    labels = np.repeat(np.arange(len(hotels)), hotel_count)
    np.add.at(counts, (labels, records["source"]), 1)
    group_start = np.r_[0, np.flatnonzero(records["group"][1:] != records["group"][:-1]) + 1]
    group_size = np.diff(np.r_[group_start, len(records)])
    group_hotels = labels[group_start]
    app_group = records["source"][group_start] == APP
    app_max = np.zeros(len(hotels), dtype=np.int32)
    np.maximum.at(app_max, group_hotels[app_group], group_size[app_group])
    splits, eligible = assign_splits(hotels, counts, app_max, val_hotels, test_hotels, seed)
    # Global row tables use hotel indices; actual IDs remain in hotels.npy.
    records["hotel"] = labels
    bounds = np.column_stack([hotel_start, hotel_start + counts[:, APP], hotel_start + hotel_count])
    # Only APP groups are needed at runtime; WEB rows are single-image anchors.
    groups = np.column_stack([group_start[app_group], group_size[app_group]])
    group_counts = np.bincount(group_hotels[app_group], minlength=len(hotels))
    group_offsets = np.r_[0, np.cumsum(group_counts)]
    for name, arr in {"records": records, "hotels": hotels, "bounds": bounds,
                      "splits": splits, "counts": counts, "app_groups": groups,
                      "app_group_offsets": group_offsets,
                      "openhotels_paths": np.array(paths, dtype="S128")}.items():
        if name == "openhotels_paths" and any(len(p) > 128 for p in paths):
            raise ValueError("OpenHotels relative path exceeds fixed index width")
        np.save(output / f"{name}.npy", arr, allow_pickle=False)
    report["eligible_cross_source_multiview_hotels"] = eligible
    report["splits"] = {}
    for name, number in SPLITS.items():
        selected = splits == number
        report["splits"][name] = {"hotels": int(selected.sum()),
            "traffickcam_images": int(counts[selected, APP].sum()),
            "website_images": int(counts[selected, WEB].sum()),
            "both_source_hotels": int(((counts[:, APP] > 0) & (counts[:, WEB] > 0) & selected).sum()),
            "singleton_hotels": int(((counts.sum(1) < 2) & selected).sum())}
    report["retained_images"] = len(records)
    report["openhotels_gallery_retained_before_url_dedup"] = len(paths)
    manifest = {"version": 1, "seed": seed, "image_root": str(image_root.resolve()),
                "openhotels_root": str(Path(openhotels_root).resolve()) if openhotels_root else None,
                "metadata": metadata_fingerprint,
                "openhotels_identity": fingerprint(openhotels_map) if openhotels_map else None,
                "verified_hotel_aliases": fingerprint(hotel_aliases_path) if hotel_aliases_path else None,
                "excluded_images": fingerprint(exclude_images_path) if exclude_images_path else None,
                "inventory": fingerprint(output / "inventory.npy"),
                "session_gap_minutes": session_gap_minutes,
                "holdout_policy": "hotel-disjoint; stratified cross-source multi-view hotels",
                "query_policy": "TraffickCam sessions; website gallery; all official OpenHotels test assets reserved",
                "duplicate_policy": "asset-ID and exact URL; cross-hotel duplicate URLs removed; no full pixel/perceptual audit",
                "report": report}
    manifest["tables"] = {p.name: fingerprint(p)["sha256"] for p in sorted(output.glob("*.npy")) if p.name != "inventory.npy"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    compact_report = {k: v for k, v in report.items() if k != "hotel_aliases"}
    compact_report["hotel_alias_count"] = len(alias)
    print(json.dumps(compact_report, indent=2), flush=True)
