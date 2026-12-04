"""Verify the complete numeric index and held-out query protocols, without decoding."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.tcam_index import APP, WEB, SPLITS, csv_rows, fingerprint
from datasets.tcam_retrieval import TcamIndex, TcamQueryDataset


def check(directory):
    index = TcamIndex(directory)
    for name, expected in index.manifest["tables"].items():
        if fingerprint(directory / name)["sha256"] != expected:
            raise AssertionError(f"Changed index table: {name}")
    records = index.records
    if len(np.unique(records["id"])) != len(records):
        raise AssertionError("Repeated source image identity")
    if not np.isin(records["source"], [APP, WEB]).all():
        raise AssertionError("Unrecognized image source")
    derived = np.stack([np.bincount(records["hotel"][records["source"] == s],
                                  minlength=len(index.hotels)) for s in (APP, WEB)], axis=1)
    np.testing.assert_array_equal(derived, index.counts)
    np.testing.assert_array_equal(index.bounds[:, 1] - index.bounds[:, 0], index.counts[:, APP])
    np.testing.assert_array_equal(index.bounds[:, 2] - index.bounds[:, 1], index.counts[:, WEB])
    np.testing.assert_array_equal(records["hotel"], np.repeat(np.arange(len(index.hotels)), derived.sum(1)))
    alias_keys = set(map(int, index.manifest["report"]["hotel_aliases"]))
    if alias_keys & set(index.hotels.tolist()):
        raise AssertionError("Unresolved duplicate hotel IDs remain")
    if set(index.manifest["report"].get("quarantined_hotel_ids", [])) & set(index.hotels.tolist()):
        raise AssertionError("Quarantined hotel remains in index")
    identity = index.manifest["openhotels_identity"]
    if identity:
        reserved = np.array([int(r["image_id"]) for r in csv_rows(identity["path"]) if r["subset"] != "gallery"])
        if np.isin(records["id"], reserved).any():
            raise AssertionError("Official OpenHotels test asset entered index")
    exclusions = index.manifest.get("excluded_images")
    if exclusions:
        invalid = json.loads(Path(exclusions["path"]).read_text())["excluded_image_ids"]
        if np.isin(records["id"], invalid).any():
            raise AssertionError("Audited bad image entered index")
    report = {"images": len(records), "hotels": len(index.hotels),
              "eligible_training_hotels": len(index.train_hotels), "splits": {}}
    for name, value in SPLITS.items():
        selected = index.splits == value
        item = {"hotels": int(selected.sum()), "images": int(index.counts[selected].sum()),
                "traffickcam_images": int(index.counts[selected, APP].sum()),
                "website_images": int(index.counts[selected, WEB].sum())}
        if name != "train":
            multi = TcamQueryDataset(index, name)
            paired = TcamQueryDataset(index, name, mode="single-paired")
            np.testing.assert_array_equal(np.concatenate(multi.queries), np.concatenate(paired.queries))
            if len(multi) != int(selected.sum()):
                raise AssertionError("A held-out hotel lacks its multi-view query")
            item.update(multi_image_queries=len(multi), paired_single_image_queries=len(paired))
        report["splits"][name] = item
    inventory = np.load(directory / "inventory.npy", mmap_mode="r")
    curated = records[records["storage"] == 1]
    report["openhotels_curated_images_retained"] = len(curated)
    report["openhotels_new_images_retained"] = int((~np.isin(curated["id"], inventory["id"])).sum())
    report["index_manifest_sha256"] = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
    report["status"] = "passed"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = check(args.index)
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
