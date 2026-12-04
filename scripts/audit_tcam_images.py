"""Parallel image-header or full-decode audit; writes explicit exclusions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.tcam_retrieval import TcamIndex


def _audit_init(directory, total, mode):
    global _INDEX, _TOTAL, _MODE
    _INDEX, _TOTAL, _MODE = TcamIndex(directory), total, mode


def _check_chunk(start):
    bad = []
    end = min(start + 512, _TOTAL)
    for row in range(start, end):
        path = _INDEX.path(row)
        try:
            if _MODE == "header":
                # Signature checks catch empty/XML/HTML downloads without
                # decoding every image body. Other legitimate codecs use PIL.
                with path.open("rb") as stream:
                    header = stream.read(16)
                if not header.startswith(b"\xff\xd8\xff"):
                    with Image.open(path) as image:
                        if min(image.size) < 1:
                            raise ValueError("Empty image dimensions")
            else:
                with Image.open(path) as image:
                    image.load()
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            bad.append({"image_id": int(_INDEX.records["id"][row]),
                        "path": str(path), "error": str(error)})
    return end - start, bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--mode", choices=["header", "decode"], default="header")
    parser.add_argument("--limit", type=int, default=0, help="0 audits every indexed image")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.workers < 1 or args.limit < 0:
        parser.error("Invalid workers/limit")
    index = TcamIndex(args.index)
    total = min(args.limit, len(index.records)) if args.limit else len(index.records)
    started = time.monotonic()
    failures, completed = [], 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_audit_init,
                             initargs=(str(args.index), total, args.mode)) as pool:
        for count, bad in pool.map(_check_chunk, range(0, total, 512)):
            previous = completed
            completed += count
            failures.extend(bad)
            if completed // 500000 != previous // 500000:
                rate = completed / (time.monotonic() - started)
                print(f"Audited {completed:,}/{total:,}; invalid {len(failures):,}; {rate:,.0f} images/s", flush=True)
    report = {"mode": args.mode, "images_checked": total,
              "index_manifest_sha256": hashlib.sha256((args.index / "manifest.json").read_bytes()).hexdigest(),
              "excluded_image_ids": sorted(r["image_id"] for r in failures),
              "failures": failures, "seconds": time.monotonic() - started,
              "scope": "JPEG signature/other-codec header only; not a full JPEG-body audit" if args.mode == "header" else "full image decode"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in {"excluded_image_ids", "failures"}}, indent=2))
    print(f"Invalid images: {len(failures):,}", flush=True)


if __name__ == "__main__":
    main()
