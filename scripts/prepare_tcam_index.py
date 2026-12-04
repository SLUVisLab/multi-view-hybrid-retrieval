"""Scan once, then prepare reproducible hotel-disjoint retrieval indices."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.tcam_index import scan_inventory, build_index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["scan", "build"])
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--openhotels-map", type=Path)
    p.add_argument("--openhotels-root", type=Path)
    p.add_argument("--val-hotels", type=int, default=1000)
    p.add_argument("--test-hotels", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--session-gap-minutes", type=int, default=30)
    p.add_argument("--hotel-aliases", type=Path, help="Verified historical merge map JSON")
    p.add_argument("--exclude-images", type=Path, help="Image audit JSON with excluded_image_ids")
    args = p.parse_args()
    if args.command == "scan":
        scan_inventory(args.image_root, args.output, args.workers)
    else:
        if not args.metadata:
            p.error("build requires --metadata")
        build_index(args.output, args.metadata, args.image_root, args.openhotels_map,
                    args.openhotels_root, args.val_hotels, args.test_hotels,
                    args.seed, args.session_gap_minutes, args.hotel_aliases, args.exclude_images)


if __name__ == "__main__":
    main()
