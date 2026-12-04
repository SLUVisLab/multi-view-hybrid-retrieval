"""Export only training metadata from a MySQL dump; never execute SQL.

Also recover original asset/hotel identities for the preserved OpenHotels release.
This preparatory command uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

FIELDS = ("image_id", "hotel_id", "capture_method_id", "room", "timestamp",
          "trash", "reviewed", "url_hash")
TOKEN = re.compile(r"'(?:[^'\\]|\\.|'')*'|[^,()]+|[(),]", re.DOTALL)
ESCAPES = {"0": "\0", "n": "\n", "r": "\r", "t": "\t", "Z": "\x1a"}


def sql_value(token):
    if token == "NULL":
        return ""
    if token.startswith("'"):
        return re.sub(r"\\(.)", lambda m: ESCAPES.get(m[1], m[1]),
                      token[1:-1].replace("''", "'"))
    return token


def sql_rows(values):
    row = None
    for match in TOKEN.finditer(values):
        token = match[0]
        if token == "(":
            row = []
        elif token == ")":
            if row is None:
                raise ValueError("Unexpected SQL closing parenthesis")
            yield row
            row = None
        elif token != "," and row is not None:
            row.append(sql_value(token))
    if row is not None:
        raise ValueError("Incomplete SQL insert")


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return {"path": str(Path(path).resolve()), "sha256": digest.hexdigest()}


def export_sql(source, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns, methods, count = [], {}, 0
    in_schema = False
    next_report = 100000
    with gzip.open(source, "rt", encoding="utf-8", errors="replace") as src, \
            gzip.open(output, "wt", newline="", compresslevel=1) as dst:
        writer = csv.writer(dst)
        writer.writerow(FIELDS)
        for line in src:
            if line.startswith("CREATE TABLE `core_image`"):
                in_schema = True
                continue
            if in_schema:
                if line.startswith(") ENGINE"):
                    in_schema = False
                elif line.startswith("  `"):
                    columns.append(line.split("`")[1])
            if line.startswith("INSERT INTO `core_capturemethod` VALUES "):
                methods.update({int(r[0]): r[1] for r in sql_rows(line.split(" VALUES ", 1)[1])})
            if not line.startswith("INSERT INTO `core_image` VALUES "):
                if count and line.startswith("CREATE TABLE "):
                    break
                continue
            indices = [columns.index(k) for k in
                       ("id", "hotel_id", "capture_method_id", "room",
                        "upload_timestamp", "trash", "reviewed", "path")]
            for row in sql_rows(line.split(" VALUES ", 1)[1]):
                if len(row) != len(columns):
                    raise ValueError(f"SQL schema mismatch at row {count}")
                record = [row[i] for i in indices]
                record[-1] = hashlib.blake2b(record[-1].encode(), digest_size=16).hexdigest()
                writer.writerow(record)
                count += 1
            if count >= next_report:
                print(f"Exported {count:,} images", flush=True)
                next_report = (count // 100000 + 1) * 100000
    if not count:
        raise ValueError("No core_image inserts found")
    report = {"rows": count, "source": fingerprint(source), "capture_methods": methods,
              "source_policy": {"traffickcam": [1], "website": list(range(2, 29)) + [30, 31],
                                "unknown_bulk": [29]}}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def export_openhotels(dataset, release, output):
    if output.exists():
        raise FileExistsError(output)
    mapping_path = dataset / "for_release/hotel_mapping.json"
    inverse = {v: int(k) for k, v in json.loads(mapping_path.read_text()).items()}
    if len(inverse) != len(json.loads(mapping_path.read_text())):
        raise ValueError("OpenHotels hotel mapping is not one-to-one")
    sources = [fingerprint(mapping_path)]
    counts = {}
    with gzip.open(output, "wt", newline="", compresslevel=1) as dst:
        writer = csv.writer(dst)
        writer.writerow(["image_id", "hotel_id", "subset", "relative_path", "room", "timestamp"])
        for split in ("gallery", "test_room", "test_object"):
            fixed_path = dataset / f"for_release/final_fixed_{split}.json"
            public_path = release / f"metadata_{split}.json"
            sources.extend([fingerprint(fixed_path), fingerprint(public_path)])
            public = {r["path"]: r for r in json.loads(public_path.read_text())}
            fixed = json.loads(fixed_path.read_text())
            if len(fixed) != len(public):
                raise ValueError(f"Release count mismatch: {split}")
            seen = set()
            for row in fixed:
                hotel = row["hotel_id"]
                filename = Path(row['new_path']).name
                path = (f"images/{split}/{hotel[:2]}/{hotel}/{filename}" if split == "gallery"
                        else f"images/{split}/{filename[:2]}/{filename}")
                metadata = public[path]
                if path in seen or metadata["hotel_id"] != hotel:
                    raise ValueError(f"Ambiguous OpenHotels identity: {path}")
                seen.add(path)
                image_id = int(Path(row["original_local_path"]).stem)
                extracted = f"images/{Path(metadata['shard']).stem}/{path}"
                writer.writerow([image_id, inverse[hotel], split, extracted,
                                 row.get("room") or "", row.get("timestamp") or ""])
            counts[split] = len(fixed)
    output.with_suffix(".json").write_text(json.dumps({"sources": sources, "counts": counts}, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


def export_aliases(audit_root, output):
    if output.exists():
        raise FileExistsError(output)
    paths = list(audit_root.glob("*hotel_merge_runs/*/manifest.json"))
    paths += list(audit_root.glob("exact_review_apply_runs/*/manifest.json"))
    completed = []
    for path in paths:
        row = json.loads(path.read_text())
        if row.get("completed_at_utc") and (row.get("duplicate_to_canonical") or row.get("merge_pairs")):
            completed.append((row["completed_at_utc"], path, row))
    if not completed:
        raise ValueError("No completed hotel-merge audits found")
    aliases, sources = {}, []
    for _, path, row in sorted(completed):
        aliases.update({str(k): int(v) for k, v in row.get("duplicate_to_canonical", {}).items()})
        for pair in row.get("merge_pairs", []):
            aliases[str(pair["duplicate_id"])] = int(pair["canonical_id"])
        sources.append({**fingerprint(path), "completed_at_utc": row["completed_at_utc"]})
    def resolve(hotel):
        seen = set()
        while str(hotel) in aliases:
            if hotel in seen:
                raise ValueError("Cyclic historical hotel aliases")
            seen.add(hotel)
            hotel = aliases[str(hotel)]
        return hotel
    aliases = {k: resolve(v) for k, v in aliases.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"aliases": aliases, "sources": sources,
        "policy": "Completed hotel-merge audits from the preserved OpenHotels curation; transitive closure applied."}, indent=2) + "\n")
    print(f"Exported {len(aliases):,} aliases from {len(sources)} completed audits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sql = sub.add_parser("sql")
    sql.add_argument("--source", type=Path, required=True)
    sql.add_argument("--output", type=Path, required=True)
    oh = sub.add_parser("openhotels")
    oh.add_argument("--dataset", type=Path, required=True)
    oh.add_argument("--release", type=Path, required=True)
    oh.add_argument("--output", type=Path, required=True)
    aliases = sub.add_parser("aliases")
    aliases.add_argument("--audit-root", type=Path, required=True)
    aliases.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sql":
        export_sql(args.source, args.output)
    elif args.command == "openhotels":
        export_openhotels(args.dataset, args.release, args.output)
    else:
        export_aliases(args.audit_root, args.output)


if __name__ == "__main__":
    main()
