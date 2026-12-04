# Full TraffickCam data pipeline

The pipeline prepares a reproducible index of `/scratch/tcam_images_full`,
then loads source-balanced retrieval episodes without scanning directories or
parsing metadata during training. Model architecture and training schedules
are deliberately independent of this data layer.

## Prepared gpu3 snapshot (December 4, 2026)

The verified index is `/scratch/astylianou/tcam-retrieval-v1/index-v2`.
Its manifest SHA256 is
`767fa3edd7a97db13bc56123cea6da6b8d6e0e70e027fdc6682fd3a9e4765459`.

| Split | Hotels | App images | Website images | Total images |
| --- | ---: | ---: | ---: | ---: |
| Train | 357,483 | 387,094 | 7,061,241 | 7,448,335 |
| Validation | 1,000 | 12,484 | 20,250 | 32,734 |
| Test | 2,000 | 22,830 | 38,335 | 61,165 |

Of the training hotels, 354,011 have enough images to form retrieval episodes;
3,472 singletons remain indexed for other uses. The holdouts reserve about 8.4%
of app photos and 0.8% of website photos, keeping 98.8% of all retained images
in training. There were 25,369 hotels eligible for the cross-source multi-view
holdouts before selecting the 3,000 held-out hotels.

The original directory has 8,066,080 files. Preparation reports 522,128 files
without metadata in the newer database export; none were recovered from the
January 2024 export either. These files remain excluded. Another 542 files have
unknown Bulk Upload provenance. The full header audit of the initial retained
index found 255 unreadable files in 82 seconds using 16 processes. Their IDs
are explicitly excluded. Three hotel IDs (203019, 693052, 693053) are quarantined
because the completed merge audit and later release mapping disagree. The
initial index and every audit input are preserved beside the final index.

OpenHotels contributes 390,508 retained curated images, including **68,674
additional asset IDs** absent from the original full directory. Overlapping
assets are represented only once. The default held-out protocols select 1,000
validation collections (3,853 constituent photos) and 2,000 test collections
(7,714 constituent photos), with separate paired single-image views.

The final complete index check passed, the trainer/evaluator GPU smoke test
passed, and all **62 unit tests** passed. GPU 0 loader measurements used 48
hotels per batch, 224-pixel inputs, 64 warmup batches, and 256 measured batches
(70,251 processed images per configuration):

| Decoder | Workers | Images/second |
| --- | ---: | ---: |
| Full JPEG decode | 16 | 745 |
| Scaled JPEG decode | 16 | 1,949 |
| Scaled JPEG decode | 32 | 3,152 |

These are loader-only warm-run observations; the OS file cache was not flushed
between runs. They include transfer, normalization, and batch integrity checks,
and exclude model compute. Query episodes were exactly 50/50 app/website;
actual images were 46.9% app and 53.1% website, with a cross-source positive in
66.5% of episodes. Reports are saved under
`/scratch/astylianou/tcam-retrieval-v1/benchmarks/final-sustained-*.json`.

## Splits and what they measure

The default reserves **1,000 validation hotels and 2,000 test hotels**. All other
retained hotels belong to train. A holdout hotel must have at least one
multi-image TraffickCam session and one website image. Selection is seeded and
stratified by the logarithm of each source's image count. The manifest records
the exact populations and source counts. Change these sizes before an
experiment by building a new index; never edit a finalized split in place.

These are hotel-disjoint tests of app-photo queries against website reference
images. A held-out hotel still needs reference images at evaluation time;
none of its images may enter any stage of model training. The populations
represent hotels with both domains and multi-image app sessions, not every
hotel in the corpus. Default evaluation uses a fixed collection per hotel,
preventing prolific uploaders from dominating the query count. Report
hotel-macro results if evaluating multiple collections per hotel.

The inherited epoch-30 model already trained on OpenHotels hotel identities.
Initializing from that model would invalidate a claim of entirely unseen
hotels for overlapping new holdouts. For a clean generalization experiment,
start with generic pretrained weights and enforce these splits in **all**
hotel-specific pretraining/fine-tuning stages. Model choice comes next.

`TcamQueryDataset` supports:

- `multi`: fixed multi-image app queries, up to four photos.
- `single-paired`: each constituent photo of exactly those selected collections.
- `single-all`: all app photos at the held-out hotels, a different query population.

`TcamGalleryDataset` includes website images from the chosen held-out split.
`include_train_distractors=True` adds training-hotels' website reference images
without mixing validation and test hotels. Report the gallery population and
image/hotel counts with every score.

## Identity, provenance, and OpenHotels

Preparation joins image filenames to the January 7, 2026 database snapshot by
original asset ID. Directory names are physical paths, not authoritative labels
when a hotel assignment has changed. Source methods come from the dump:
Application (1) is TraffickCam; Foursquare (2–26), Expedia (27, 28, 30), and
Booking.com (31) are website sources. Bulk Upload (29) has unknown provenance
and is excluded, with its count reported. Trashed and unrecognized records are
also excluded. Review status alone is not used to discard otherwise valid rows.

OpenHotels integration is optional but identity-aware. Its public hotel IDs
are **not** raw TraffickCam hotel IDs. `export_tcam_metadata.py openhotels`
reconstructs both original asset IDs and hotel IDs from the preserved release
build files. The gallery is merged once per asset, preferring its curated
image representation. New gallery assets are added. Official room/object test
asset IDs, including any duplicate URLs under other IDs, remain reserved even
when their originals occur in the larger corpus. Ambiguous hotel mappings stop
preparation rather than silently mixing identities. Source metadata and final
NumPy tables have SHA256 fingerprints in `manifest.json`.
Reserving asset IDs does not recreate the original release's visit/time-gap
protocol across all extra corpus images; the new hotel-disjoint tests are the
primary generalization assessment.

Duplicate URLs within a hotel are reduced to one record. URLs shared across
different hotels are excluded as ambiguous. This is an asset/URL audit, not a
full pixel or perceptual duplicate audit of millions of files. Near-duplicates,
alternate URLs, and unrecorded hotel aliases may still need investigation.

Completed hotel-merge audits can additionally be supplied with `--hotel-aliases`.
They prevent known duplicate hotel IDs from crossing split boundaries even when
their images were not selected for OpenHotels. A conflict between this historical
mapping and the release's asset identities quarantines the involved hotels;
the manifest records the IDs and conflicting targets for review.

App groups use hotel, nonempty normalized room, and consecutive upload times
separated by at most 30 minutes. Missing room/time data yields singleton groups.
These are conservative metadata sessions, not independently verified rooms or
upload IDs. Website photos default to single-image queries because their room
coherence is unknown. `website_query_views > 1` explicitly opts into same-hotel
website collections without a room-coherence guarantee.

## Training sampling and batch contract

By default each batch has 48 distinct hotels, with 50% app query episodes and
50% website query episodes. Half of the requests are reserved for hotels with
both sources; the remaining requests sample the appropriate source's full
eligible hotel pool. This keeps single-source hotels available while ensuring
cross-source learning. `app_fraction` and `paired_fraction` are configurable.
An epoch is a configured episode budget, not an exhaustive pass over images.

App queries sample 1–4 distinct images from one session, preferring sessions
with at least two. Positives prioritize the opposite source, then another
session, then other non-query photos. No query asset can be its own positive.
Hotels with only one retained image cannot produce a metric-learning episode;
they remain in the index and can serve as distractors or a later classification
dataset. Source quotas apply to **query episodes**; variable query/positive
counts mean the overall image ratio is not exactly 50/50. Benchmarks report
both episode and image ratios, plus cross-source-positive coverage.

The CPU loader returns padded uint8 images, masks, contiguous training class
labels, source IDs, original asset IDs, and original hotel IDs. Wrap it in
`DevicePrefetcher` before passing it to a model/trainer. The wrapper transfers
and normalizes to float32 using ImageNet mean/std. It overlaps CUDA transfers
with compute and also supports CPU and MPS consumers. The existing
`RetrievalTrainer` and `RetrievalEvaluator` dictionary interfaces are supported.
Normalization mean/std can be supplied to the wrapper for another backbone.
The training factory defaults to up to 32 workers, capped by available CPU
affinity. Set `workers` explicitly when sharing CPU resources across GPU jobs.

## Performance choices

- Compact numeric, read-only memory maps replace millions of Python metadata
  dictionaries. Spawn workers reopen these maps; fork workers share them.
- Sampling uses precomputed per-hotel/source/session ranges.
- Persistent workers, limited worker threads, pinned memory, and bounded
  prefetching avoid repeated startup and excessive queued batches.
- Workers decode and resize to uint8, reducing queue and transfer sizes by 4×
  relative to float32. Normalization happens once on the consumer device.
- `pil-draft` uses JPEG scaled decoding at at least twice the resize target
  before the final bilinear resize and crop. It avoids materializing full
  phone-resolution pixels. It is an approximation to full-resolution decoding;
  `pil` disables it and is the evaluation default. Both honor EXIF orientation.
- No second copy of the multi-terabyte image corpus is required.

Corrupt images fail with their paths instead of silently substituting another
hotel or changing the sampling distribution. A full decode audit is distinct
from metadata indexing and the sampled benchmark checks.

`scripts/audit_tcam_images.py` audits a prepared index with parallel processes.
Header mode checks JPEG signatures and recognizes other image formats; it catches
empty/HTML/XML downloads without decoding every image. `--mode decode` performs
a full decode audit when needed. Feed the resulting JSON to the next index build
with `--exclude-images`; this preserves an explicit reproducible exclusion list.

## Preparing a new immutable index

Use the existing environment on gpu3:

```bash
cd /faculty/astylianou/github/multi-view-hybrid-retrieval
export PYTHON_BIN=/scratch/astylianou/conda-envs/multi-view-hybrid/bin/python
export MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
```

The MKL setting is needed by this Conda environment's spawned workers because
PyTorch loads GNU OpenMP. It is local to the launched process.

First export metadata on the machine containing the source snapshots:

```bash
python3 scripts/export_tcam_metadata.py sql \
  --source /path/to/tcam_db_010726.sql.gz --output /path/to/tcam_metadata.csv.gz
python3 scripts/export_tcam_metadata.py openhotels \
  --dataset /path/to/paper_dataset_largest_recent_queries_all_gallery \
  --release /path/to/openhotels-updated-hf-release \
  --output /path/to/openhotels_identity.csv.gz
python3 scripts/export_tcam_metadata.py aliases \
  --audit-root /path/to/review_outputs/hashes \
  --output /path/to/verified_hotel_aliases.json
```

Copy those reduced metadata files and their JSON provenance reports to gpu3.
Then scan once and build:

```bash
"$PYTHON_BIN" scripts/prepare_tcam_index.py scan \
  --image-root /scratch/tcam_images_full \
  --output /scratch/astylianou/tcam-retrieval-v1/index --workers 12
"$PYTHON_BIN" scripts/prepare_tcam_index.py build \
  --image-root /scratch/tcam_images_full \
  --output /scratch/astylianou/tcam-retrieval-v1/index \
  --metadata /scratch/astylianou/tcam-retrieval-v1/preparation/tcam_metadata.csv.gz \
  --openhotels-map /scratch/astylianou/tcam-retrieval-v1/preparation/openhotels_identity.csv.gz \
  --openhotels-root /scratch/OpenHotels-Updated \
  --val-hotels 1000 --test-hotels 2000 --seed 20261204
```

Omit both OpenHotels arguments for a corpus-only experiment. Such an experiment
does not automatically reserve the original OpenHotels test assets; provide
the identity map when preserving that benchmark matters. Index configuration
and filtered counts live in the output manifest. Parsed metadata is cached
with an input-hash key to make subsequent split preparation faster.

Before freezing the training index, audit image headers:

```bash
"$PYTHON_BIN" scripts/audit_tcam_images.py \
  --index /scratch/astylianou/tcam-retrieval-v1/index --workers 16 \
  --output /scratch/astylianou/tcam-retrieval-v1/preparation/image_header_audit.json
```

Build a separate final directory using the same inventory and the audit/alias
inputs. On gpu3 the final directory is `index-v2`; the initial `index` is retained
as the audited input. The additional build arguments are:

```bash
--hotel-aliases /scratch/astylianou/tcam-retrieval-v1/preparation/verified_hotel_aliases.json \
--exclude-images /scratch/astylianou/tcam-retrieval-v1/preparation/image_header_audit.json
```

## Loading and checking

```python
from datasets import build_tcam_train_loader, DevicePrefetcher

loader = build_tcam_train_loader(
    "/scratch/astylianou/tcam-retrieval-v1/index-v2",
    hotels_per_batch=48, workers=32, prefetch_factor=2,
    app_fraction=0.5, paired_fraction=0.5,
)
loader.batch_sampler.set_epoch(0)
for batch in DevicePrefetcher(loader, "cuda:0"):
    # query_images: [B,V,3,224,224], gallery_images: [B,P,3,224,224]
    # query_mask / gallery_mask mark real images; labels support EPSHN mining.
    pass
```

Benchmark separately from model training and select a free physical GPU:

```bash
CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" scripts/benchmark_tcam_loader.py \
  --index /scratch/astylianou/tcam-retrieval-v1/index-v2 \
  --workers 32 --decoder pil-draft --warmup 64 --batches 256 \
  --output /scratch/astylianou/tcam-retrieval-v1/benchmarks/draft-workers32.json
CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" scripts/smoke_test_tcam.py \
  --index /scratch/astylianou/tcam-retrieval-v1/index-v2
"$PYTHON_BIN" -m unittest discover -s tests -v
"$PYTHON_BIN" scripts/check_tcam_index.py \
  --index /scratch/astylianou/tcam-retrieval-v1/index-v2
```

The benchmark includes real decoding, transforms, collation, transfer,
normalization, and sampled identity/finite-value checks. It excludes model
compute and reports warm-cache throughput, not a full-training speed estimate.
Use the same seed and image size when comparing worker counts or decoders.
