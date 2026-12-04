# Source-aware multi-image retrieval

`tcam_main.py` implements the next model experiments on the frozen
`/scratch/astylianou/tcam-retrieval-v1/index-v2` hotel splits. It trains on
the full indexed corpus, including the identity-reconciled OpenHotels gallery.
See [data preparation and splits](tcam_data_pipeline.md) for the population,
exclusions, source definitions, and audit limits.

The historical `retrieval_main.py`, `MultiImageHybrid`, pinned environment,
checkpoints and ONNX model remain available. The new entry point supports the
old architecture as a control, but does not initialize from the old hotel-trained
checkpoint: overlapping held-out hotel identities would compromise the new
generalization experiment.

## Encoder and fusion

The default encoder is the pretrained `vit_base_patch16_dinov3.lvd1689m`
from timm 1.0.22. A small variant is provided as a throughput comparison.
There is one shared encoder for both sources. It encodes only valid images;
padded slots never enter the backbone. The retrieval head is LayerNorm followed
by a 512-dimensional linear projection and L2 normalization. No hotel-class
classifier or classification warm-start is required.

`--fusion mean` normalizes the mean of the individual descriptors.
`--fusion attention` adds a small set transformer: two layers, eight heads,
512-dimensional features and a 1024-dimensional MLP. Each image contributes
its global feature plus a 2x2 grid of spatially pooled patch features. DINOv3's
CLS/register prefix tokens are excluded from spatial pooling. The region
embeddings are shared across images; there are no view-slot embeddings.
The collection token predicts a residual on the mean individual descriptor.
Both branches return normalized vectors in the same retrieval space.

Fusion has no dropout or image-order positions. Reordering valid images or
changing padding leaves its deterministic output unchanged up to numeric
precision. A singleton collection is explicitly identical to its individual
image descriptor. Gallery extraction skips fusion. Backbone features are
computed once for a collection; there is no second full transformer pass over
concatenated image tokens. Individual descriptors remain available for hybrid
hotel scoring and single-image retrieval.

The new 512-D embeddings require a new gallery index. The historical ONNX
exporter is specific to `MultiImageHybrid`; new-model ONNX/Triton export and
deployment parity should be validated after selecting and training a model.

## Source-aware loss and negative memory

The loader defaults to 48 distinct hotels with 50/50 app/website query episodes.
Half the requests are reserved for hotels with both sources; other requests
retain access to every eligible training hotel. This is a source quota over
episodes, not a promise of equal image counts or complete corpus coverage.

For an episode with an opposite-source positive, Easy Positive mining is
restricted to that destination source for **both positives and negatives**:
app queries match website candidates; website queries match app candidates.
It chooses the most similar valid same-hotel positive within that source.
If no cross-source positive exists, the episode contributes a separately
weighted within-source loss. A query cannot fall back to its easier same-source
positive when an opposite-source positive exists. If a destination has no
different-hotel negative, that query is omitted and the valid fraction is logged.

For both joint and individual branches, losses are averaged within collections,
then equally across available source directions. Cross-source and within-source
episodes are reduced separately. Defaults are:

```text
branch_loss = cross_source_loss + 0.25 * within_source_loss
total_loss  = joint_branch_loss + 0.5 * individual_branch_loss
```

Four-photo app collections therefore do not get four times the individual-loss
weight of one-photo website collections. The control recipe can disable source
constraints and use the original photo-weighted individual loss. Mining uses
FP32 cosine similarities, temperature 0.1, semi-hard negatives with a hardest
negative fallback. `--loss-mode ep` and `ephn` are also available for ablations.

The optional FIFO memory holds 16,384 recent detached gallery descriptors. It
starts contributing after 100 batches, expires entries older than 128 batches,
and can be set to 65,536 entries or disabled with `--queue-size 0`. Only fresh
batch embeddings can be positive targets. Same-hotel entries never become
negatives, and all constituent query asset IDs are excluded from candidates.
Source filtering also applies to memory. Labels use the index's reconciled
hotel identities. Memory, age counters, optimizer, scheduler and RNG states are
saved for epoch-boundary resume. Gradient accumulation is not implemented in
this runner; each batch is one optimizer step.

Logs report cross-source positive availability and actual selected fraction,
valid query fraction, semi-hard availability, memory occupancy, training time,
and peak allocated GPU memory. These make source balance and mining behavior
observable rather than assumed.

## Augmentation and training schedule

`--augmentation robust` adds moderate brightness/exposure, contrast, saturation,
channel-wise white balance, blur, JPEG compression and rectangular occlusion.
Both sources use the same distribution. Operations run after resize/crop on
small RGB images, keep uint8 worker transport, and use episode-local seeded RNG.
`basic` retains crop and horizontal flip for controlled comparisons. Evaluation
uses full JPEG decoding, deterministic resize/center crop, and no augmentation.

The complete recipe samples a singleton with probability 0.25 even from a
multi-image app session, then applies 0.15 independent view dropout while always
retaining at least one photograph. Website queries remain single images because
same-room grouping is uncertain. The initial ablation recipes disable these
changes so their effects can be compared separately.

Defaults are AdamW, head LR 1e-4, backbone LR 1e-5, weight decay 0.05, gradient
norm clipping at 5, BF16 CUDA autocast, and 500-step LR warmup followed by cosine
decay to 1% of the initial LR. The backbone is frozen for one epoch, including
its training-mode state, then fine-tuned. The legacy control does not freeze its
backbone. The fixed default budget is 20 epochs x 1,000 batches x 48 hotel
episodes = 960,000 sampled episodes. An epoch is not a pass through 7.4M images.

## Experiment recipes

All JSON files under `configs/tcam/` supply defaults; command-line options take
precedence. The fully resolved configuration is saved with every run.

| Recipe | Change being examined |
| --- | --- |
| `00_legacy_control.json` | Old architecture, generic weights, new data; unrestricted positives and original view-loss reduction |
| `01_legacy_source_aware.json` | Source-constrained mining and collection/source-balanced reduction |
| `02_dinov3_mean.json` | DINOv3 base shared encoder and normalized descriptor mean |
| `03_dinov3_set.json` | Learned set fusion on the same encoder |
| `04_dinov3_set_memory.json` | Add 16K negative memory |
| `05_dinov3_set_robust.json` | Add robustness augmentation, singleton sampling and view dropout |
| `06_dinov3_set_384.json` | Increase input resolution to 384 |
| `07_dinov3_small.json` | Small encoder with the complete 224-pixel recipe |

The legacy control uses the new runner's AdamW schedule and hotel splits; it is
not a reproduction of the historical classification-plus-SGD experiment.
Recipe 02 changes both backbone and aggregation relative to 01. Comparisons
02/03, 03/04 and 05/06 isolate individual changes; recipe 05 is a robustness
package rather than an isolated augmentation study. Flags permit finer ablations.
Match episode budgets and seed when comparing recipes, report GPU time, then
repeat promising comparisons across seeds. Recipes are implemented experiments,
not evidence of retrieval-quality gains.

## Evaluation and checkpoint selection

Training selects by hotel-macro hybrid-max Recall@1 for held-out validation
TraffickCam queries against website reference photos. The hybrid weight is fixed
at 0.5 by default. Validation contains every held-out website image plus a fixed
seeded sample of 10,000 training distractor hotels with up to four website photos
per distractor. Held-out hotel galleries are never capped. The same gallery is
used across every query protocol and epoch. Use `--distractor-hotels -1
--distractor-images-per-hotel 0` for the complete training distractor gallery.

Reports include:

- Multi-image collection retrieval, joint/per-view/hybrid hotel scoring, and
  direct image-gallery Recall@1/5/10/100.
- Paired individual-photo queries using exactly the constituent photographs
  of the selected multi-image queries, including their own hotel retrieval.
- Nested 1/2/3/4-image queries from one common population of sessions containing
  at least four photos. A full random collection is selected first, then each
  smaller query takes its prefix. These results are separate from the broader
  population of natural 2/3/4-view collections.
- Hotel-cluster bootstrap 95% intervals (1,000 replicates), hotel-macro means,
  and paired bootstrap differences between each nested protocol and one view.
  Individual-photo hits are averaged within collections and then within hotels
  for these macro reports; the existing aggregate image recall remains photo-weighted.
- Exact gallery counts, gallery asset-ID fingerprint, query-path fingerprints,
  query view counts, split, seed, and any diagnostic query cap.

The validation-only selection rule is enforced: `--split test` requires
`--eval-only` and a checkpoint. Training never automatically runs the test split.
The holdouts measure hotels excluded from our hotel-specific training, within
the population having both domains and app multi-image sessions. Public
foundation-model pretraining is not audited for hotel-image overlap.

Run provenance records index and training-class hashes, model initialization
fingerprint, source-file hashes, Git state, library versions, resolved settings,
and normalization. Resume rejects changed data, model, sampling, loss, optimizer,
budget, or gallery-selection settings. Use `--checkpoint` for compatible weights
with a new schedule and output directory; use `--resume` in the original output
directory to preserve optimizer/memory state and the selected best checkpoint.

## Running on gpu3

The old environment remains pinned to timm 0.9.12. The verified newer timm was
installed separately, without replacing that environment:

```bash
ssh gpu3-codex
cd /faculty/astylianou/github/multi-view-hybrid-retrieval
export MKL_THREADING_LAYER=GNU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=/scratch/astylianou/tcam-model-deps/tensorboard-2.20.0:/scratch/astylianou/tcam-model-deps/timm-1.0.22
RETRIEVAL_PY=/scratch/astylianou/conda-envs/multi-view-hybrid/bin/python
```

For a separate fresh environment, install `requirements-tcam.txt` with a suitable
PyTorch CUDA build. Pretrained DINOv3 base weights loaded successfully from the
public timm Hugging Face repository on gpu3. A local backbone file can be passed
with `--pretrained-path`; the new runner does not silently replace unavailable
pretrained weights with random initialization.

## TensorBoard

TensorBoard logging is enabled by default. Each training run writes events to
`OUTPUT/tensorboard`. Use `--tensorboard-dir PATH` to choose a directory,
`--no-tensorboard` to disable it, or `--tensorboard-flush-secs N` to change the
30-second background flush interval. Install `requirements-tcam.txt`; on gpu3
the separate TensorBoard 2.20.0 overlay in the `PYTHONPATH` above supplies the
dependency without changing the historical environment.

All scalar x-axes are **completed optimizer steps**, including validation.
Training loss/mining summaries are averaged over `--log-interval` batches
(20 by default); a partial window is also written at every epoch end. Event
writes are asynchronous. The logger uses existing loss/mining computations,
does not run an extra model forward, and emits scalars and configuration text.

| Tag group | Contents |
| --- | --- |
| `train/loss` | Total, joint and individual losses; unweighted cross-source/within-source components for each branch |
| `train_candidates` | Joint and collection-balanced individual candidate Recall@1; app-to-website and website-to-app joint Recall@1 |
| `train/mining` | Positive/mined-negative/hardest-negative cosine similarity and margins; valid-query and semi-hard fractions; cross-source availability/selection; active memory size |
| `optimizer` | Backbone/head learning rates actually used by the update, gradient norm before clipping, clipping frequency/threshold, and frozen-backbone flag |
| `train/data` | Query/gallery view counts, app query-episode fraction and actual app image fraction |
| `progress` | Epoch, images and episodes processed, unique training hotels seen and hotel coverage fraction |
| `train/performance`, `resources` | Images/episodes per second, epoch/cumulative training time, CUDA peak allocated/reserved memory, main-process peak host memory |
| `val` / `test` | Every image/hotel Recall@1/5/10/100, joint/view/hybrid scores, paired-single and nested protocols, hotel-macro bootstrap means/bounds, paired gains over one view, gallery/query population sizes |
| `val/selection` | Current and best validation hotel-macro hybrid Recall@1 |
| `run/configuration`, `val/protocol` | Resolved hyperparameters, code/data fingerprints, normalization and gallery/query protocol in the Text tab |

Training candidate Recall@1 ranks **eligible batch and memory candidates**.
It checks the hardest permitted negative, not just the semi-hard example used
by the loss. Its changing candidate pool makes it a training diagnostic, not a
substitute for held-out full-gallery retrieval. Raw retrieval recalls and
hotel-macro confidence intervals are logged separately. Loss components are
unweighted; reconstruct the total using the configured within/view weights.
Throughput includes batch loading and training, and excludes validation.
Host-memory telemetry covers the main process, not its loader workers.

Resume restores the global optimizer step and coverage counters. It purges
events **after** the saved checkpoint step, so a crash's uncheckpointed tail
does not appear as duplicate progress. Validation events at the checkpoint
step are retained. When resuming a checkpoint made before coverage logging
existed, those counters start at resume; `progress/coverage_start_step` records
that boundary. Event files are flushed on epoch completion/checkpointing and
closed on both normal completion and exceptions. Standalone evaluations write
to separate `OUTPUT/tensorboard/EVALUATION_TAG` subdirectories by default.

Start TensorBoard on gpu3, using the environment exports above:

```bash
"$RETRIEVAL_PY" -m tensorboard.main \
  --logdir /lab/vislab/models/multi-view-hybrid/output \
  --host 127.0.0.1 --port 6006
```

From the Mac, forward that port:

```bash
ssh -N -L 6006:127.0.0.1:6006 gpu3-codex
```

Open `http://localhost:6006` and select the experiment runs to compare.

## Training and evaluation commands

Launch one selected recipe (this command has not been run as a full experiment):

```bash
CUDA_VISIBLE_DEVICES=0 "$RETRIEVAL_PY" tcam_main.py \
  --config configs/tcam/05_dinov3_set_robust.json \
  --output /lab/vislab/models/multi-view-hybrid/output/tcam-dinov3-set-seed0
```

Resume with the same configuration, budget, output directory, and visible CUDA
device count:

```bash
CUDA_VISIBLE_DEVICES=0 "$RETRIEVAL_PY" tcam_main.py \
  --config configs/tcam/05_dinov3_set_robust.json \
  --output /lab/vislab/models/multi-view-hybrid/output/tcam-dinov3-set-seed0 \
  --resume /lab/vislab/models/multi-view-hybrid/output/tcam-dinov3-set-seed0/last.pth
```

`--stop-after-epoch N` stops at an epoch boundary without shortening the original
LR schedule. Remove that flag when resuming. Exact CPU resume is tested; GPU
kernels may introduce numerical variation. The runner is single-process and
single-device; multiple recipes can run independently on separate GPUs, but
distributed training is not implemented.

Evaluate a selected checkpoint against the complete distractor gallery:

```bash
CUDA_VISIBLE_DEVICES=0 "$RETRIEVAL_PY" tcam_main.py \
  --config configs/tcam/05_dinov3_set_robust.json --eval-only --split test \
  --checkpoint /lab/vislab/models/multi-view-hybrid/output/tcam-dinov3-set-seed0/best.pth \
  --output /lab/vislab/models/multi-view-hybrid/output/tcam-dinov3-set-seed0-test \
  --distractor-hotels -1 --distractor-images-per-hotel 0
```

Exact retrieval scores are chunked. The complete 512-D gallery is much larger
than the historical OpenHotels gallery; `--no-cache-gallery-on-device` bounds
GPU storage at the cost of repeated transfers. CPU extraction still holds the
gallery descriptors in memory. `--embedding-cache` writes extraction artifacts
under the report tag; they are always refreshed, not silently reused.

Full-corpus training has not been started by this implementation task. GPU smoke
tests make a few optimizer updates solely to check mechanics; their retrieval
numbers are not model-quality results.

## Implementation validation (December 4, 2026)

All 90 unit tests pass in both the preserved timm 0.9.12 environment and the
DINOv3-capable timm 1.0.22 overlay, with TensorBoard available in both. This includes legacy-model source-aware
backward, all eight recipes, deterministic augmentation, source masks, queue
expiry/checkpoint state, fusion invariants, bootstrap grouping, exact CPU resume,
actual TensorBoard event contents, crash-tail purging, coverage restoration,
candidate-ranking ties, and cross/within-source loss accounting.

The real-data smoke tests loaded public pretrained weights, ran two frozen and
two unfrozen optimizer updates, and checked finite parameters, image permutation,
padding invariance and singleton identity on A100 80GB GPUs:

| Encoder | Image size | Hotels/batch | Peak allocated GPU memory |
| --- | ---: | ---: | ---: |
| DINOv3 base | 224 | 48 | 22.54 GiB |
| DINOv3 base | 384 | 48 | 63.75 GiB |
| DINOv3 small | 224 | 8 | 2.09 GiB |

These are short mechanical checks with sampled view counts and a 128-entry
negative memory, not worst-case memory bounds or sustained throughput estimates.
The full training recipe uses a 16K memory. Per-source mining was active and the
selected cross-source-positive fraction matched availability in the 48-hotel
checks. These tests do not establish that higher resolution improves recall.

An end-to-end tiny-model CLI run extracted a 20,270-image validation gallery,
evaluated eight diagnostic collections and their paired/nested queries, saved
best/last checkpoints, then resumed through epoch two with the optimizer,
scheduler and memory restored. Standalone checkpoint evaluation also completed
on validation images. The test split was not evaluated. Exact CPU
resume and the original behavior are covered by the unit suite.

The TensorBoard GPU smoke run repeated training and resume on real data, with
loss events at optimizer steps 1–4 and validation events at steps 2 and 4.
Reading the event files verified finite scalars, restored image/hotel coverage,
backbone unfreezing, CUDA memory, confidence intervals and paired-view gains.
Its artifacts are under `tensorboard-cli-smoke/`; the TensorBoard suite logs
are `/scratch/astylianou/tcam-tensorboard-tests.log` and
`/scratch/astylianou/tcam-tensorboard-tests-legacy.log`.

Validation JSON files and diagnostic checkpoints are under
`/scratch/astylianou/tcam-model-validation/` on gpu3; the suite log is
`/scratch/astylianou/tcam-model-tests.log`. No full training run or new deployment
artifact was produced by these checks.
