# Initial batch-composition screen

The first tuning stage uses recipe 05 (DINOv3 base, 224px, set attention,
source-aware mining, robust augmentation, 16K negative memory). Each trial sees
144,000 sampled hotel episodes. It freezes the backbone for the first 48,000,
then fine-tunes for 96,000. Images per episode vary with the data and gallery cap.

| Trial | Hotels/batch | Gallery cap/hotel | Updates/epoch | Screen updates |
| --- | ---: | ---: | ---: | ---: |
| `p48_k4` | 48 | 4 | 1,000 | 3,000 |
| `p24_k4` | 24 | 4 | 2,000 | 6,000 |
| `p96_k4` | 96 | 4 | 500 | 1,500 |
| `p48_k2` | 48 | 2 | 1,000 | 3,000 |
| `p48_k8` | 48 | 8 | 1,000 | 3,000 |

The complete screen is 720,000 hotel episodes across five trials. All runs use
the same 960,000-episode cosine schedule, pausing after epoch three rather than
shortening the decay schedule. LR warmup spans 24,000 hotel episodes; negative
memory starts contributing after 4,800. Learning rates remain 1e-5 for the
backbone and 1e-4 for the head, with temperature 0.1. Training and evaluation
seeds are explicitly fixed to zero. Each worker uses one GPU and 16 loader
workers. No distributed gradient synchronization or gradient accumulation is used.

Queue capacity (16,384 images) and maximum age (128 optimizer updates) remain
fixed. Queue occupancy/age can therefore differ with batch composition; they
are logged, not assumed equivalent. `train/mining/positive_candidates_mean`
counts eligible fresh same-hotel positives in the destination domain.
`cross_positive_candidates_mean` counts fresh opposite-source positives,
including zero for episodes without them. The memory never supplies positives.
Both counts exclude constituent query assets. `negative_memory_fill_fraction`
and `negative_memory_oldest_age` expose the capacity/expiry interaction.

Every epoch evaluates all 1,000 validation hotel collections against all their
website reference images plus a fixed sample of 10,000 training distractor
hotels with up to four website images each. Paired-single and nested protocols
are also evaluated. `--eval-seed` controls distractors, optional query subsampling,
and bootstrap draws independently of the training seed. It defaults to the
training seed for backward compatibility. Resume rejects changing this protocol.
The test split is not evaluated by the screen.

The summary ranks only completed trials at the same 144,000-episode boundary,
using final-stage hotel-macro hybrid Recall@1. It refuses to rank different
gallery/query fingerprints. Per-run `best.pth` still selects the best validation
checkpoint seen during that trial; `last.pth` is the continuation checkpoint.
Inspect curves, paired uncertainty, image counts and GPU time before promotion.
This screen does not automatically choose a winner or start later search stages.

## Running on gpu3

Use a clean detached checkout so later edits cannot change queued experiments:

```bash
cd /faculty/astylianou/github/multi-view-hybrid-retrieval
SCREEN_CODE=/scratch/astylianou/tcam-tuning-code/batch-screen-20261204
SCREEN_ROOT=/lab/vislab/models/multi-view-hybrid/output/tuning/batch-screen-20261204
git worktree add --detach "$SCREEN_CODE" HEAD
export PYTHONPATH=/scratch/astylianou/tcam-model-deps/tensorboard-2.20.0:/scratch/astylianou/tcam-model-deps/timm-1.0.22
export MKL_THREADING_LAYER=GNU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
RETRIEVAL_PY=/scratch/astylianou/conda-envs/multi-view-hybrid/bin/python
"$RETRIEVAL_PY" "$SCREEN_CODE/scripts/run_tcam_batch_screen.py" prepare --root "$SCREEN_ROOT"
```

`prepare` refuses to overwrite an existing screen. It records the code commit,
budget and concrete configurations in `manifest.json` and `configs/*.json`.
Run these two workers in separate durable tmux sessions with the exports above
explicitly supplied to each session:

```bash
"$RETRIEVAL_PY" -u "$SCREEN_CODE/scripts/run_tcam_batch_screen.py" worker --root "$SCREEN_ROOT" --gpu 0
"$RETRIEVAL_PY" -u "$SCREEN_CODE/scripts/run_tcam_batch_screen.py" worker --root "$SCREEN_ROOT" --gpu 1
```

Workers claim trials with file locks, run one child at a time, and take the next
available trial when finished. Failed trials retain their logs and status;
other trials continue. Workers do not silently change batch size after a failure.
A restarted worker resumes an interrupted trial from `last.pth` when available.
An interrupted trial without a checkpoint is retained and marked failed.
Completed and failed trials are skipped; reruns should use a fresh screen root.

Inspect progress and refresh the summary:

```bash
"$RETRIEVAL_PY" "$SCREEN_CODE/scripts/run_tcam_batch_screen.py" status --root "$SCREEN_ROOT"
```

Each trial has `status.json`, `process.log`, `retrieval.log`, TensorBoard events,
epoch validation reports, and best/last checkpoints under `trials/TRIAL/`.
`summary.json` is regenerated when a trial finishes and by the status command.
Point TensorBoard at `SCREEN_ROOT/trials`; see the model guide for SSH forwarding.

## Capacity checks

Real-data pretrained DINOv3 tests passed three frozen and three unfrozen updates
with a full 16K memory for both larger candidates. Observed peak allocated memory
was 44.80 GiB for P=96/K=4 and 38.46 GiB for P=48/K=8 on A100 80GB GPUs.
Memory was prefilled by repeating actual gallery descriptors; these are capacity
checks, not retrieval-quality results. View counts were sampled, so these are
not worst-case bounds. Invariance and finite-parameter checks also passed.
