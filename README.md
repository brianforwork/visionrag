# VisionRAG

Repository: https://github.com/brianforwork/visionrag

Test whether hard-negative contrastive fine-tuning improves page-level text
retrieval on visually rich documents. The main comparison is standard in-batch
training versus the same query batches with mined incorrect pages. Pretrained
MiniLM and random-negative training provide additional controls.

## Completed results and final report

The full GAIVI experiment and first qualitative review are complete. This project
evaluates **text-only page retrieval**, not generated answers or a visual encoder.

| Method | Test Recall@5 | MRR@10 |
| --- | ---: | ---: |
| Pretrained MiniLM | 76.00% (fixed) | 0.6582 (fixed) |
| Standard training | 81.00% +/- 1.00 pp | 0.7061 +/- 0.0112 |
| Hard negatives | 79.00% +/- 1.00 pp | 0.7157 +/- 0.0013 |
| Random negatives | 80.67% +/- 0.58 pp | 0.7175 +/- 0.0116 |

Trained entries are mean +/- sample SD across seeds 42, 43 and 44, using the same
100 test questions and 971 candidate pages. Pretrained was evaluated once.
Hard minus standard Recall@5 is -3/-2/-1 percentage points; all three paired
document-bootstrap 95% intervals include zero. **No Recall@5 benefit from hard
negatives was demonstrated in this setting.** This does not establish harm or
imply that hard negatives never help.

- [Final six-page PDF report](output/pdf/visionrag_final_report.pdf)
- [Results and evidence guide](results/README.md)
- [Full protocol and limitations](docs/PROTOCOL.md)
- [Speaker notes and editable presentation content](presentation/content.json)

Check the released rankings, aggregates, matched query batches and export hashes
with Python alone; no model, dataset download or GPU is needed:

```bash
python3 scripts/verify_release.py
```

The repository includes code, configs, Slurm scripts, tests, compact run logs,
rankings and review records. Dataset page images, full OCR text, caches, local
environments and model weights are excluded. Large trained checkpoints were
retained on GAIVI and are not downloadable from this repository.

## Start here

Run commands from this directory. Python 3.10–3.12 is supported. The local
environment was built with Python 3.12 on Apple Silicon. The final Linux/CUDA
experiment ran on GAIVI GPU42 with a 24 GB NVIDIA Titan RTX and Python 3.11.18.

```bash
bash scripts/setup.sh
source .venv/bin/activate
source scripts/env.sh
python -m pytest -q
python -m visionrag smoke --output runs/smoke-001
```

The smoke command downloads the pinned MiniLM encoder on its first run, generates
an engineering fixture, mines negatives, trains all three variants for two steps,
evaluates them, and exports a comparison/plot. Internet and model download time
are excluded from any promise about startup speed. All fixture results carry
`purpose=smoke_test_only`; never put those scores in research results.

For a cached local encoder and completely offline smoke test:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m visionrag smoke \
  --output runs/offline-smoke-001 --model-path .cache/minilm
```

## Prepare real data

The default importer selects only the publisher-permitted synthetic energy pages
from the mixed ColPali training set and uses the separate ViDoRe energy test set.
See [the protocol](docs/PROTOCOL.md) for source statements and limitations.

On macOS, install the native OCR adapter:

```bash
python -m pip install -e '.[macos]'
python -m visionrag prepare-vidore --output data/energy --ocr macos
```

On Linux, first make Tesseract and its English language data available in your
user environment (for example through an existing Conda installation), then:

```bash
python -m visionrag prepare-vidore --output data/energy --ocr tesseract
```

For parallel Linux OCR, add `--workers 8` and set `OMP_THREAD_LIMIT=1` and
`OMP_NUM_THREADS=1`. Allocate at least one CPU per worker. The GAIVI preparation
script requests 32 CPUs and sets these limits automatically. It processes
multiple pages concurrently, reuses existing Tesseract OCR cache entries, bounds
the pending queue, and preserves source ordering for deterministic dataset splits.
macOS Vision remains single-worker. Download or storage bottlenecks can still
limit the speedup; eight workers do not guarantee an eightfold improvement.

Do not use sudo on GAIVI. Its environment must be checked before selecting an
OCR installation method. OCR is cached and can be rerun after an interrupted
import. The importer resolves and records immutable dataset revisions; pass
`--train-revision SHA --test-revision SHA` to reproduce the source snapshot.

The default scan limits are 12,000 accepted training query rows and 1,000 test
rows. Streaming still reads the mixed repository's parquet shards and can
transfer substantial data. These are scan limits, not promises about final
usable examples. Final query caps are 2,000/300/500 after document grouping;
inspect actual counts and increase scan limits if necessary. All usable scanned
pages remain in each split's retrieval pool as distractors. Tiny sample results
are integration evidence only, especially when the page pool is smaller than k.

```bash
python -m visionrag validate --data data/energy
```

The data directory contains `pages.jsonl`, `queries.jsonl`, `manifest.json`, and
page images. JSON records are documented in [DATA_FORMAT.md](docs/DATA_FORMAT.md).
Local PDFs with query labels are also supported:

```bash
python -m visionrag prepare-local --spec /path/to/local-spec.json --output data/local
```

## Run the experiment

Start with the pilot configuration: 50 optimizer steps, actual query batch 8,
one seed. Full uses 250 steps and seeds 42/43/44. Both use identical initial
weights and fixed pretrained mining. Use validation while developing:

```bash
python -m visionrag suite --data data/energy --config configs/pilot.json \
  --output runs/pilot-validation --split validation --device cpu
```

This runs A once and B/C/random for each seed, verifies matching query batches,
and writes per-run metrics, rankings, training logs, checkpoints, comparison
tables/plots, bootstrap intervals, and seed aggregates. Repeating the exact
command resumes compatible checkpoints and reuses completed stages. Use a new
output directory whenever config, data, split, or device changes.

Individual stages are available for debugging:

```bash
python -m visionrag evaluate --data data/energy --output runs/A-validation
python -m visionrag mine --data data/energy --output runs/mined
python -m visionrag train --data data/energy --variant standard --output runs/B
python -m visionrag train --data data/energy --variant hard --negatives runs/mined --output runs/C
python -m visionrag train --data data/energy --variant random --negatives runs/mined --output runs/R
python -m visionrag evaluate --data data/energy --checkpoint runs/B/model --output runs/B-validation
```

Both `mine` and `evaluate` accept `--checkpoint`. The default fixed pretrained
miner is intentional; do not mix its results with negatives mined from B without
documenting a separate experiment. For a single interrupted run, repeat its
training command with `--resume`. Never load pickle checkpoints from untrusted
sources. A preemption interrupt exits with code 75 after saving progress.

Freeze the final configuration before test evaluation. Evaluate every saved
checkpoint, aggregate seeds, and generate the evaluation audit without retraining:

```bash
python -m visionrag finalize --data data/energy --trained-suite runs/full-validation \
  --output runs/final-test --device cuda
```

You can also evaluate individual trained checkpoints directly:

```bash
python -m visionrag evaluate --data data/energy --config configs/full.json \
  --checkpoint runs/full-validation/hard-42/model --split test --device cuda \
  --output runs/test/hard-42
```

Repeat for A, B, C, and random at every trained seed. The `suite --split test`
alternative builds a new suite and trains new runs; evaluating existing models
is preferable when they were already frozen during validation.

## Audit and compare

Mining creates a 50-row `negative_audit.csv` for human relevance inspection.
Export a 40-query evaluation sample with page images and text:

```bash
python -m visionrag audit --data data/energy --evaluation runs/B-validation \
  --output runs/evaluation_audit.csv
python -m visionrag compare --data data/energy --evaluation standard=runs/B-validation \
  --evaluation hard=runs/C-validation --output runs/comparison
```

The first comparison label is the reference, so the example reports hard minus
standard. `compare` rejects different data/pools/query sets/text-length policies.
Recall@5 and Hit@5 are separate metrics for queries with multiple relevant pages.
Bootstrap intervals resample document groups; seed variability is reported
separately in suite summaries. Do not treat repeated frozen baseline entries as
independent runs.

Audit fields are intentionally blank until reviewed. Page kind defaults to
unknown. Completed audit labels can be applied to a new dataset copy:

```bash
python -m visionrag annotate --data data/energy --audit-csv runs/evaluation_audit.csv \
  --output data/energy-annotated
```

Re-evaluate the same frozen models on the annotated dataset for slice metrics.
Only annotated pages contribute to known slices; report their sample sizes.
Do not revise labels to make a method look better. If a mining policy changes
after training-only audit, preserve old outputs and rerun the controlled models.

## Reproduce the frozen full experiment

Use the exact source revisions and the Linux Tesseract backend for the recorded
protocol. Tesseract/decoder version differences can affect OCR and data identity;
compare the generated manifest with `results/data_manifest.json`.

```bash
python -m visionrag prepare-vidore --output data/energy-full --ocr tesseract \
  --workers 32 --train-cap 2000 --validation-cap 300 --test-cap 500 \
  --train-revision e13d3594064836f7fd69fad7e3d2b51065b335c7 \
  --test-revision a2f2f358463b03b84506849460ab5094a358526c
python -m visionrag validate --data data/energy-full
python -m visionrag suite --data data/energy-full --config configs/full.json \
  --output runs/reproduction-validation --split validation --device cuda
python -m visionrag finalize --data data/energy-full \
  --trained-suite runs/reproduction-validation --output runs/reproduction-test --device cuda
```

Allocate 32 CPUs for the OCR command or reduce `--workers` to the CPUs available.
The test cap is an upper bound; the source contains only 100 annotated questions.
The original training-source digest is preserved in the run records; packaging
and report scripts were added after the experiment and are not the original
training commit. See the evidence export manifest for original and public-copy
hashes and the limited path/text transformations.

To rebuild the report, install its small separate dependency set:

```bash
python -m pip install -r requirements-report.txt
python scripts/build_report.py
```

## GAIVI execution

All code can be prepared locally. After access is approved, follow
[GAIVI.md](docs/GAIVI.md). Setup, OCR, the GPU smoke test, pilot, full training and
final test evaluation completed for the reported experiment. Queue availability
and account configuration still need checking for a new execution.

## Outputs and limitations

- `run.json`: training configuration, seed, source hash, data identity, batch
  sequence hash, device, exposure count, measured elapsed time and final loss.
- `checkpoint.pt`: model, optimizer, scheduler, progress and random states.
- `metrics.json` and `per_query.jsonl`: fixed-pool retrieval evidence and latency.
- `comparison-*/results.csv`, `comparisons.json`, `recall_at_5.png`: comparisons.
- `summary.json`: suite results and seed variability.

The encoder uses only the first 256 tokens per page in full/pilot runs. OCR and
truncation can lose figure/table information. Explicit negatives increase compute
despite matched steps. True relevance can be incomplete. These are experimental
limitations to measure and discuss. The optional visual reference is not included
in the required text experiment and is not implemented in this initial version.

See [STATUS.md](docs/STATUS.md) for experiment status and interpretation limits.
