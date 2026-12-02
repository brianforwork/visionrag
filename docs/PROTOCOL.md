# VisionRAG experimental protocol

The primary question is whether mined hard negatives improve held-out page-level
Recall@5 over ordinary in-batch contrastive training of MiniLM. The core result
is hard minus standard. Random-negative training distinguishes harder negatives
from the addition of more candidate pages. A visual reference is optional and
must not delay the controlled text experiment.

## Data

Use only the synthetic energy slice of `vidore/colpali_train_set` for development
and `vidore/syntheticDocQA_energy_test` for held-out evaluation. The publisher
states that synthetic data is released without usage restrictions. The separate
test dataset card declares MIT. Retain source URLs, exact repository revisions,
and the manifest; this is the publisher's permission statement, not a warranty
about every underlying crawled document. Do not redistribute page images in
the code repository.

Sources:
- https://huggingface.co/datasets/vidore/colpali_train_set#license
- https://huggingface.co/datasets/vidore/syntheticDocQA_energy_test
- https://arxiv.org/abs/2407.01449

The importer reads only page pixels and queries. Answers and question-generation
prompts never become page text. OCR is cached by image pixels/backend. Documents
sharing exact normalized OCR text or exact decoded image pixels are grouped
before the development split. Documents/content also found in the official test
set are removed from development. Duplicate normalized query text across train
and validation is discarded; test query text is protected from development.
Near-duplicate detection is not guaranteed: include a manual cross-split review.

The initial query caps are 2000/300/500. Actual counts may be smaller after
deduplication, because caps are applied after splitting independent documents.
Increase scan limits if necessary, recording every changed manifest. Keep all
scanned usable pages in their split as distractors, including pages without a
selected query. Report the exact retrieval pool size, not just query count.
Streaming the mixed repository may still transfer substantial parquet data.

## Models and controls

- A: frozen pretrained `all-MiniLM-L6-v2`.
- B: query-positive contrastive training with in-batch negatives.
- C: identical query-positive batches plus one mined incorrect page per query.
- R: identical query-positive batches plus one uniformly sampled incorrect page.

The fixed miner is pretrained A. This is the proposal's pre-mining fallback;
it removes a dependency on a seed-specific B checkpoint and enables the same
negative list across seeds. The CLI also supports mining from a saved checkpoint
for an explicitly separate experiment. Never mix mining policies in one comparison.
Mining uses training pages only and excludes the full known relevant documents.
This reduces false negatives but does not certify that the remaining pages are
irrelevant. Random and hard lists use the same eligible page set.

All trained variants start from the identical pinned encoder. Match the seed,
query batch sequence, optimizer, learning rate, scheduler, training steps,
query-positive exposures, text length, and evaluation pool. There is no gradient
accumulation: the configured batch is the actual contrastive batch. Additional
negative pages increase FLOPs and may change candidate counts after deduplication.
Report measured time and exposure counts, and describe this as matched
optimization steps/query exposures rather than exactly equal GPU cost.

Multiple relevant labels for one normalized query are unioned within each split.
Training uses the first stable positive and masks other known positives from the
denominator. In-batch pages with unknown relevance can still be false negatives.
Duplicate candidate IDs are embedded once per step. The custom loss is cosine
cross-entropy divided by temperature, the basic MultipleNegativesRankingLoss
formulation, with explicit known-positive masking. Unit tests exercise the mask.

The default 256-token limit follows this MiniLM sentence encoder's page-text
truncation policy. It can omit relevant content on long pages. Use the same limit
for every method, report this limitation, and treat chunking as a separate future
ablation rather than silently changing page representation midway.

Model and loss references:
- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss

## Validation and final evaluation

Use validation for configuration choices. Freeze the config and negative policy
before final test evaluation. The suite defaults to validation. The test set is
not used for training, mining, early stopping, or choosing successful seeds.
Use three seeds (42, 43, 44) for B/C/R when feasible. Fixed-step training avoids
choosing different checkpoint steps for different variants. Record deviations.

Recall@5 is the fraction of labeled relevant pages found in the top five,
averaged over queries. Hit@5 is also reported: on single-positive queries the
two coincide. MRR@10 uses the first labeled relevant hit. Exact cosine search
uses normalized embeddings; ties use sorted page IDs. Candidate pools are
split-specific and identical across methods. A matching fingerprint is required
by comparison code.

Latency includes batch-one query tokenization/encoding and exact CPU page search,
after warmup, excluding page indexing. The GPU-to-CPU embedding copy synchronizes
query inference. Page-cache hit and index time are logged separately. Do not
compare cached index time with uncached time as a model speedup.

The report command produces paired document-cluster bootstrap intervals for
each run comparison. Queries sharing relevant documents are grouped. With few
documents these intervals are unstable; report group counts. These intervals
measure test-document sampling uncertainty conditional on trained runs, not
training-seed uncertainty. The suite separately reports mean/sample standard
deviation over training seeds. The frozen A result is evaluated once, not counted
as multiple independent experiments.

## Human audits and falsification

Review the 50 sampled hard negatives in `negative_audit.csv`. Mark whether the
page actually answers the query, and record reasoning. This file starts blank;
no manual review is claimed by generating it. If false negatives are common,
change the training-only mining policy and rerun all affected comparisons with
new output directories; preserve the original evidence.

Review 40 sampled evaluation queries with `audit`. Inspect images and text,
check relevance and extraction quality, and mark page kind (`text`, `table`,
`figure`, or `mixed`). Page kinds default to `unknown`; the code does not invent
visual labels. For slice results, apply reviewed labels through the annotation
command and re-evaluate all methods on the newly fingerprinted data. Do not
use evaluation errors to tune a model and still call that same set untouched.

The hypothesis is unsupported if C does not improve test Recall@5 over B, or
if the improvement is not robust to seed variation or relevance audit. Report
small/uncertain changes honestly. Synthetic fixture metrics are never evidence
for the research question.

## Reproducibility

Retain dataset/model revisions, configs, run manifests, source hashes, resolved
dependencies, hardware, seeds, elapsed times, checkpoint state, per-query ranks,
audit records, and plots. Checkpoints include optimizer, scheduler and random
states and are written atomically. SIGTERM/SIGINT/SIGUSR1 request a checkpoint
after the current step. Exact recovery is tested on CPU; cross-device and GPU
bitwise equivalence is not guaranteed. Back up important results off the cluster.
