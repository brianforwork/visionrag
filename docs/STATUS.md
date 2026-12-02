# VisionRAG status after GAIVI experiments

The core experiments, first audit review, final presentation and written PDF
report are complete. Student verification of ambiguous judgments and rehearsal
remain. The release includes compact evidence and reproduction instructions;
the public repository is https://github.com/brianforwork/visionrag.

## Completed work

- Training data: 3,426 pages, 2,000 queries, 553 documents. Validation: 428 pages,
  300 queries, 83 documents. Test: 971 pages, 100 queries, 87 documents.
- The chosen energy test source supplies 100 questions. The proposal's 500-query
  target was revised; do not describe the final test as 500 queries.
- GAIVI setup passed the 15 tests present at transfer time. The later parallel
  importer passed 21 local tests, including serial/parallel equality and cache reuse.
- PyTorch detected an allocated NVIDIA Titan RTX. The real GPU smoke test and
  50-step real-data pilot completed successfully.
- Main training job 653964 completed with exit code 0: three variants times three
  seeds, 250 steps and 2,000 query-positive exposures per run.
- Test output from job 654014 was transferred and recomputed from saved rankings.
  All ten evaluations use the same 100 test queries and 971-page retrieval pool.
  Training batch hashes match across variants within each seed.
- Test Recall@5 means: pretrained 76.00%, standard 81.00%, hard 79.00%, random
  80.67%. Hard-minus-standard differences are -3/-2/-1 percentage points across
  seeds. Per-run document-bootstrap Recall intervals all include zero.
- Hard negatives have slightly higher mean MRR than standard training. This
  metric trade-off does not establish an improvement on the primary Recall metric.

## Audit review

Fifty training-negative queries and forty test queries were reviewed against OCR
text and page images. This is one qualitative review, not independent adjudication.

- Negatives: 42 candidates with no answer found, 7 ambiguous cases, 1 likely
  false negative. Do not report all 8 questionable cases as confirmed false negatives.
- Evaluation: all 40 labeled pages were judged relevant; the sample covers 36
  distinct pages. Extraction judgments: 16 readable, 23 with structural/layout
  loss, and 1 severely corrupted rotated-table page. This is not a measured OCR
  character error rate.
- Query-weighted page types: 21 text, 8 table, 3 figure, 8 mixed. Slice results
  describe only the 40-query sample and must not be presented as full-test results.
- 733 of 971 candidate test pages exceed 256 tokens. Full text is stored, but only
  the prefix is encoded. This does not imply that 75% of queries lost their answers.
- Post-hoc exclusion of the single audited severely corrupted-page query leaves
  standard at 81.82% and hard at 79.80% Recall@5 on 99 queries. The original
  100-query primary results remain unchanged.
- The audit does not establish that OCR, truncation or false negatives caused the
  metric difference. Those mechanisms require additional controlled experiments.

## Evidence

- `runs/gaivi-final-test`: original final test outputs.
- `runs/gaivi-full-validation`: training metadata, validation outputs and original audits.
- `data/gaivi-energy`: frozen metadata and 146 selected audit images.
- `runs/presentation-evidence/verified_results.json`: recomputed metrics and controls.
- `runs/presentation-evidence/review_annotations.json`: explicit review judgments.
- `runs/presentation-evidence/negative_audit_reviewed.csv`: 50 reviewed negatives.
- `runs/presentation-evidence/evaluation_audit_reviewed.csv`: 40 reviewed queries.
- `runs/presentation-evidence/audit_summary.json`: counts, slices and sensitivity.
- `runs/presentation-evidence/presentation_examples.json`: traceable examples and ranks.
- `runs/presentation-evidence/test_results.png`: main metric figure.
- `runs/presentation-evidence/recall_differences.png`: bootstrap figure.

Original metrics and audit exports were preserved. Large model checkpoints remain
on GAIVI; preserve copies before cluster storage is removed. No additional training
is currently required for the planned presentation. The optional visual-model
reference was not implemented and must not be presented as an experiment that ran.
