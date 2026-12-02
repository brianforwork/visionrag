# Compact evidence release

`test/` holds the final summary, ten per-query ranking files, evaluation metadata,
and three paired bootstrap comparisons. `validation/` holds the development
summary, training configuration/provenance, histories, and validation rankings.
`audit/` holds reviewed decisions and descriptive summaries. `data_manifest.json`
records source revisions, preparation policy and actual split counts.

Run `python3 scripts/verify_release.py` from the project root. It independently
recomputes Recall@5 and MRR@10 from saved rankings, checks aggregation and matched
training controls, and checks every exported evidence file's SHA-256 digest.
This verifies recorded evidence; it does not rerun training or establish that
every benchmark relevance label is complete.

The original experiment had no Git commit. Its source SHA-256 is preserved in
provenance. Current repository commits include later reporting/packaging changes.
Do not label them as the original training source.

`export_manifest.json` maps each export to its local source and records both
digests. JSON project paths are normalized to `${PROJECT_ROOT}`. Reviewed CSVs
omit full OCR text and local image paths. Original local files were not changed.
No raw dataset page images, OCR corpus, checkpoints, tokens or caches are included.
Queries and page IDs remain as benchmark evidence.

`audit/verified_results.json` is the earlier numerical check. Its
`manual_audit_completed: false` field records the state at that time, before the
later qualitative review. Current review status and counts are in
`audit/audit_summary.json` and `audit/review_annotations.json`; no independent
adjudication is claimed.

Audit image paths cannot be resolved from this repository alone. Reacquire the
pinned dataset and use the preserved page/query IDs for source-level inspection.
The optional visual baseline and chunking ablations were not implemented.
