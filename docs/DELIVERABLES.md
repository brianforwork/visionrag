# VisionRAG presentation and report evidence

The experiment did not demonstrate a Recall@5 benefit from fixed pretrained-mined
hard negatives. Standard fine-tuning had the highest mean Recall@5; hard negatives
had slightly higher MRR than standard. The test has 100 queries and Recall
confidence intervals include zero. Present these qualifications with the result.

## Verified results

| Method | Recall@5 mean | Seed SD in percentage points | MRR@10 mean | Seed SD |
| --- | ---: | ---: | ---: | ---: |
| Pretrained MiniLM | 76.00% | Not applicable | 0.6582 | Not applicable |
| Standard fine-tuning | 81.00% | 1.00 | 0.7061 | 0.0112 |
| Hard-negative fine-tuning | 79.00% | 1.00 | 0.7157 | 0.0013 |
| Random-negative fine-tuning | 80.67% | 0.58 | 0.7175 | 0.0116 |

All models use the same 100 queries and 971 candidate pages. Each test query has
one labeled relevant page, so Recall@5 equals Hit@5 here. Trained models use seeds
42, 43 and 44; pretrained is one fixed evaluation, not three independent runs.

Hard minus standard Recall@5 is -3/-2/-1 percentage points. The respective 95%
paired document-cluster bootstrap intervals are approximately [-9.28, 1.55],
[-7.89, 3.67], and [-5.68, 3.36] percentage points. They resample 41 relevant-document
groups and are conditional on each trained run. Show seed variation separately.

## Suggested presentation sequence

1. Research question and hypothesis: do hard negatives help text retrieval of
   visually rich pages under matched query exposure and optimizer steps?
2. Concrete hard-negative example: top pretrained similarity outside known relevant
   documents. Explain why similarity does not guarantee irrelevance or relevance.
3. Pipeline: page images, Tesseract OCR, 256-token MiniLM input, normalized
   embeddings and exact cosine page retrieval.
4. Data: 2,000 training queries, 300 validation, 100 test; source snapshots,
   document grouping, exact-content checks and fixed retrieval pools.
5. Controls: pretrained, standard, hard and random; same initialization, query
   batches and settings; 250 steps, batch 8, three seeds. Extra negatives add compute.
6. Main two-metric figure: standard leads Recall; hard/random have slightly higher
   MRR. Explain what each metric measures.
7. Seed differences and confidence intervals: the hypothesis is unsupported in
   this setting; statistically established harm is not demonstrated either.
8. Balanced success example: PV reserve estimation, query
   `ba07e92f131780e4aa5dbe12`, rank 7 for standard versus 5 for hard, seed 42.
9. OCR failure: rotated greenhouse-gas table, query
   `fb7d5115c4704351d4189e19`; all seed-42 models miss the labeled page in top ten.
10. Truncation example: reaction-vessel query `ade8c54b74728eb80bab90a1`.
    The full page states 200 C and 34.5 bar beyond the encoded prefix. This shows
    information loss, not a controlled estimate of its impact on metric differences.
11. Audit: 50 negatives, 40 evaluation queries; 1 likely false negative and 7
    ambiguous negatives. Generic questions make relevance under-specified.
12. Conclusion, limitations and future work: broader test coverage, independently
    adjudicated labels, chunking/rotation-aware extraction, mining controls and
    an optional frozen visual reference.

Adapt the slide count to the assigned duration. Put full settings, revisions,
per-seed tables and detailed subgroup results in backup slides.

## Interpretation boundaries

The reviewed CSVs and supporting JSON are in `runs/presentation-evidence`.
The student should check ambiguous and likely-negative decisions before describing
them as adjudicated labels. Original exports and primary results were preserved.

The 40-query page-type sample has 21 text, 8 table, 3 figure and 8 mixed queries.
These small descriptive slices do not support broad visual-document conclusions.
Retrieval success on a chart page does not demonstrate chart understanding: its
title may identify the page despite loss of numerical relationships. This project
retrieves pages; it does not evaluate generated answers.

733 of 971 candidate test pages (75.49%) exceed the 256-token limit, including
special tokens. This is a candidate-page statistic, not the fraction of questions
whose answers are lost. No chunking or visual-reference experiment was run.

Post-hoc exclusion of the one audited severely corrupted-page query yields 81.82%
standard versus 79.80% hard Recall@5 on 99 queries. Keep 81.00% versus 79.00% on
100 queries as the primary result; label the exclusion as a sensitivity only.

## Report and reproducibility

The proposed four-to-six-page report should cover the research question and
falsification rule, related work, data permissions/revisions, splits, model/loss/
mining implementation, controlled experiments, uncertainty, audits, limitations
and conclusion. Confirm the course's December 11 deadline and submission rules.

Include source, configs, environment locks, source/data/model fingerprints,
rankings, run metadata, review records, plots and reproduction commands. Keep large
weights and images separately as needed; checkpoints currently remain on GAIVI.

Sources used in this project:
- ColPali: https://arxiv.org/abs/2407.01449
- Training: https://huggingface.co/datasets/vidore/colpali_train_set
- Test: https://huggingface.co/datasets/vidore/syntheticDocQA_energy_test
- Encoder: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Experimental details: `docs/PROTOCOL.md`.
