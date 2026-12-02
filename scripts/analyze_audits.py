"""Combine explicit review annotations with frozen ranks; never relabel the primary evaluation."""
import csv
from collections import Counter
from pathlib import Path
import statistics

from transformers import AutoTokenizer
from visionrag.common import read_json, read_jsonl, write_json, file_digest
from visionrag.data import load_data
from visionrag.retrieval import summarize


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / "data/gaivi-energy"
    test = root / "runs/gaivi-final-test"
    training = root / "runs/gaivi-full-validation"
    out = root / "runs/presentation-evidence"
    annotations = read_json(out / "review_annotations.json")
    source_files = {"negative_audit": training / "negatives/negative_audit.csv",
                    "evaluation_audit": test / "evaluation_audit.csv"}
    if any(file_digest(p) != annotations["source_sha256"][k] for k, p in source_files.items()):
        raise ValueError("Audit sources changed; review annotations must be reconciled explicitly")
    pages, queries, manifest = load_data(data)
    pmap = {p["page_id"]: p for p in pages}
    negative_review = {r["query_id"]: r for r in annotations["negative_review"]}
    eval_review = {r["query_id"]: r for r in annotations["evaluation_review"]}
    if len(negative_review) != 50 or len(eval_review) != 40:
        raise ValueError("Unexpected review sample size")
    for key, reviews in [("negative_audit", negative_review), ("evaluation_audit", eval_review)]:
        source_rows = list(csv.DictReader(source_files[key].open()))
        derived = []
        for r in source_rows:
            a = reviews[r["query_id"]]
            r["notes"] = a["notes"]
            r["audit_index"] = a["audit_index"]
            r["review_basis"] = "OCR text and source-page image"
            if key == "negative_audit":
                if a["negative_page_id"] != r["negative_page_id"]:
                    raise ValueError("Negative review page mismatch")
                r["review_decision"] = a["decision"]
                r["is_false_negative"] = {"no_answer_found": "no_answer_found", "ambiguous": "uncertain",
                                           "likely_false_negative": "likely"}[a["decision"]]
                pid = r["negative_page_id"]
            else:
                if a["positive_page_id"] != r["positive_page_id"]:
                    raise ValueError("Evaluation review page mismatch")
                for field in ["page_kind", "extraction_quality", "relevance_valid"]:
                    r[field] = a[field]
                pid = r["positive_page_id"]
            r["image_path"] = str((data / pmap[pid]["image_path"]).resolve())
            if not Path(r["image_path"]).exists():
                raise ValueError("Reviewed image is missing")
            derived.append(r)
        with (out / f"{key}_reviewed.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(derived[0]))
            writer.writeheader()
            writer.writerows(derived)

    # Count actual WordPiece input lengths, including the two special tokens.
    tokenizer = AutoTokenizer.from_pretrained(str(root / ".cache/minilm"), local_files_only=True)
    tokenizer.model_max_length = 1_000_000  # Measuring length only, not running an overlong model input.
    lengths = {p["page_id"]: len(tokenizer(p["text"], add_special_tokens=True)["input_ids"]) for p in pages}
    truncation = {}
    for split in ["train", "validation", "test"]:
        subset = [p for p in pages if p["split"] == split]
        count = sum(lengths[p["page_id"]] > 256 for p in subset)
        truncation[split] = {"pages": len(subset), "over_256_tokens": count,
                             "fraction": count / len(subset)}

    qids = set(eval_review)
    poor_pages = {a["positive_page_id"] for a in eval_review.values() if a["extraction_quality"] == "poor"}
    excluded_queries = {q["query_id"] for q in queries if q["split"] == "test" and
                         set(q["relevant_page_ids"]) & poor_pages}
    methods = ["pretrained", "standard", "hard", "random"]
    seeds = [42, 43, 44]
    all_rows, slices, sensitivity = {}, {}, {}
    for method in methods:
        per_seed, filtered = [], []
        for seed in ([None] if method == "pretrained" else seeds):
            label = method if seed is None else f"{method}-{seed}"
            m = read_json(test / label / "metrics.json")
            if m["data_sha256"] != manifest["content_sha256"]:
                raise ValueError("Ranks and dataset identities differ")
            rows = read_jsonl(test / label / "per_query.jsonl")
            all_rows[label] = {r["query_id"]: r for r in rows}
            if len(qids & set(all_rows[label])) != 40:
                raise ValueError("Not all reviewed queries are in the evaluation")
            group = {}
            for kind in sorted({a["page_kind"] for a in eval_review.values()}):
                subset = [r for r in rows if r["query_id"] in qids and eval_review[r["query_id"]]["page_kind"] == kind]
                group[kind] = {"queries": len(subset), **summarize(subset)}
            per_seed.append(group)
            filtered.append(summarize([r for r in rows if r["query_id"] not in excluded_queries]))
        slices[method] = {kind: {"queries": per_seed[0][kind]["queries"],
                                  "recall_at_5_mean": statistics.mean(r[kind]["recall_at_5"] for r in per_seed),
                                  "mrr_at_10_mean": statistics.mean(r[kind]["mrr_at_10"] for r in per_seed)}
                          for kind in per_seed[0]}
        sensitivity[method] = {metric: statistics.mean(r[metric] for r in filtered)
                               for metric in ["recall_at_5", "mrr_at_10"]}

    cases = []
    for i in [0,2,7,10,17,21,23,25,31,32,33,37]:
        a = next(a for a in eval_review.values() if a["audit_index"] == i)
        qid, pid = a["query_id"], a["positive_page_id"]
        ranks = {}
        for label, records in all_rows.items():
            ranked = records[qid]["ranked_page_ids"]
            ranks[label] = ranked.index(pid) + 1 if pid in ranked else None
        cases.append({**a, "query": all_rows["pretrained"][qid]["query"], "ranks_top_10": ranks,
                      "page_token_count": lengths[pid],
                      "image_path": str((data / pmap[pid]["image_path"]).resolve())})
    result = {"review_status": "single_review_complete", "independent_adjudication": False,
              "negative_queries_reviewed": 50, "evaluation_queries_reviewed": 40,
              "unique_evaluation_pages_reviewed": len({a["positive_page_id"] for a in eval_review.values()}),
              "negative_decisions": dict(Counter(a["decision"] for a in negative_review.values())),
              "extraction_quality": dict(Counter(a["extraction_quality"] for a in eval_review.values())),
              "page_kinds_query_weighted": dict(Counter(a["page_kind"] for a in eval_review.values())),
              "truncation": truncation, "audited_40_query_slice_metrics": slices,
              "slice_limit": "Descriptive results for the sampled 40 queries only, with small and repeated-page groups; not full-test or causal evidence.",
              "ocr_sensitivity": {"post_hoc": True, "excluded_queries": sorted(excluded_queries),
                                  "remaining_queries": 100 - len(excluded_queries), "metrics": sensitivity,
                                  "rule": "Exclude test queries whose labeled page was marked severe OCR corruption in the reviewed sample.",
                                  "primary_results_unchanged": True},
              "interpretation": "Audit findings are plausible limitations, not proof of why hard negatives changed performance.",
              "source_annotations_sha256": file_digest(out / "review_annotations.json")}
    write_json(out / "audit_summary.json", result)
    write_json(out / "presentation_examples.json", cases)
    print("Negative decisions:", result['negative_decisions'])
    print("OCR quality:", result['extraction_quality'])
    print("Page kinds:", result['page_kinds_query_weighted'])
    print("Slices:", json_pretty(slices))
    print("Post-hoc sensitivity:", json_pretty(result['ocr_sensitivity']))


def json_pretty(value):
    import json
    return json.dumps(value, indent=2)


if __name__ == "__main__":
    main()
