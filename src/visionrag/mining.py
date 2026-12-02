"""Train-only fixed negative lists with complete audit evidence."""
import csv
import random
from pathlib import Path
import numpy as np
from .common import digest, write_json, write_jsonl, refuse_existing, provenance
from .data import load_data
from .retrieval import load_encoder, cached_pages, encode, model_fingerprint


def choose_negative(query, pages, scores, rng, hard=True):
    pmap = {p["page_id"]: p for p in pages}
    positive_docs = {pmap[pid]["doc_id"] for pid in query["relevant_page_ids"]}
    eligible = [i for i, p in enumerate(pages) if p["doc_id"] not in positive_docs]
    if not eligible:
        raise ValueError("No eligible negative outside the relevant documents")
    if hard:
        # Fixed top incorrect result. Human review can exclude false negatives.
        idx = min(eligible, key=lambda i: (-float(scores[i]), pages[i]["page_id"]))
    else:
        idx = rng.choice(eligible)
    return pages[idx]["page_id"], float(scores[idx])


def mine(data, config, output, seed=42, device="auto", cache=".cache/embeddings", checkpoint=None):
    refuse_existing(output)
    pages, queries, manifest = load_data(data)
    pages = sorted([p for p in pages if p["split"] == "train"], key=lambda p: p["page_id"])
    queries = sorted([q for q in queries if q["split"] == "train"], key=lambda q: q["query_id"])
    if not pages or not queries:
        raise ValueError("No training data")
    model = load_encoder(config, device, checkpoint)
    model.eval()
    vectors, _ = cached_pages(model, pages, config, cache, checkpoint)
    qvectors = encode(model, [q["text"] for q in queries], config["encode_batch_size"])
    rng = random.Random(seed)
    rows = []
    for q, v in zip(queries, qvectors):
        scores = vectors @ v
        hard, hs = choose_negative(q, pages, scores, rng, True)
        easy, es = choose_negative(q, pages, scores, rng, False)
        rows.append({"query_id": q["query_id"], "hard_page_id": hard, "hard_score": hs,
                     "random_page_id": easy, "random_score": es})
    write_jsonl(Path(output) / "negatives.jsonl", rows)
    write_json(Path(output) / "manifest.json", {"data_sha256": manifest["content_sha256"],
               "negatives_sha256": digest(rows), "miner_model_sha256": model_fingerprint(config, checkpoint),
               "checkpoint": str(checkpoint) if checkpoint else None,
               "seed": seed, "split": "train", "count": len(rows),
               "policy": "Exclude all known relevant pages and all pages from their documents",
               "provenance": provenance()})
    audit = list(rows)
    random.Random(seed).shuffle(audit)
    pmap, qmap = {p["page_id"]: p for p in pages}, {q["query_id"]: q for q in queries}
    fields = ["query_id", "query", "positive_page_ids", "negative_page_id", "similarity",
              "negative_text", "image_path", "is_false_negative", "notes"]
    with (Path(output) / "negative_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in audit[:50]:
            q, p = qmap[r["query_id"]], pmap[r["hard_page_id"]]
            writer.writerow({"query_id": r["query_id"], "query": q["text"],
                             "positive_page_ids": "|".join(q["relevant_page_ids"]),
                             "negative_page_id": p["page_id"], "similarity": r["hard_score"],
                             "negative_text": p["text"],
                             "image_path": str((Path(data) / p["image_path"]).resolve()) if p.get("image_path") else ""})
    return {"training_queries": len(rows), "audit_rows": min(50, len(rows))}
