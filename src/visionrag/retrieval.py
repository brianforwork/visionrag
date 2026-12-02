"""Exact cosine retrieval, evaluation, and embedding cache."""
import math
import time
from pathlib import Path
import numpy as np
from .common import digest, file_digest, read_json, write_json, write_jsonl, provenance
from .data import load_data


def device_name(requested="auto"):
    import torch
    if requested != "auto":
        return requested
    # CPU is more predictable for these small local runs; CUDA for cluster jobs.
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_encoder(config, device="auto", checkpoint=None):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(checkpoint) if checkpoint else config["model"],
                                revision=None if checkpoint else config["revision"],
                                device=device_name(device), trust_remote_code=False)
    model.max_seq_length = config["max_seq_length"]
    return model


def model_fingerprint(config, checkpoint=None):
    if checkpoint:
        path = Path(checkpoint)
        files = {str(p.relative_to(path)): file_digest(p) for p in sorted(path.rglob("*")) if p.is_file()}
        return digest(files)
    return digest({k: config[k] for k in ("model", "revision", "max_seq_length")})


def encode(model, texts, batch_size):
    return np.asarray(model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)


def cached_pages(model, pages, config, cache, checkpoint=None):
    key = digest({"model": model_fingerprint(config, checkpoint),
                  "pages": [(p["page_id"], p["text"]) for p in pages],
                  "max_seq_length": config["max_seq_length"]})
    path = Path(cache) / f"{key}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False), True
    embeddings = encode(model, [p["text"] for p in pages], config["encode_batch_size"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, embeddings, allow_pickle=False)
    tmp.replace(path)
    return embeddings, False


def rank_scores(scores, page_ids, k):
    """Stable tie break uses caller's sorted page ID order."""
    order = np.argsort(-scores, kind="stable")[:k]
    return [page_ids[int(i)] for i in order]


def query_metrics(ranked, relevant):
    relevant = set(relevant)
    return {"recall_at_5": len(set(ranked[:5]) & relevant) / len(relevant),
            "hit_at_5": float(bool(set(ranked[:5]) & relevant)),
            "mrr_at_10": next((1.0 / (i + 1) for i, p in enumerate(ranked[:10]) if p in relevant), 0.0)}


def summarize(rows):
    if not rows:
        raise ValueError("Cannot evaluate an empty query set")
    return {key: float(np.mean([r[key] for r in rows]))
            for key in ("recall_at_5", "hit_at_5", "mrr_at_10")}


def evaluate(data, config, output, split="validation", checkpoint=None, device="auto", cache=".cache/embeddings"):
    from .common import refuse_existing
    refuse_existing(output)
    pages, queries, manifest = load_data(data)
    pages = sorted([p for p in pages if p["split"] == split], key=lambda p: p["page_id"])
    queries = sorted([q for q in queries if q["split"] == split], key=lambda q: q["query_id"])
    if not pages or not queries:
        raise ValueError(f"No pages or queries in {split}")
    model = load_encoder(config, device, checkpoint)
    model.eval()
    started = time.perf_counter()
    vectors, cache_hit = cached_pages(model, pages, config, cache, checkpoint)
    index_seconds = time.perf_counter() - started
    pids = [p["page_id"] for p in pages]
    # Warm up query encoding. Corpus encoding is excluded from online latency.
    encode(model, [queries[0]["text"]], 1)
    rows = []
    pmap = {p["page_id"]: p for p in pages}
    for q in queries:
        started = time.perf_counter()
        vector = encode(model, [q["text"]], 1)[0]
        ranked = rank_scores(vectors @ vector, pids, min(10, len(pids)))
        milliseconds = (time.perf_counter() - started) * 1000
        kinds = {pmap[pid].get("kind", "unknown") for pid in q["relevant_page_ids"]}
        rows.append({"query_id": q["query_id"], "query": q["text"], "relevant_page_ids": q["relevant_page_ids"],
                     "ranked_page_ids": ranked, "kind": next(iter(kinds)) if len(kinds) == 1 else "mixed",
                     "latency_ms": milliseconds, **query_metrics(ranked, q["relevant_page_ids"])})
    result = {"metrics": summarize(rows), "split": split, "queries": len(queries), "pool_pages": len(pages),
              "data_sha256": manifest["content_sha256"], "purpose": manifest["purpose"],
              "pool_sha256": digest([(p["page_id"], p["text"]) for p in pages]),
              "query_sha256": digest(queries), "model_sha256": model_fingerprint(config, checkpoint),
              "checkpoint": str(checkpoint) if checkpoint else None, "config": config,
              "latency": {"median_ms": float(np.median([r["latency_ms"] for r in rows])),
                          "p95_ms": float(np.percentile([r["latency_ms"] for r in rows], 95)),
                          "definition": "Warmed batch-1 query tokenization/encoding + exact CPU cosine search and ranking"},
              "index_seconds": index_seconds, "embedding_cache_hit": cache_hit,
              "device": str(model.device), "provenance": provenance(),
              "slices": {kind: {"n": sum(r["kind"] == kind for r in rows),
                                 **summarize([r for r in rows if r["kind"] == kind])}
                         for kind in sorted({r["kind"] for r in rows})}}
    write_jsonl(Path(output) / "per_query.jsonl", rows)
    write_json(Path(output) / "metrics.json", result)
    return result
