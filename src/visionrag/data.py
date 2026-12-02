"""Dataset validation and conservative document/content grouping."""
from collections import defaultdict
from pathlib import Path
import random
from .common import digest, normalize, read_json, read_jsonl, write_json, write_jsonl


def load_data(directory):
    root = Path(directory)
    pages = read_jsonl(root / "pages.jsonl")
    queries = read_jsonl(root / "queries.jsonl")
    manifest = read_json(root / "manifest.json")
    validate(pages, queries)
    actual = digest({"pages": sorted(pages, key=lambda p: p["page_id"]),
                     "queries": sorted(queries, key=lambda q: q["query_id"])})
    if manifest.get("content_sha256") != actual:
        raise ValueError("Dataset content differs from its frozen manifest")
    return pages, queries, manifest


def validate(pages, queries):
    if not pages or not queries:
        raise ValueError("Pages and queries must be nonempty")
    pmap = {p["page_id"]: p for p in pages}
    if len(pmap) != len(pages):
        raise ValueError("Duplicate page IDs")
    if len({q["query_id"] for q in queries}) != len(queries):
        raise ValueError("Duplicate query IDs")
    group_splits = defaultdict(set)
    text_splits = defaultdict(set)
    query_splits = defaultdict(set)
    for p in pages:
        if p["split"] not in {"train", "validation", "test"}:
            raise ValueError("Unknown split")
        if not p["doc_id"] or not p["text"].strip():
            raise ValueError("Missing document ID or empty page text")
        group_splits[p["doc_id"]].add(p["split"])
        text_splits[digest(normalize(p["text"]))].add(p["split"])
        if p.get("image_sha256"):
            text_splits[p["image_sha256"]].add(p["split"])
    if any(len(s) > 1 for s in group_splits.values()):
        raise ValueError("Document leakage across splits")
    if any(len(s) > 1 for s in text_splits.values()):
        raise ValueError("Duplicate page content across splits")
    for q in queries:
        if not q["text"].strip() or not q["relevant_page_ids"]:
            raise ValueError("Empty query or qrels")
        query_splits[normalize(q["text"])].add(q["split"])
        for pid in q["relevant_page_ids"]:
            if pid not in pmap or pmap[pid]["split"] != q["split"]:
                raise ValueError("Query relevance points outside its split")
    if any(len(s) > 1 for s in query_splits.values()):
        raise ValueError("Duplicate query text across splits")
    return {s: {"pages": sum(p["split"] == s for p in pages),
                "queries": sum(q["split"] == s for q in queries),
                "documents": len({p["doc_id"] for p in pages if p["split"] == s})}
            for s in ("train", "validation", "test")}


def save_data(directory, pages, queries, manifest):
    stats = validate(pages, queries)
    root = Path(directory)
    write_jsonl(root / "pages.jsonl", sorted(pages, key=lambda p: p["page_id"]))
    write_jsonl(root / "queries.jsonl", sorted(queries, key=lambda q: q["query_id"]))
    manifest.update({"schema_version": 1, "counts": stats,
                     "content_sha256": digest({"pages": sorted(pages, key=lambda p: p["page_id"]),
                                               "queries": sorted(queries, key=lambda q: q["query_id"])})})
    write_json(root / "manifest.json", manifest)
    return stats


def grouped_splits(pages, validation_fraction, seed):
    """Join documents sharing exact page text or image before splitting."""
    parent = {p["doc_id"]: p["doc_id"] for p in pages}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for p in sorted(pages, key=lambda p: p["page_id"]):
        keys = [digest(normalize(p["text"]))]
        if p.get("image_sha256"):
            keys.append(p["image_sha256"])
        for key in keys:
            if key in seen:
                parent[find(p["doc_id"])] = find(seen[key])
            seen[key] = p["doc_id"]
    groups = sorted({find(d) for d in parent})
    if len(groups) < 2:
        raise ValueError("Need at least two independent document groups")
    random.Random(seed).shuffle(groups)
    nval = max(1, min(len(groups) - 1, round(len(groups) * validation_fraction)))
    val = set(groups[:nval])
    return {d: "validation" if find(d) in val else "train" for d in parent}


def toy_dataset(directory):
    """Synthetic engineering fixture; never a source of research conclusions."""
    pages, queries = [], []
    topics = [("battery", "charging time", "two hours"), ("solar", "panel efficiency", "twenty percent"),
              ("wind", "turbine height", "eighty meters"), ("hydro", "water storage", "nine liters"),
              ("nuclear", "reactor output", "ten megawatts"), ("thermal", "boiler pressure", "six bars"),
              ("geothermal", "well depth", "five kilometers"), ("biomass", "fuel demand", "eight tons")]
    for split in ("train", "validation", "test"):
        for i, (topic, attr, value) in enumerate(topics):
            pid = f"{split}-{i}"
            pages.append({"page_id": pid, "doc_id": f"{split}-doc-{i // 2}", "split": split,
                          "text": f"{split} engineering fixture {i}. The {topic} system {attr} is {value}.",
                          "kind": "unknown", "extraction": "fixture"})
            queries.append({"query_id": f"q-{pid}", "text": f"For {split}, what is the {topic} {attr}?",
                            "relevant_page_ids": [pid], "split": split})
    return save_data(directory, pages, queries, {"purpose": "smoke_test_only", "license": "project fixture",
                                               "source": "generated engineering examples"})
