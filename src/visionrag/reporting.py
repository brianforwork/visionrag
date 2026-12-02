"""Comparison tables, paired document bootstrap, and manual audit exports."""
import csv
from pathlib import Path
import numpy as np
from .common import read_json, read_jsonl, write_json, refuse_existing
from .data import load_data


def bootstrap_delta(left, right, groups, samples=5000, seed=42):
    """Resample independent document groups, retaining their query multiplicity."""
    left, right = np.asarray(left), np.asarray(right)
    if len(left) != len(right) or len(groups) != len(left) or not len(left):
        raise ValueError("Paired arrays/groups must be nonempty and equal length")
    group_names = sorted(set(groups))
    members = [np.flatnonzero(np.asarray(groups) == g) for g in group_names]
    delta = right - left
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(samples):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        estimates.append(float(delta[idx].mean()))
    return {"delta": float(delta.mean()), "ci95": np.percentile(estimates, [2.5, 97.5]).tolist(),
            "document_groups": len(members), "bootstrap_samples": samples,
            "method": "Paired document-cluster percentile bootstrap; conditional on these trained runs"}


def query_groups(queries, pmap):
    parent = {p["doc_id"]: p["doc_id"] for p in pmap.values()}

    def find(d):
        while parent[d] != d:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d

    for q in queries:
        docs = [pmap[p]["doc_id"] for p in q["relevant_page_ids"]]
        for d in docs[1:]:
            parent[find(d)] = find(docs[0])
    return [find(pmap[q["relevant_page_ids"][0]]["doc_id"]) for q in queries]


def compare(data, evaluations, output, samples=5000, seed=42):
    """Evaluations is {label: path}. Compare each later label against the first."""
    refuse_existing(output)
    pages, queries, manifest = load_data(data)
    evidence, records = {}, {}
    reference = None
    for label, path in evaluations.items():
        m = read_json(Path(path) / "metrics.json")
        rows = read_jsonl(Path(path) / "per_query.jsonl")
        if m["data_sha256"] != manifest["content_sha256"]:
            raise ValueError("Evaluation data fingerprint mismatch")
        signature = (m["data_sha256"], m["pool_sha256"], m["query_sha256"], m["split"],
                     m["config"]["max_seq_length"])
        if reference is None:
            reference = signature
        if signature != reference:
            raise ValueError("Cannot compare different pools, queries, splits, or text limits")
        evidence[label], records[label] = m, {r["query_id"]: r for r in rows}
    labels = list(evaluations)
    if len(labels) < 2:
        raise ValueError("Need at least two evaluations")
    qids = sorted(records[labels[0]])
    if any(set(records[label]) != set(qids) for label in labels):
        raise ValueError("Query IDs differ")
    qmap = {q["query_id"]: q for q in queries}
    groups = query_groups([qmap[qid] for qid in qids], {p["page_id"]: p for p in pages})
    comparisons = {}
    base = labels[0]
    for label in labels[1:]:
        comparisons[f"{label}_minus_{base}"] = {
            metric: bootstrap_delta([records[base][q][metric] for q in qids],
                                    [records[label][q][metric] for q in qids], groups, samples, seed)
            for metric in ("recall_at_5", "mrr_at_10")}
    out = Path(output)
    out.mkdir(parents=True)
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "recall_at_5", "hit_at_5", "mrr_at_10", "median_latency_ms", "queries", "pool_pages"])
        for label in labels:
            m = evidence[label]
            writer.writerow([label, m["metrics"]["recall_at_5"], m["metrics"]["hit_at_5"],
                             m["metrics"]["mrr_at_10"], m["latency"]["median_ms"], m["queries"], m["pool_pages"]])
    write_json(out / "comparisons.json", {"purpose": manifest["purpose"], "comparisons": comparisons,
                                         "evaluations": {k: str(v) for k, v in evaluations.items()}})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, [evidence[l]["metrics"]["recall_at_5"] for l in labels], color="#326a9b")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall@5")
    ax.set_title("Engineering smoke test only" if manifest["purpose"] == "smoke_test_only" else "Page retrieval comparison")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out / "recall_at_5.png", dpi=160)
    plt.close(fig)
    return comparisons


def export_audit(data, evaluation, output, seed=42):
    refuse_existing(output)
    pages, queries, manifest = load_data(data)
    m = read_json(Path(evaluation) / "metrics.json")
    if m["data_sha256"] != manifest["content_sha256"]:
        raise ValueError("Dataset mismatch")
    rows = read_jsonl(Path(evaluation) / "per_query.jsonl")
    import random
    random.Random(seed).shuffle(rows)
    pmap = {p["page_id"]: p for p in pages}
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["query_id", "query", "positive_page_id", "positive_text", "image_path", "ranked_page_ids",
              "recall_at_5", "page_kind", "extraction_quality", "relevance_valid", "failure_reason", "notes"]
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows[:40]:
            for pid in r["relevant_page_ids"]:
                p = pmap[pid]
                writer.writerow({"query_id": r["query_id"], "query": r["query"], "positive_page_id": pid,
                                 "positive_text": p["text"],
                                 "image_path": str((Path(data) / p["image_path"]).resolve()) if p.get("image_path") else "",
                                 "ranked_page_ids": "|".join(r["ranked_page_ids"]), "recall_at_5": r["recall_at_5"]})
    return {"sampled_queries": min(40, len(rows)), "output": str(output)}
