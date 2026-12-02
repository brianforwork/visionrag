"""Recompute test metrics and check saved training controls using only stdlib."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def main():
    results = ROOT / "results"
    summary = read(results / "test/summary.json")
    signatures, query_sets = set(), []
    recomputed = {}
    for folder in ["pretrained"] + [f"{v}-{s}" for v in ("standard", "hard", "random") for s in (42, 43, 44)]:
        base = results / "test" / folder
        meta = read(base / "metrics.json")
        rows = [json.loads(line) for line in (base / "per_query.jsonl").read_text().splitlines()]
        assert len(rows) == 100 and meta["pool_pages"] == 971
        query_sets.append({r["query_id"] for r in rows})
        assert len(query_sets[-1]) == 100
        values = []
        for row in rows:
            relevant = set(row["relevant_page_ids"])
            assert len(relevant) == 1
            ranked = row["ranked_page_ids"]
            recall = len(set(ranked[:5]) & relevant) / len(relevant)
            mrr = next((1 / i for i, pid in enumerate(ranked[:10], 1) if pid in relevant), 0)
            assert abs(recall - row["recall_at_5"]) < 1e-12
            assert abs(mrr - row["mrr_at_10"]) < 1e-12
            values.append((recall, mrr))
        mean = [statistics.mean(x[i] for x in values) for i in range(2)]
        for key, val in zip(("recall_at_5", "mrr_at_10"), mean):
            assert abs(val - meta["metrics"][key]) < 1e-12
        recomputed[folder] = mean
        signatures.add(tuple(meta[k] for k in ("data_sha256", "pool_sha256", "query_sha256", "split")))
    assert len(signatures) == 1 and all(q == query_sets[0] for q in query_sets)
    for seed in (42, 43, 44):
        runs = [read(results / "validation" / f"{v}-{seed}" / "run.json") for v in ("standard", "hard", "random")]
        assert len({r["batch_sequence_sha256"] for r in runs}) == 1
        assert len({json.dumps(r["config"], sort_keys=True) for r in runs}) == 1
        assert all(r["completed_steps"] == 250 and r["query_positive_exposures"] == 2000 for r in runs)
    for variant in ("standard", "hard", "random"):
        for i, metric in enumerate(("recall_at_5", "mrr_at_10")):
            vals = [recomputed[f"{variant}-{s}"][i] for s in (42, 43, 44)]
            expected = summary["aggregate"][variant][metric]
            assert abs(statistics.mean(vals) - expected["mean"]) < 1e-12
            assert abs(statistics.stdev(vals) - expected["sample_std"]) < 1e-12
    for i, metric in enumerate(("recall_at_5", "mrr_at_10")):
        assert abs(recomputed["pretrained"][i] - summary["pretrained"][metric]) < 1e-12
    for item in read(results / "export_manifest.json")["files"]:
        assert hashlib.sha256((ROOT / item["export"]).read_bytes()).hexdigest() == item["export_sha256"]
    print("PASS: ten fixed-pool evaluations, per-query ranks, means/SDs, matched training controls, and evidence export hashes")


if __name__ == "__main__":
    main()
