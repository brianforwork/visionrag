"""Verify transferred runs and generate presentation figures and an audit download list."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visionrag.common import file_digest, read_json, read_jsonl, write_json
from visionrag.retrieval import query_metrics, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default="runs/gaivi-final-test")
    parser.add_argument("--training", default="runs/gaivi-full-validation")
    parser.add_argument("--output", default="runs/presentation-evidence")
    args = parser.parse_args()
    test, training, out = Path(args.test), Path(args.training), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = read_json(test / "summary.json")
    if summary["status"] != "complete" or summary["split"] != "test":
        raise ValueError("Final evaluation is incomplete or not on test")
    variants = ["standard", "hard", "random"]
    seeds = sorted({r["seed"] for r in summary["per_run"]})
    signatures, query_sets, metrics = set(), [], {}
    folders = ["pretrained"] + [f"{v}-{s}" for v in variants for s in seeds]
    for folder in folders:
        m = read_json(test / folder / "metrics.json")
        rows = read_jsonl(test / folder / "per_query.jsonl")
        signatures.add((m["data_sha256"], m["pool_sha256"], m["query_sha256"], m["split"]))
        query_sets.append({r["query_id"] for r in rows})
        if len(rows) != len(query_sets[-1]) or len(rows) != m["queries"]:
            raise ValueError("Duplicate/missing query results")
        for row in rows:
            for k, value in query_metrics(row["ranked_page_ids"], row["relevant_page_ids"]).items():
                if abs(row[k] - value) > 1e-12:
                    raise ValueError("Per-query metric mismatch")
        for k, value in summarize(rows).items():
            if abs(m["metrics"][k] - value) > 1e-12:
                raise ValueError("Aggregate metric mismatch")
        metrics[folder] = m
    if len(signatures) != 1 or any(q != query_sets[0] for q in query_sets):
        raise ValueError("Evaluations used different data or queries")
    durations = {}
    for seed in seeds:
        records = [read_json(training / f"{v}-{seed}" / "run.json") for v in variants]
        if len({r["batch_sequence_sha256"] for r in records}) != 1:
            raise ValueError("Training query batches differ")
        if len({json.dumps(r["config"], sort_keys=True) for r in records}) != 1:
            raise ValueError("Training configurations differ")
        for v, r in zip(variants, records):
            if r["status"] != "complete" or r["completed_steps"] != 250 or r["query_positive_exposures"] != 2000:
                raise ValueError("Unexpected training completion/budget")
            if r["data_sha256"] != metrics[f"{v}-{seed}"]["data_sha256"]:
                raise ValueError("Training and evaluation data identities differ")
            durations.setdefault(v, []).append(r["seconds"])
    table = [{"method": "pretrained", **summary["pretrained"], "recall_at_5_sample_std": None,
              "mrr_at_10_sample_std": None}]
    for v in variants:
        row = {"method": v, "mean_training_seconds": statistics.mean(durations[v])}
        for metric in ["recall_at_5", "mrr_at_10"]:
            vals = [metrics[f"{v}-{s}"]["metrics"][metric] for s in seeds]
            mean, std = statistics.mean(vals), statistics.stdev(vals)
            if abs(summary["aggregate"][v][metric]["mean"] - mean) > 1e-12:
                raise ValueError("Final summary does not match per-run metrics")
            row[metric], row[f"{metric}_sample_std"] = mean, std
        table.append(row)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    labels = ["Pretrained", "Standard", "Hard negatives", "Random negatives"]
    colors = ["#929da9", "#27658c", "#b66a3c", "#659380"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, metric, title, scale in [(axes[0], "recall_at_5", "Recall@5 (%)", 100),
                                     (axes[1], "mrr_at_10", "MRR@10", 1)]:
        means = [r[metric] * scale for r in table]
        errors = [(r[f"{metric}_sample_std"] or 0) * scale for r in table]
        ax.bar(range(4), means, color=colors, width=0.64, yerr=errors, capsize=5)
        for i, v in enumerate(variants, 1):
            ax.scatter(np.linspace(i-.12, i+.12, len(seeds)),
                       [metrics[f"{v}-{s}"]["metrics"][metric] * scale for s in seeds],
                       color="#172b3a", s=22, zorder=4)
        for i, value in enumerate(means):
            ax.text(i, value + errors[i] + scale*.015, f"{value:.1f}" if scale == 100 else f"{value:.3f}",
                    ha="center", fontsize=11)
        ax.set_xticks(range(4), labels, rotation=15, ha="right")
        ax.set_ylim(0, scale)
        ax.set_ylabel(title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Standard fine-tuning had the highest mean test Recall@5", fontsize=16)
    fig.text(.5, .02, "100 test queries · 971 candidate pages · dots: three seeds · error bars: seed sample SD",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .93))
    fig.savefig(out / "test_results.png", dpi=200)
    fig.savefig(out / "test_results.pdf")
    plt.close(fig)

    intervals = []
    for seed in seeds:
        interval = read_json(test / f"comparison-{seed}" / "comparisons.json")["comparisons"]["hard_minus_standard"]["recall_at_5"]
        intervals.append({"seed": seed, **interval})
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, row in enumerate(intervals):
        d = row["delta"] * 100
        low, high = np.array(row["ci95"]) * 100
        ax.errorbar(d, i, xerr=[[d-low], [high-d]], fmt="o", color="#b66a3c", capsize=5)
    ax.axvline(0, color="#777777", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(seeds)), [f"Seed {s}" for s in seeds])
    ax.invert_yaxis()
    ax.set_xlabel("Hard minus standard Recall@5 (percentage points)")
    ax.set_title("Negative point estimates; intervals include zero")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .015, "95% paired document-cluster bootstrap intervals, conditional on each trained run",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(out / "recall_differences.png", dpi=200)
    fig.savefig(out / "recall_differences.pdf")
    plt.close(fig)

    image_ids = set()
    for row in csv.DictReader((training / "negatives/negative_audit.csv").open()):
        image_ids.add(row["negative_page_id"])
        image_ids.update(row["positive_page_ids"].split("|"))
    for row in csv.DictReader((test / "evaluation_audit.csv").open()):
        image_ids.add(row["positive_page_id"])
        top = row["ranked_page_ids"].split("|")
        if top:
            image_ids.add(top[0])
    files = ["manifest.json", "pages.jsonl", "queries.jsonl"] + [f"images/{pid}.png" for pid in sorted(image_ids)]
    (out / "audit-transfer-files.txt").write_text("\n".join(files) + "\n")
    write_json(out / "verified_results.json", {"integrity": "passed", "queries": metrics['pretrained']['queries'],
               "pool_pages": metrics['pretrained']['pool_pages'], "seeds": seeds, "table": table,
               "recall_difference_intervals": intervals,
               "training_seconds_total": sum(sum(v) for v in durations.values()),
               "audit_images_requested": len(image_ids), "manual_audit_completed": False,
               "source_summary_sha256": file_digest(test / "summary.json"),
               "conclusion": "No demonstrated Recall@5 benefit from hard negatives; mean MRR is slightly higher. Recall intervals include zero."})
    print(f"Verified {len(folders)} evaluations. Figures saved to {out}. Audit download list contains {len(image_ids)} images.")


if __name__ == "__main__":
    main()
