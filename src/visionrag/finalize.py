"""Evaluate frozen validation-suite checkpoints on held-out test without training."""
from pathlib import Path
import numpy as np
from .common import read_json, write_json
from .data import load_data
from .retrieval import evaluate
from .reporting import compare, export_audit


def finalize(data, trained_suite, output, device="auto"):
    trained, out = Path(trained_suite), Path(output)
    suite = read_json(trained / "suite.json")
    _, _, manifest = load_data(data)
    if suite["split"] != "validation":
        raise ValueError("Expected a suite developed on validation")
    if suite["data_sha256"] != manifest["content_sha256"]:
        raise ValueError("Final data must match the frozen training suite")
    config = suite["config"]
    identity = {"trained_suite": str(trained.resolve()), "data_sha256": manifest["content_sha256"],
                "config": config, "device": device}
    if (out / "finalize.json").exists() and read_json(out / "finalize.json") != identity:
        raise ValueError("Existing final evaluation has a different identity")
    write_json(out / "finalize.json", identity)
    if not (out / "pretrained/metrics.json").exists():
        evaluate(data, config, out / "pretrained", "test", device=device)
    rows = []
    deltas = []
    for seed in config["seeds"]:
        paths = {}
        for variant in ("standard", "hard", "random"):
            run = trained / f"{variant}-{seed}"
            record = read_json(run / "run.json")
            if record["status"] != "complete" or record["data_sha256"] != manifest["content_sha256"]:
                raise ValueError("Incomplete or mismatched training run")
            path = out / f"{variant}-{seed}"
            if not (path / "metrics.json").exists():
                evaluate(data, config, path, "test", run / "model", device)
            paths[variant] = path
            rows.append({"seed": seed, "variant": variant, **read_json(path / "metrics.json")["metrics"]})
        paths["pretrained"] = out / "pretrained"
        if not (out / f"comparison-{seed}").exists():
            compare(data, paths, out / f"comparison-{seed}", config["bootstrap_samples"], seed)
        by_variant = {r["variant"]: r for r in rows if r["seed"] == seed}
        deltas.append({"seed": seed, "recall_at_5": by_variant["hard"]["recall_at_5"] - by_variant["standard"]["recall_at_5"],
                       "mrr_at_10": by_variant["hard"]["mrr_at_10"] - by_variant["standard"]["mrr_at_10"]})
    aggregates = {}
    for variant in ("standard", "hard", "random"):
        subset = [r for r in rows if r["variant"] == variant]
        aggregates[variant] = {metric: {"mean": float(np.mean([r[metric] for r in subset])),
                                       "sample_std": float(np.std([r[metric] for r in subset], ddof=1)) if len(subset) > 1 else None}
                               for metric in ("recall_at_5", "mrr_at_10")}
    result = {"status": "complete", "purpose": manifest["purpose"], "split": "test", "per_run": rows,
              "aggregate": aggregates, "hard_minus_standard_per_seed": deltas,
              "pretrained": read_json(out / "pretrained/metrics.json")["metrics"],
              "interpretation": "Human relevance audit and seed robustness review are required before drawing conclusions."}
    if not (out / "evaluation_audit.csv").exists():
        export_audit(data, out / f"standard-{config['seeds'][0]}", out / "evaluation_audit.csv")
    write_json(out / "summary.json", result)
    return result
