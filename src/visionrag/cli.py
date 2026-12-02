"""Command-line entry point. Heavy libraries are imported only as needed."""
import argparse
import json
from pathlib import Path
from .common import read_json, write_json


def build_parser():
    p = argparse.ArgumentParser(description="VisionRAG controlled page retrieval experiments")
    sub = p.add_subparsers(dest="command", required=True)
    toy = sub.add_parser("toy", help="Generate synthetic smoke-test data")
    toy.add_argument("--output", required=True)
    check = sub.add_parser("validate", help="Reject invalid data and split leakage")
    check.add_argument("--data", required=True)
    prep = sub.add_parser("prepare-vidore", help="Stream synthetic energy pages and OCR them")
    prep.add_argument("--output", required=True)
    prep.add_argument("--cache", default=".cache/ocr")
    prep.add_argument("--ocr", choices=["tesseract", "macos"], default="tesseract")
    prep.add_argument("--workers", type=int, default=1, help="Concurrent Tesseract page workers")
    for arg, default in [("train-cap", 2000), ("validation-cap", 300), ("test-cap", 500),
                         ("scan-train", 12000), ("scan-test", 1000), ("seed", 42)]:
        prep.add_argument("--" + arg, type=int, default=default)
    prep.add_argument("--train-revision")
    prep.add_argument("--test-revision")
    local = sub.add_parser("prepare-local")
    local.add_argument("--spec", required=True)
    local.add_argument("--output", required=True)
    local.add_argument("--ocr", choices=["tesseract", "macos"], default="tesseract")
    annotation = sub.add_parser("annotate")
    annotation.add_argument("--data", required=True)
    annotation.add_argument("--audit-csv", required=True)
    annotation.add_argument("--output", required=True)
    final = sub.add_parser("finalize", help="Evaluate frozen suite on test without retraining")
    final.add_argument("--data", required=True)
    final.add_argument("--trained-suite", required=True)
    final.add_argument("--output", required=True)
    final.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    for name in ["evaluate", "mine", "train", "suite"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("--data", required=True)
        cmd.add_argument("--config", default="configs/pilot.json")
        cmd.add_argument("--output", required=True)
        cmd.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
        if name in {"evaluate", "mine"}:
            cmd.add_argument("--checkpoint")
            cmd.add_argument("--cache", default=".cache/embeddings")
        if name in {"mine", "train"}:
            cmd.add_argument("--seed", type=int, default=42)
        if name in {"evaluate", "suite"}:
            cmd.add_argument("--split", choices=["validation", "test"], default="validation")
        if name == "train":
            cmd.add_argument("--variant", choices=["standard", "hard", "random"], default="standard")
            cmd.add_argument("--negatives")
            cmd.add_argument("--resume", action="store_true")
    comp = sub.add_parser("compare")
    comp.add_argument("--data", required=True)
    comp.add_argument("--evaluation", action="append", required=True, metavar="LABEL=PATH")
    comp.add_argument("--output", required=True)
    comp.add_argument("--samples", type=int, default=5000)
    audit = sub.add_parser("audit")
    audit.add_argument("--data", required=True)
    audit.add_argument("--evaluation", required=True)
    audit.add_argument("--output", required=True)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    smoke.add_argument("--model-path", help="Use a previously cached local encoder")
    sub.add_parser("doctor")
    return p


def suite(data, config, output, device="auto", split="validation"):
    """Restartable orchestration; completed compatible work is reused."""
    from .common import digest
    from .data import load_data
    from .mining import mine
    from .training import train
    from .retrieval import evaluate
    from .reporting import compare
    out = Path(output)
    _, _, manifest = load_data(data)
    identity = {"data_sha256": manifest["content_sha256"], "config": config, "split": split, "device": device}
    if (out / "suite.json").exists():
        if read_json(out / "suite.json") != identity:
            raise ValueError("Existing suite uses a different config/data/split/device")
    else:
        write_json(out / "suite.json", identity)
    if not (out / "negatives/manifest.json").exists():
        mine(data, config, out / "negatives", seed=42, device=device)
    if not (out / "pretrained/metrics.json").exists():
        evaluate(data, config, out / "pretrained", split, device=device)
    summary = []
    for seed in config["seeds"]:
        evaluations = {"standard": out / f"standard-{seed}/evaluation",
                       "hard": out / f"hard-{seed}/evaluation",
                       "random": out / f"random-{seed}/evaluation",
                       "pretrained": out / "pretrained"}
        for variant in ("standard", "hard", "random"):
            run = out / f"{variant}-{seed}"
            if not (run / "status.json").exists() or read_json(run / "status.json")["status"] != "complete":
                result = train(data, config, run, variant, out / "negatives", seed, device,
                               resume=(run / "checkpoint.pt").exists())
                if result["status"] != "complete":
                    return {"status": "interrupted", "run": str(run)}
            if not (run / "evaluation/metrics.json").exists():
                evaluate(data, config, run / "evaluation", split, run / "model", device)
        runs = [read_json(out / f"{v}-{seed}/run.json") for v in ("standard", "hard", "random")]
        if len({r["batch_sequence_sha256"] for r in runs}) != 1:
            raise ValueError("Training query batches differ across variants")
        comparison_dir = out / f"comparison-{seed}"
        if not comparison_dir.exists():
            compare(data, evaluations, comparison_dir, config["bootstrap_samples"], seed)
        for variant, path in evaluations.items():
            summary.append({"seed": seed, "variant": variant, **read_json(path / "metrics.json")["metrics"]})
    import numpy as np
    aggregates = {}
    for variant in ("pretrained", "standard", "hard", "random"):
        rows = [r for r in summary if r["variant"] == variant]
        aggregates[variant] = {metric: {"mean": float(np.mean([r[metric] for r in rows])),
                                       "sample_std": float(np.std([r[metric] for r in rows], ddof=1)) if len(rows) > 1 and variant != "pretrained" else None}
                               for metric in ("recall_at_5", "mrr_at_10")}
    result = {"status": "complete", "purpose": manifest["purpose"], "split": split,
              "seeds": config["seeds"], "per_run": summary, "aggregate": aggregates,
              "note": "Pretrained is evaluated once; repeated table entries are not independent runs."}
    write_json(out / "summary.json", result)
    return result


def main():
    args = vars(build_parser().parse_args())
    command = args.pop("command")
    if "config" in args:
        args["config"] = read_json(args["config"])
    if command == "toy":
        from .data import toy_dataset
        result = toy_dataset(**args)
    elif command == "validate":
        from .data import load_data, validate
        pages, queries, _ = load_data(args["data"])
        result = validate(pages, queries)
    elif command == "prepare-vidore":
        from .prepare import prepare_vidore
        result = prepare_vidore(**args)
    elif command == "prepare-local":
        from .local import prepare_local
        result = prepare_local(**args)
    elif command == "annotate":
        from .annotations import annotate
        result = annotate(**args)
    elif command == "finalize":
        from .finalize import finalize
        result = finalize(**args)
    elif command == "evaluate":
        from .retrieval import evaluate
        result = evaluate(**args)
    elif command == "mine":
        from .mining import mine
        result = mine(**args)
    elif command == "train":
        from .training import train
        args["negatives_dir"] = args.pop("negatives")
        result = train(**args)
    elif command == "suite":
        result = suite(**args)
    elif command == "compare":
        from .reporting import compare
        evaluations = dict(item.split("=", 1) for item in args.pop("evaluation"))
        result = compare(evaluations=evaluations, **args)
    elif command == "audit":
        from .reporting import export_audit
        result = export_audit(**args)
    elif command == "smoke":
        from .smoke import run_smoke
        result = run_smoke(**args)
    elif command == "doctor":
        import importlib.metadata
        import platform
        import shutil
        import torch
        result = {"platform": platform.platform(), "torch": torch.__version__, "cuda": torch.cuda.is_available(),
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "tesseract": shutil.which("tesseract"), "swift": shutil.which("swift"),
                  "packages": {p: importlib.metadata.version(p) for p in ["sentence-transformers", "transformers", "datasets", "numpy"]}}
    print(json.dumps(result, indent=2, allow_nan=False))
    if isinstance(result, dict) and result.get("status") == "interrupted":
        raise SystemExit(75)


if __name__ == "__main__":
    main()
