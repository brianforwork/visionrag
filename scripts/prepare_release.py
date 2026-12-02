"""Export compact research evidence, without dataset page images or full OCR text."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, str):
        return value.replace(str(ROOT), "${PROJECT_ROOT}").replace(
            "/home/d/dungho/visionrag", "${PROJECT_ROOT}")
    return value


def main():
    OUT.mkdir(exist_ok=True)
    exports = []

    def export(src, dest):
        target = OUT / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".json":
            target.write_text(json.dumps(clean(json.loads(src.read_text())), indent=2) + "\n")
        else:
            shutil.copyfile(src, target)
        exports.append({"source": str(src.relative_to(ROOT)), "export": str(target.relative_to(ROOT)),
                        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                        "export_sha256": hashlib.sha256(target.read_bytes()).hexdigest()})

    test = ROOT / "runs/gaivi-final-test"
    train = ROOT / "runs/gaivi-full-validation"
    for src in sorted(test.rglob("*")):
        if src.is_file() and src.name in {"summary.json", "metrics.json", "per_query.jsonl", "comparisons.json", "results.csv", "finalize.json"}:
            export(src, Path("test") / src.relative_to(test))
    for src in sorted(train.rglob("*")):
        if src.is_file() and src.name in {"summary.json", "run.json", "history.json", "metrics.json", "per_query.jsonl"}:
            export(src, Path("validation") / src.relative_to(train))
    for name in ["audit_summary.json", "review_annotations.json", "verified_results.json"]:
        export(ROOT / "runs/presentation-evidence" / name, Path("audit") / name)
    export(ROOT / "data/gaivi-energy/manifest.json", Path("data_manifest.json"))
    for name in ["negative_audit_reviewed.csv", "evaluation_audit_reviewed.csv"]:
        src = ROOT / "runs/presentation-evidence" / name
        with src.open(newline="") as f:
            reader = csv.DictReader(f)
            fields = [k for k in reader.fieldnames if k not in {"negative_text", "positive_text", "image_path"}]
            rows = [{k: r[k] for k in fields} for r in reader]
        target = OUT / "audit" / name
        with target.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        exports.append({"source": str(src.relative_to(ROOT)), "export": str(target.relative_to(ROOT)),
                        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                        "export_sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    (OUT / "export_manifest.json").write_text(json.dumps({
        "policy": "Compact evidence export. Absolute project paths replaced in JSON. Full OCR text, images, weights and caches excluded. Original local files unchanged.",
        "files": exports}, indent=2) + "\n")
    print(f"Exported {len(exports)} evidence files to {OUT}")


if __name__ == "__main__":
    main()
