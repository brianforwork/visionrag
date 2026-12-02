"""Small real-model integration test, explicitly separate from research data."""
import time
from pathlib import Path
from .common import read_json, write_json, refuse_existing
from .data import toy_dataset


def run_smoke(output, device="cpu", model_path=None):
    from .cli import suite
    refuse_existing(output)
    root = Path(__file__).parents[2]
    cfg = read_json(root / "configs/pilot.json")
    cfg.update({"steps": 2, "warmup_steps": 0, "checkpoint_every": 1, "batch_size": 4,
                "max_seq_length": 64, "encode_batch_size": 8, "bootstrap_samples": 100, "seeds": [42]})
    if model_path:
        cfg["model"] = str(Path(model_path).resolve())
        cfg["revision"] = None
    start = time.perf_counter()
    out = Path(output)
    toy_dataset(out / "data")
    result = suite(out / "data", cfg, out / "experiment", device)
    result = {"status": result["status"], "purpose": "smoke_test_only", "seconds": time.perf_counter() - start,
              "under_ten_minutes": time.perf_counter() - start < 600,
              "checks": ["data validation", "pretrained retrieval", "mining", "standard/hard/random training",
                         "checkpoint writes", "matched batch sequences", "evaluation", "comparison and plot export"]}
    write_json(out / "smoke_result.json", result)
    return result
