"""Auditable contrastive training with matched batches and resumable checkpoints."""
import json
import random
import signal
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .common import digest, read_json, read_jsonl, write_json, seed_all, provenance
from .data import load_data
from .retrieval import load_encoder


def candidate_batch(batch, pmap, negatives, variant):
    """Use one labeled positive; mask other known positives in the denominator."""
    positive_ids = [sorted(q["relevant_page_ids"])[0] for q in batch]
    pids = list(dict.fromkeys(positive_ids))
    if variant != "standard":
        key = "hard_page_id" if variant == "hard" else "random_page_id"
        for q in batch:
            pid = negatives[q["query_id"]][key]
            if pid not in pmap or pmap[pid]["split"] != "train":
                raise ValueError("Negative outside training pool")
            docs = {pmap[p]["doc_id"] for p in q["relevant_page_ids"]}
            if pid in q["relevant_page_ids"] or pmap[pid]["doc_id"] in docs:
                raise ValueError("Negative belongs to a known relevant document")
            if pid not in pids:
                pids.append(pid)
    labels = [pids.index(pid) for pid in positive_ids]
    mask = [[pid in q["relevant_page_ids"] and j != labels[i] for j, pid in enumerate(pids)]
            for i, q in enumerate(batch)]
    return pids, labels, mask


def contrastive_loss(qvec, pvec, labels, mask, temperature):
    scores = F.normalize(qvec, dim=-1) @ F.normalize(pvec, dim=-1).T / temperature
    scores = scores.masked_fill(torch.as_tensor(mask, device=scores.device, dtype=torch.bool), -torch.inf)
    return F.cross_entropy(scores, torch.as_tensor(labels, device=scores.device, dtype=torch.long))


def validate_config(config):
    for key in ["steps", "batch_size", "max_seq_length", "checkpoint_every"]:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["batch_size"] < 2 or config["temperature"] <= 0 or config["learning_rate"] <= 0:
        raise ValueError("Need batch >=2 and positive temperature/learning rate")
    if not 0 <= config["warmup_steps"] < config["steps"]:
        raise ValueError("Warmup must be less than total steps")


def train(data, config, output, variant="standard", negatives_dir=None, seed=42,
          device="auto", resume=False):
    validate_config(config)
    if variant not in {"standard", "hard", "random"}:
        raise ValueError("Unknown training variant")
    torch.set_num_threads(config.get("torch_threads", 4))
    seed_all(seed)
    pages, queries, manifest = load_data(data)
    queries = sorted([q for q in queries if q["split"] == "train"], key=lambda q: q["query_id"])
    pmap = {p["page_id"]: p for p in pages if p["split"] == "train"}
    if len(queries) < config["batch_size"]:
        raise ValueError("Training query count is smaller than batch_size")
    negatives, neg_hash = {}, None
    if variant != "standard":
        if negatives_dir is None:
            raise ValueError("Hard/random training requires --negatives")
        nm = read_json(Path(negatives_dir) / "manifest.json")
        rows = read_jsonl(Path(negatives_dir) / "negatives.jsonl")
        if nm["data_sha256"] != manifest["content_sha256"] or digest(rows) != nm["negatives_sha256"]:
            raise ValueError("Mined negatives do not match this dataset or were modified")
        negatives = {n["query_id"]: n for n in rows}
        if not all(q["query_id"] in negatives for q in queries):
            raise ValueError("Missing negatives for training queries")
        neg_hash = nm["negatives_sha256"]
    identity = {"config": config, "variant": variant, "seed": seed, "sampler": "shuffled_epochs_drop_last",
                "data_sha256": manifest["content_sha256"], "negatives_sha256": neg_hash}
    out = Path(output)
    if out.exists() and not resume:
        raise ValueError("Training output exists; use a new directory or --resume")
    if resume and not (out / "checkpoint.pt").exists():
        raise ValueError("No checkpoint to resume")
    out.mkdir(parents=True, exist_ok=True)
    model = load_encoder(config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(optimizer, config["warmup_steps"], config["steps"])
    rng = random.Random(seed)  # Independent batch sampling, identical for all variants.
    plan = []
    while len(plan) < config["steps"]:
        epoch = list(queries)
        rng.shuffle(epoch)
        for offset in range(0, len(epoch) - config["batch_size"] + 1, config["batch_size"]):
            plan.append(epoch[offset:offset + config["batch_size"]])
            if len(plan) == config["steps"]:
                break
    start_step, elapsed, batch_ids, history = 0, 0.0, [], []
    if resume:
        # Only load this project's own trusted local checkpoint, never downloaded pickle files.
        state = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Resume config, dataset, seed, variant, or negative list changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for os in optimizer.state.values():
            for k, v in os.items():
                if isinstance(v, torch.Tensor):
                    os[k] = v.to(model.device)
        scheduler.load_state_dict(state["scheduler"])
        start_step, elapsed = state["step"], state["elapsed_seconds"]
        batch_ids, history = state["batch_ids"], state["history"]
        rng.setstate(state["batch_rng"])
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    write_json(out / "run.json", {**identity, "purpose": manifest["purpose"], "provenance": provenance(),
                                 "device": str(model.device), "status": "running"})
    stop = {"requested": False}

    def request_stop(signum, frame):
        stop["requested"] = True

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        previous[sig] = signal.signal(sig, request_stop)
    segment_start = time.perf_counter()

    def checkpoint(step):
        state = {"identity": identity, "step": step, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "elapsed_seconds": elapsed + time.perf_counter() - segment_start,
                 "batch_ids": batch_ids, "history": history, "batch_rng": rng.getstate(),
                 "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                 "numpy_rng": np.random.get_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        tmp = out / "checkpoint.tmp"
        torch.save(state, tmp)
        tmp.replace(out / "checkpoint.pt")
        write_json(out / "history.json", history)

    model.train()
    step = start_step
    try:
        for step0 in range(start_step, config["steps"]):
            if stop["requested"]:
                checkpoint(step0)
                write_json(out / "status.json", {"status": "interrupted", "completed_steps": step0})
                return {"status": "interrupted", "completed_steps": step0}
            batch = plan[step0]
            pids, labels, mask = candidate_batch(batch, pmap, negatives, variant)
            batch_ids.append([q["query_id"] for q in batch])
            optimizer.zero_grad(set_to_none=True)
            qfeatures = {k: v.to(model.device) for k, v in model.tokenize([q["text"] for q in batch]).items()}
            pfeatures = {k: v.to(model.device) for k, v in model.tokenize([pmap[p]["text"] for p in pids]).items()}
            qvec = model(qfeatures)["sentence_embedding"]
            pvec = model(pfeatures)["sentence_embedding"]
            loss = contrastive_loss(qvec, pvec, labels, mask, config["temperature"])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError("Nonfinite gradient")
            optimizer.step()
            scheduler.step()
            step = step0 + 1
            history.append({"step": step, "loss": float(loss.detach().cpu()),
                            "candidate_pages": len(pids), "learning_rate": scheduler.get_last_lr()[0]})
            if step == 1 or step % 10 == 0:
                print(f"{variant} seed={seed} step={step}/{config['steps']} loss={history[-1]['loss']:.4f}", flush=True)
            if step % config["checkpoint_every"] == 0:
                checkpoint(step)
        checkpoint(step)
        model.save(str(out / "model"), safe_serialization=True)
        total = elapsed + time.perf_counter() - segment_start
        result = {**identity, "purpose": manifest["purpose"], "status": "complete", "completed_steps": step,
                  "seconds": total, "seconds_per_step": total / max(step, 1),
                  "query_positive_exposures": step * config["batch_size"],
                  "batch_sequence_sha256": digest(batch_ids), "device": str(model.device),
                  "final_loss": history[-1]["loss"], "provenance": provenance()}
        write_json(out / "run.json", result)
        write_json(out / "status.json", {"status": "complete", "completed_steps": step})
        return result
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
