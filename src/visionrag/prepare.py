"""Bounded ViDoRe import with pinned revisions and resumable OCR."""
import io
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import deque
from .common import digest, normalize, read_json, write_json, refuse_existing, provenance
from .data import grouped_splits, save_data

TRAIN_REPO = "vidore/colpali_train_set"
TEST_REPO = "vidore/syntheticDocQA_energy_test"
LICENSE_URL = "https://huggingface.co/datasets/vidore/colpali_train_set#license"


def document_id(filename):
    match = re.search(r"([^/]+\.pdf)/page_\d+\.[a-z]+$", filename)
    if not match:
        raise ValueError(f"Cannot determine original PDF document ID from {filename!r}")
    return match.group(1)


def ocr_image(image, backend, project_root):
    if backend == "tesseract":
        import pytesseract
        if not shutil.which("tesseract"):
            raise RuntimeError("Tesseract executable missing. Install in the user environment or use --ocr macos on Mac.")
        return pytesseract.image_to_string(image, lang="eng", config="--psm 3")
    if backend == "macos":
        try:
            import Vision
            from Foundation import NSData
        except ImportError as exc:
            raise RuntimeError("Install the macos extra: pip install -e '.[macos]'") from exc
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        raw = buffer.getvalue()
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setRecognitionLanguages_(["en-US"])
        request.setUsesLanguageCorrection_(True)
        request.setUsesCPUOnly_(True)
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
            NSData.dataWithBytes_length_(raw, len(raw)), {})
        success, error = handler.performRequests_error_([request], None)
        if not success:
            raise RuntimeError(f"macOS Vision OCR failed: {error}")
        return "\n".join(str(observation.topCandidates_(1)[0].string()) for observation in request.results()
                         if observation.topCandidates_(1))
    raise ValueError("Unknown OCR backend")


def prepare_vidore(output, cache, train_cap=2000, validation_cap=300, test_cap=500,
                   scan_train=12000, scan_test=1000, seed=42, ocr="tesseract",
                   train_revision=None, test_revision=None, workers=1):
    """Stream only the synthetic energy slice. Cap queries after document grouping.

    Scan limits bound downloads, not final dataset sizes. Each scanned unique page
    is OCR'd once. Cached OCR is keyed by decoded image pixels and backend.
    """
    from datasets import Image, load_dataset
    from huggingface_hub import HfApi
    refuse_existing(Path(output) / "manifest.json")
    if min(train_cap, validation_cap, test_cap, scan_train, scan_test) < 1:
        raise ValueError("All limits must be positive")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if ocr == "macos" and workers != 1:
        raise ValueError("Parallel OCR is supported for Tesseract; use workers=1 for macOS Vision")
    api = HfApi()
    train_revision = api.dataset_info(TRAIN_REPO, revision=train_revision).sha
    test_revision = api.dataset_info(TEST_REPO, revision=test_revision).sha
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parents[2]
    rows_by_query = {}
    pages = {}
    empty_pages = 0
    unusable_query_rows = {"test": 0, "development": 0}
    started = time.monotonic()
    cache_locks = {}
    stats_lock = threading.Lock()
    stats = {"cache_hits": 0, "ocr_pages": 0}

    def process_page(image_value, filename, role):
        from PIL import Image as PILImage
        import hashlib
        pid = digest(filename)[:24]
        doc_id = document_id(filename)
        with (PILImage.open(io.BytesIO(image_value["bytes"])) if image_value.get("bytes")
              else PILImage.open(image_value["path"])) as original:
            image = original.convert("RGB")
        try:
            image_hash = hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()
            cache_path = cache / f"{image_hash}-{ocr}.json"
            with stats_lock:
                lock = cache_locks.setdefault(image_hash, threading.Lock())
            # Different filenames can contain the same pixels. Serialize access
            # to their shared cache entry, including its atomic temporary file.
            with lock:
                if cache_path.exists():
                    text = read_json(cache_path)["text"]
                    counter = "cache_hits"
                else:
                    text = ocr_image(image, ocr, root).strip()
                    write_json(cache_path, {"text": text, "ocr": ocr, "image_sha256": image_hash})
                    counter = "ocr_pages"
                with stats_lock:
                    stats[counter] += 1
            image_path = Path(output) / "images" / f"{pid}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if not image_path.exists():
                image.save(image_path)
            return {"page_id": pid, "doc_id": doc_id, "text": text,
                    "split": role, "kind": "unknown", "extraction": ocr,
                    "image_path": str(Path("images") / f"{pid}.png"), "image_sha256": image_hash,
                    "source_filename": filename}
        finally:
            image.close()

    def import_role(pool, repo, hf_split, rev, role, limit):
        print(f"{role}: opening dataset; OCR workers={workers}", flush=True)
        dataset = load_dataset(repo, split=hf_split, revision=rev, streaming=True)
        dataset = dataset.cast_column("image", Image(decode=False))
        scheduled = set()
        pending = deque()
        query_rows = []
        accepted = 0

        def collect_one():
            page = pending.popleft().result()
            pages[page["page_id"]] = page

        for row in dataset:
            filename = row.get("image_filename") or ""
            if role == "development" and not (row.get("source") == "pdf" and "/energy_train/" in filename):
                continue
            if accepted >= limit:
                break
            accepted += 1
            pid = digest(filename)[:24]
            if pid not in pages and pid not in scheduled:
                scheduled.add(pid)
                pending.append(pool.submit(process_page, row["image"], filename, role))
            query_rows.append((pid, row.get("query")))
            # Bound decoded/queued page memory. Collect in source order so the
            # resulting data and split assignments do not depend on task timing.
            if len(pending) >= workers * 2:
                collect_one()
            if accepted % 50 == 0:
                with stats_lock:
                    snapshot = dict(stats)
                print(f"{role}: scanned {accepted}, completed pages {len(pages)}, "
                      f"pending {len(pending)}, cache hits {snapshot['cache_hits']}, "
                      f"new OCR {snapshot['ocr_pages']}, elapsed {time.monotonic()-started:.0f}s", flush=True)
        while pending:
            collect_one()
        print(f"{role}: completed {accepted} rows; total completed pages {len(pages)}", flush=True)
        return query_rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for repo, hf_split, rev, role, limit in [
        (TEST_REPO, "test", test_revision, "test", scan_test),
        (TRAIN_REPO, "train", train_revision, "development", scan_train),
        ]:
            for pid, raw_query in import_role(pool, repo, hf_split, rev, role, limit):
                if not pages[pid]["text"].strip():
                    empty_pages += 1
                    continue
                # Keep unlabeled usable pages as distractors, never as fake queries.
                if not isinstance(raw_query, str) or not raw_query.strip():
                    unusable_query_rows[role] += 1
                    continue
                qtext = raw_query.strip()
                qid = digest([role, normalize(qtext)])[:24]
                if qid not in rows_by_query:
                    rows_by_query[qid] = {"query_id": qid, "text": qtext, "split": role, "relevant_page_ids": []}
                if pid not in rows_by_query[qid]["relevant_page_ids"]:
                    rows_by_query[qid]["relevant_page_ids"].append(pid)
    # Protect official held-out documents and exact content from development contamination.
    test_pages = [p for p in pages.values() if p["split"] == "test" and p["text"].strip()]
    protected_docs = {p["doc_id"] for p in test_pages}
    protected_texts = {digest(normalize(p["text"])) for p in test_pages}
    protected_images = {p["image_sha256"] for p in test_pages}
    dev = [p for p in pages.values() if p["split"] == "development" and p["text"].strip()]
    banned_docs = protected_docs | {p["doc_id"] for p in dev if
                                   digest(normalize(p["text"])) in protected_texts or
                                   p["image_sha256"] in protected_images}
    dev = [p for p in dev if p["doc_id"] not in banned_docs]
    assignment = grouped_splits(dev, validation_cap / (train_cap + validation_cap), seed)
    for p in dev:
        p["split"] = assignment[p["doc_id"]]
    kept = {p["page_id"]: p for p in test_pages + dev}
    candidates = []
    test_qtexts = {normalize(q["text"]) for q in rows_by_query.values() if q["split"] == "test"}
    for q in rows_by_query.values():
        if q["split"] == "development" and normalize(q["text"]) in test_qtexts:
            continue
        pids = [pid for pid in q["relevant_page_ids"] if pid in kept]
        splits = {kept[pid]["split"] for pid in pids}
        # Ambiguous cross-split query annotations are discarded, not relabeled.
        if len(splits) != 1:
            continue
        q["relevant_page_ids"] = pids
        q["split"] = splits.pop()
        candidates.append(q)
    import random
    selected = []
    for split, cap in [("train", train_cap), ("validation", validation_cap), ("test", test_cap)]:
        subset = sorted([q for q in candidates if q["split"] == split], key=lambda q: q["query_id"])
        random.Random(seed).shuffle(subset)
        selected.extend(subset[:cap])
    if any(not any(q["split"] == s for q in selected) for s in ("train", "validation", "test")):
        raise ValueError("Insufficient independent data. Increase scan limits; do not silently use a leaky split.")
    manifest = {"purpose": "research", "source": "ViDoRe synthetic energy pages",
                "license": "Synthetic subset released without usage restrictions per publisher card; test card MIT",
                "license_url": LICENSE_URL, "train_repo": TRAIN_REPO, "train_revision": train_revision,
                "test_repo": TEST_REPO, "test_revision": test_revision, "seed": seed,
                "requested_query_caps": {"train": train_cap, "validation": validation_cap, "test": test_cap},
                "scan_limits": {"train": scan_train, "test": scan_test},
                "empty_page_query_rows": empty_pages, "ocr_backend": ocr,
                "ocr_workers": workers, "ocr_cache_stats": stats,
                "preparation_seconds": time.monotonic() - started,
                "unusable_query_rows": unusable_query_rows,
                "unusable_query_policy": "Skip missing, null, non-string or blank queries; retain usable pages as distractors",
                "pool_policy": "All imported usable pages per split, including unqueried distractors",
                "deduplication": "Document ID, exact normalized OCR text, exact decoded image hash; no near-duplicate guarantee",
                "provenance": provenance()}
    return save_data(output, list(kept.values()), selected, manifest)
