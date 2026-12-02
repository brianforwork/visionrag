import io
import pytest
from types import SimpleNamespace
from PIL import Image
from visionrag.prepare import prepare_vidore
from visionrag.data import load_data


class Stream:
    def __init__(self, rows):
        self.rows = rows

    def cast_column(self, *args):
        return self

    def __iter__(self):
        return iter(self.rows)


@pytest.mark.parametrize("bad_query", [None, "", "   ", 42, "__missing__"])
@pytest.mark.parametrize("workers", [1, 4])
def test_vidore_filtering_portable_images_and_heldout_protection(tmp_path, monkeypatch, bad_query, workers):
    def row(i, role):
        image = Image.new("RGB", (20, 20), (i, i, i))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return {"image": {"bytes": buffer.getvalue()}, "image_filename":
                f"data/pages/energy_{role}/doc{i}.pdf/page_0.jpg", "source": "pdf",
                "query": f"What does document {i} describe?"}
    train = [row(i, "train") for i in range(1, 13)]
    # An academic-source row is ignored even if it appears in the stream.
    bad = row(30, "train")
    bad["source"] = "docvqa"
    train.insert(0, bad)
    test = [row(1, "test"), row(20, "test")]
    unlabeled = row(21, "test")
    if bad_query == "__missing__":
        unlabeled.pop("query")
    else:
        unlabeled["query"] = bad_query
    test.append(unlabeled)
    import datasets
    import huggingface_hub
    monkeypatch.setattr(datasets, "load_dataset", lambda repo, **kw: Stream(test if kw["split"] == "test" else train))
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda *a, **kw: SimpleNamespace(sha="a" * 40))
    monkeypatch.setattr("visionrag.prepare.ocr_image", lambda image, *a: f"Document content {image.getpixel((0,0))[0]}")
    out = tmp_path / "data"
    prepare_vidore(out, tmp_path / "cache", train_cap=8, validation_cap=2, test_cap=2,
                   scan_train=12, scan_test=3, workers=workers)
    pages, queries, manifest = load_data(out)
    assert all("doc30" not in p["doc_id"] for p in pages)
    assert all(p["split"] == "test" for p in pages if p["doc_id"] == "doc1.pdf")
    assert all(not __import__("pathlib").Path(p["image_path"]).is_absolute() for p in pages)
    assert all((out / p["image_path"]).exists() for p in pages)
    assert manifest["train_revision"] == "a" * 40
    assert len([q for q in queries if q["split"] == "test"]) == 2
    assert manifest["unusable_query_rows"] == {"test": 1, "development": 0}
    assert any(p["doc_id"] == "doc21.pdf" for p in pages)
    assert all("21" not in q["text"] for q in queries)
    # A retry uses the existing OCR cache even when copying images to a new output.
    def unexpected_ocr(*args):
        raise AssertionError("Previously cached pages must not be OCR'd again")
    monkeypatch.setattr("visionrag.prepare.ocr_image", unexpected_ocr)
    prepare_vidore(tmp_path / "retry", tmp_path / "cache", train_cap=8, validation_cap=2,
                   test_cap=2, scan_train=12, scan_test=3, workers=workers)
    assert load_data(tmp_path / "retry")[2]["unusable_query_rows"]["test"] == 1


def test_parallel_ocr_overlaps_and_matches_serial_with_shared_pixels(tmp_path, monkeypatch):
    import threading
    import time
    import datasets
    import huggingface_hub

    def row(i, role, pixel=None):
        image = Image.new("RGB", (20, 20), (i if pixel is None else pixel, 0, 0))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return {"image": {"bytes": buffer.getvalue()}, "image_filename":
                f"data/pages/energy_{role}/doc{i}.pdf/page_0.jpg", "source": "pdf",
                "query": f"What does document {i} describe?"}

    train = [row(i, "train") for i in range(1, 17)] + [row(17, "train", pixel=2)]
    test = [row(20, "test"), row(21, "test")]
    monkeypatch.setattr(datasets, "load_dataset", lambda repo, **kw: Stream(test if kw["split"] == "test" else train))
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda *a, **kw: SimpleNamespace(sha="b" * 40))
    lock = threading.Lock()
    counters = {"active": 0, "peak": 0, "calls": 0}

    def fake_ocr(image, *args):
        with lock:
            counters["active"] += 1
            counters["calls"] += 1
            counters["peak"] = max(counters["peak"], counters["active"])
        try:
            time.sleep(0.02)
            return f"Document content {image.getpixel((0,0))[0]}"
        finally:
            with lock:
                counters["active"] -= 1

    monkeypatch.setattr("visionrag.prepare.ocr_image", fake_ocr)
    manifests = []
    for workers in [1, 4]:
        counters.update(active=0, peak=0, calls=0)
        out = tmp_path / f"workers-{workers}"
        prepare_vidore(out, tmp_path / f"cache-{workers}", train_cap=12, validation_cap=2,
                       test_cap=2, scan_train=17, scan_test=2, workers=workers)
        manifests.append(load_data(out)[2])
        assert counters["calls"] == 18  # Shared pixels need only one OCR call.
        assert counters["peak"] == 1 if workers == 1 else counters["peak"] > 1
        assert manifests[-1]["ocr_cache_stats"] == {"cache_hits": 1, "ocr_pages": 18}
    assert manifests[0]["content_sha256"] == manifests[1]["content_sha256"]
