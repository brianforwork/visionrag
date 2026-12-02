import csv
import json
import pytest
from visionrag.local import prepare_local
from visionrag.annotations import annotate
from visionrag.data import load_data


def test_local_pdf_import_and_explicit_annotations(tmp_path):
    import pymupdf
    documents, queries = [], []
    for split, topic in [("train", "battery"), ("validation", "wind"), ("test", "solar")]:
        path = tmp_path / f"{split}.pdf"
        pdf = pymupdf.open()
        pdf.new_page().insert_text((72, 72), f"The {topic} project has a useful engineering specification.")
        pdf.save(path)
        pdf.close()
        documents.append({"doc_id": split, "path": path.name, "split": split, "page_indices": [0]})
        queries.append({"query_id": split, "text": f"What is the {topic} specification?",
                        "relevant_page_ids": [f"{split}:0"]})
    spec = tmp_path / "input.json"
    spec.write_text(json.dumps({"source": "test fixture", "license": "project fixture",
                                "documents": documents, "queries": queries}))
    out = tmp_path / "data"
    stats = prepare_local(spec, out)
    assert stats["train"]["pages"] == 1
    pages, _, _ = load_data(out)
    assert all(p["extraction"] == "pymupdf" for p in pages)
    audit = tmp_path / "audit.csv"
    with audit.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["positive_page_id", "page_kind"])
        w.writeheader()
        w.writerow({"positive_page_id": "test:0", "page_kind": "text"})
    annotate(out, audit, tmp_path / "annotated")
    new_pages, _, new_manifest = load_data(tmp_path / "annotated")
    assert next(p for p in new_pages if p["page_id"] == "test:0")["kind"] == "text"
    assert new_manifest["page_kind_annotation_count"] == 1
    assert next(p for p in pages if p["page_id"] == "test:0")["kind"] == "unknown"
