"""Apply explicit human page-kind labels without editing frozen datasets in place."""
import csv
from pathlib import Path
from .common import digest, refuse_existing
from .data import load_data, save_data


def annotate(data, audit_csv, output):
    refuse_existing(output)
    pages, queries, manifest = load_data(data)
    pmap = {p["page_id"]: p for p in pages}
    annotations = {}
    with open(audit_csv, newline="") as handle:
        for row in csv.DictReader(handle):
            kind = row.get("page_kind", "").strip()
            if not kind:
                continue
            if kind not in {"text", "table", "figure", "mixed"}:
                raise ValueError(f"Invalid page_kind {kind!r}")
            pid = row["positive_page_id"]
            if pid not in pmap:
                raise ValueError("Audit page outside dataset")
            if pid in annotations and annotations[pid] != kind:
                raise ValueError("Conflicting labels for a page")
            annotations[pid] = kind
    if not annotations:
        raise ValueError("No completed page_kind annotations")
    for pid, kind in annotations.items():
        pmap[pid]["kind"] = kind
    manifest["parent_content_sha256"] = manifest["content_sha256"]
    manifest["page_kind_annotation_sha256"] = digest(annotations)
    manifest["page_kind_annotation_count"] = len(annotations)
    return save_data(output, pages, queries, manifest)
