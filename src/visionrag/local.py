"""Import licensed local PDFs plus query annotations with explicit document splits."""
from pathlib import Path
from .common import read_json, digest, refuse_existing
from .data import save_data
from .prepare import ocr_image


def prepare_local(spec, output, ocr="tesseract"):
    import pymupdf
    from PIL import Image
    refuse_existing(output)
    source = Path(spec).resolve()
    metadata = read_json(source)
    if not metadata.get("license") or not metadata.get("source"):
        raise ValueError("A local dataset spec needs explicit license and source fields")
    pages = {}
    for doc in metadata["documents"]:
        path = source.parent / doc["path"]
        with pymupdf.open(path) as pdf:
            for n in doc["page_indices"]:
                page = pdf[n]
                text = page.get_text(sort=True).strip()
                method = "pymupdf"
                if not text:
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                    image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    text = ocr_image(image, ocr, Path(__file__).parents[2]).strip()
                    method = ocr
                pid = f"{doc['doc_id']}:{n}"
                if pid in pages:
                    raise ValueError("Duplicate local page")
                pages[pid] = {"page_id": pid, "doc_id": doc["doc_id"], "split": doc["split"],
                              "text": text, "kind": "unknown", "extraction": method,
                              "source_filename": str(path), "page_index": n}
    queries = metadata["queries"]
    for q in queries:
        splits = {pages[pid]["split"] for pid in q["relevant_page_ids"]}
        if len(splits) != 1:
            raise ValueError("A query spans multiple splits")
        q["split"] = splits.pop()
    return save_data(output, list(pages.values()), queries,
                     {"purpose": "research", "source": metadata["source"], "license": metadata["license"],
                      "input_spec_sha256": digest(metadata), "page_index_convention": "zero-based"})
