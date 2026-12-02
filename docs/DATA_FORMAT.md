# Data format

Each dataset directory contains `pages.jsonl`, `queries.jsonl`, `manifest.json`.
Files are UTF-8, one JSON object per line. A frozen content fingerprint covers
all page/query fields, including annotations; edits require a new manifest.

Page example:

```json
{"page_id":"paper-123:0","doc_id":"paper-123","text":"Extracted text from the page.","split":"train","kind":"unknown","extraction":"pymupdf","image_path":"images/paper-123-0.png"}
```

Required: stable unique page ID, original document ID, nonempty text, and split
(`train`, `validation`, `test`). Optional `kind`: `text`, `table`, `figure`,
`mixed`, or `unknown`. Image paths are relative to the data directory for
portability; absolute paths are also understood by audit exports. Extracted
text must come from the page, not its query answer or generated prompt.

Query example:

```json
{"query_id":"q123","text":"How long does charging take?","relevant_page_ids":["paper-123:0"],"split":"train"}
```

Every relevant ID must exist in the same split. Multiple relevant pages are
supported. Do not label another valid answer as a negative. Query IDs are unique
and normalized duplicate query text cannot appear across splits.

For local PDF import, write a spec with source/license, documents and queries:

```json
{
  "source": "Description or URL of your permitted document source",
  "license": "Exact applicable permission or license",
  "documents": [
    {"doc_id":"train-doc","path":"train.pdf","split":"train","page_indices":[0,1]},
    {"doc_id":"val-doc","path":"validation.pdf","split":"validation","page_indices":[0]},
    {"doc_id":"test-doc","path":"test.pdf","split":"test","page_indices":[0]}
  ],
  "queries": [
    {"query_id":"q1","text":"A query about training page zero","relevant_page_ids":["train-doc:0"]},
    {"query_id":"q2","text":"A query about validation","relevant_page_ids":["val-doc:0"]},
    {"query_id":"q3","text":"A query about testing","relevant_page_ids":["test-doc:0"]}
  ]
}
```

Paths are relative to the spec file. PDF page indices are **zero-based**. Page
IDs become `doc_id:page_index`. Local splits are explicit; the validator rejects
cross-split documents/content. This example is a schema illustration, not
enough data for training. Native PDF text is preferred; empty pages use the
selected OCR backend. OCR errors are not silently replaced with answer text.
