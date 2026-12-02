import copy
import numpy as np
import pytest
import torch
from visionrag.data import toy_dataset, load_data, validate, grouped_splits
from visionrag.retrieval import query_metrics, rank_scores
from visionrag.mining import choose_negative
from visionrag.training import candidate_batch, contrastive_loss
from visionrag.reporting import bootstrap_delta


@pytest.fixture
def fixture_data(tmp_path):
    toy_dataset(tmp_path / "data")
    return load_data(tmp_path / "data")


def test_document_and_content_leakage_are_rejected(fixture_data):
    pages, queries, _ = fixture_data
    altered = copy.deepcopy(pages)
    train = next(p for p in altered if p["split"] == "train")
    test = next(p for p in altered if p["split"] == "test")
    test["doc_id"] = train["doc_id"]
    with pytest.raises(ValueError, match="Document leakage"):
        validate(altered, queries)
    test["doc_id"] = "separate-doc"
    test["text"] = train["text"].upper() + "   "
    with pytest.raises(ValueError, match="Duplicate page content"):
        validate(altered, queries)


def test_identical_content_joins_whole_documents():
    pages = [{"page_id": "a", "doc_id": "d1", "text": "Shared text"},
             {"page_id": "b", "doc_id": "d2", "text": "shared text"},
             {"page_id": "c", "doc_id": "d3", "text": "independent"}]
    split = grouped_splits(pages, 0.5, 42)
    assert split["d1"] == split["d2"]
    assert split["d1"] != split["d3"]


def test_multi_relevant_metrics_and_stable_ties():
    result = query_metrics(["wrong", "a", "x", "y", "z", "b"], ["a", "b"])
    assert result == {"recall_at_5": 0.5, "hit_at_5": 1.0, "mrr_at_10": 0.5}
    assert query_metrics(["x"], ["a"])["mrr_at_10"] == 0
    assert rank_scores(np.array([1., 1., 0.]), ["a", "b", "c"], 2) == ["a", "b"]


def test_miner_excludes_relevant_documents(fixture_data):
    import random
    pages, queries, _ = fixture_data
    pages = [p for p in pages if p["split"] == "train"]
    q = next(q for q in queries if q["split"] == "train")
    pmap = {p["page_id"]: p for p in pages}
    doc = pmap[q["relevant_page_ids"][0]]["doc_id"]
    scores = np.array([10. if p["doc_id"] == doc else 0. for p in pages])
    for hard in [True, False]:
        pid, _ = choose_negative(q, pages, scores, random.Random(42), hard)
        assert pmap[pid]["doc_id"] != doc


def test_known_relevant_pages_are_masked_not_pushed_away():
    batch = [{"query_id": "q1", "relevant_page_ids": ["a", "b"]},
             {"query_id": "q2", "relevant_page_ids": ["b"]}]
    pmap = {p: {"doc_id": p, "split": "train"} for p in ["a", "b", "c"]}
    pids, labels, mask = candidate_batch(batch, pmap, {}, "standard")
    assert pids == ["a", "b"] and mask == [[False, True], [False, False]]
    q = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    p = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    loss = contrastive_loss(q, p, labels, mask, 0.05)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(q.grad).all()


def test_training_rejects_leaked_negative():
    batch = [{"query_id": "q", "relevant_page_ids": ["a"]}]
    pmap = {"a": {"doc_id": "d", "split": "train"}, "b": {"doc_id": "d", "split": "train"}}
    with pytest.raises(ValueError, match="relevant document"):
        candidate_batch(batch, pmap, {"q": {"hard_page_id": "b"}}, "hard")


def test_bootstrap_identical_runs_have_zero_delta():
    result = bootstrap_delta([0., 1., 1.], [0., 1., 1.], ["d1", "d1", "d2"], 50)
    assert result["delta"] == 0 and result["ci95"] == [0, 0]
    assert result["document_groups"] == 2


def test_data_tampering_is_rejected(tmp_path):
    toy_dataset(tmp_path)
    p = tmp_path / "pages.jsonl"
    p.write_text(p.read_text().replace("two hours", "three hours"))
    with pytest.raises(ValueError, match="frozen manifest"):
        load_data(tmp_path)
