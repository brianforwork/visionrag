"""A real tiny encoder tests exact CPU checkpoint recovery without downloads."""
import signal
import torch
from visionrag.common import read_json
from visionrag.data import toy_dataset
from visionrag.training import train


def make_encoder(path):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from sentence_transformers import SentenceTransformer, models
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "is", "what", "battery", "solar",
             "wind", "hydro", "nuclear", "thermal", "geothermal", "biomass", "train", "hours", "two", "system"]
    path.mkdir()
    (path / "vocab.txt").write_text("\n".join(vocab))
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"))
    tokenizer.save_pretrained(path)
    torch.manual_seed(7)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=32, max_position_embeddings=128)).save_pretrained(path)
    transformer = models.Transformer(str(path), max_seq_length=64)
    model = SentenceTransformer(modules=[transformer, models.Pooling(16)], device="cpu")
    dest = path.parent / "encoder"
    model.save(str(dest))
    return dest


def test_interrupted_training_matches_uninterrupted(tmp_path, monkeypatch):
    encoder = make_encoder(tmp_path / "bert")
    data = tmp_path / "data"
    toy_dataset(data)
    cfg = {"model": str(encoder), "revision": None, "max_seq_length": 64, "batch_size": 4,
           "steps": 3, "learning_rate": 0.0002, "weight_decay": 0.01, "warmup_steps": 0,
           "temperature": 0.05, "checkpoint_every": 1, "torch_threads": 1}
    uninterrupted = train(data, cfg, tmp_path / "full", device="cpu")
    original = torch.optim.AdamW.step
    calls = {"n": 0}

    def stop_after_step(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            signal.raise_signal(signal.SIGTERM)
        return result

    with monkeypatch.context() as m:
        m.setattr(torch.optim.AdamW, "step", stop_after_step)
        interrupted = train(data, cfg, tmp_path / "resumed", device="cpu")
    assert interrupted["status"] == "interrupted"
    resumed = train(data, cfg, tmp_path / "resumed", device="cpu", resume=True)
    assert uninterrupted["batch_sequence_sha256"] == resumed["batch_sequence_sha256"]
    assert read_json(tmp_path / "full/history.json") == read_json(tmp_path / "resumed/history.json")
    a = torch.load(tmp_path / "full/checkpoint.pt", weights_only=False, map_location="cpu")["model"]
    b = torch.load(tmp_path / "resumed/checkpoint.pt", weights_only=False, map_location="cpu")["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
