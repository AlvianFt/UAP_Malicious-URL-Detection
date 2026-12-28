"""Quick checks that preprocessing and the three character models work: `pdm run python -m pytest` or run this file."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from malicious_url_detection.models import build_char_model  # noqa: E402
from malicious_url_detection.preprocessing import CharTokenizer, normalize_url  # noqa: E402


def test_normalize_url_strips_scheme_and_www():
    assert normalize_url("https://www.example.com/a") == "example.com/a"
    assert normalize_url("HTTP://WWW2.Example.com") == "Example.com"
    assert normalize_url("example.com/path?q=1") == "example.com/path?q=1"
    assert normalize_url("  'ftp://files.example.org' ") == "files.example.org"


def test_tokenizer_round_trip(tmp_path=Path("_tmp_tok.json")):
    tok = CharTokenizer.fit(["abc.com", "abd.org"] * 5, max_len=10, min_freq=1)
    ids, lengths = tok.encode(["abc.com/xyz-long-path"], add_cls=True)
    assert ids.shape == (1, 10) and lengths.item() == 10 and ids[0, 0].item() == CharTokenizer.CLS
    tok.save(tmp_path)
    assert CharTokenizer.load(tmp_path).vocab == tok.vocab
    tmp_path.unlink()


def test_char_models_forward():
    tok = CharTokenizer.fit(["paypal.com/login", "example.org"] * 5, max_len=32, min_freq=1)
    for arch, add_cls in [("lstm", False), ("gru", False), ("transformer", True)]:
        extra = {"max_len": 32, "d_model": 32, "nhead": 2, "num_layers": 1, "ff_dim": 64} if arch == "transformer" else {"hidden_dim": 16}
        model = build_char_model(arch, {"vocab_size": tok.vocab_size, "num_classes": 4, **extra}).eval()
        ids, lengths = tok.encode(["paypal.com/login", "a.b"], add_cls=add_cls)
        with torch.no_grad():
            out = model(ids, lengths)
        assert out.shape == (2, 4), arch


if __name__ == "__main__":
    test_normalize_url_strips_scheme_and_www()
    test_tokenizer_round_trip()
    test_char_models_forward()
    print("all tests passed")
