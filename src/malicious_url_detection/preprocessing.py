"""URL cleaning and character-level tokenization shared by the notebook and the web app."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import torch

CLASSES: list[str] = ["benign", "defacement", "phishing", "malware"]
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_WWW_RE = re.compile(r"^www\d*\.", re.IGNORECASE)


def normalize_url(url: str) -> str:
    """Remove formatting that differs between the dataset's sources.

    The dataset merges several sources, and some of them store URLs with
    ``http://`` or ``www.`` while others do not. Left in place, that prefix
    lets a model guess the source (and therefore the label) instead of
    learning what the URL itself looks like. We strip the scheme and a
    leading ``www.`` so every model sees the same kind of string.
    """
    url = str(url).strip().strip('"').strip("'")
    url = _SCHEME_RE.sub("", url)
    url = _WWW_RE.sub("", url)
    return url


class CharTokenizer:
    """Maps each character of a URL to an integer id.

    Ids 0, 1 and 2 are reserved for padding, unknown characters and the
    [CLS] token that the Transformer model reads its prediction from.
    """

    PAD, UNK, CLS = 0, 1, 2
    SPECIALS = ["<pad>", "<unk>", "<cls>"]

    def __init__(self, vocab: dict[str, int] | None = None, max_len: int = 200):
        self.vocab = vocab or {}
        self.max_len = max_len

    @classmethod
    def fit(cls, texts: Iterable[str], max_len: int = 200, min_freq: int = 5) -> "CharTokenizer":
        counts = Counter()
        for text in texts:
            counts.update(text)
        chars = sorted(ch for ch, n in counts.items() if n >= min_freq)
        vocab = {ch: idx + len(cls.SPECIALS) for idx, ch in enumerate(chars)}
        return cls(vocab, max_len)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.SPECIALS)

    def encode(self, texts: list[str], add_cls: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (ids, lengths). Long URLs are truncated, short ones padded."""
        limit = self.max_len - (1 if add_cls else 0)
        batch = torch.zeros((len(texts), self.max_len), dtype=torch.long)
        lengths = torch.zeros(len(texts), dtype=torch.long)
        for row, text in enumerate(texts):
            ids = [self.vocab.get(ch, self.UNK) for ch in text[:limit]]
            if add_cls:
                ids = [self.CLS] + ids
            if not ids:
                ids = [self.UNK]
            batch[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lengths[row] = len(ids)
        return batch, lengths

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"max_len": self.max_len, "vocab": self.vocab}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["vocab"], data["max_len"])
