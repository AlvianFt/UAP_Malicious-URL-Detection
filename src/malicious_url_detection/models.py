"""The three character-level networks (LSTM, GRU, Transformer) and the BERT loader."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

BERT_CHECKPOINT = "google/bert_uncased_L-4_H-256_A-4"  # official Google BERT-Mini


class _RecurrentClassifier(nn.Module):
    """Embedding -> 2-layer bidirectional RNN -> mean+max pooling -> classifier head."""

    rnn_cls: type[nn.Module] = nn.LSTM

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = self.rnn_cls(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(ids)
        packed = pack_padded_sequence(emb, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        mask = (ids != 0).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        maxed = out.masked_fill(~mask, -1e4).max(1).values
        return self.head(torch.cat([mean, maxed], dim=1))


class CharLSTMClassifier(_RecurrentClassifier):
    rnn_cls = nn.LSTM


class CharGRUClassifier(_RecurrentClassifier):
    rnn_cls = nn.GRU


class CharTransformerClassifier(nn.Module):
    """Character embeddings + learned positions -> Transformer encoder -> [CLS] token -> classifier."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        max_len: int = 200,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, ff_dim, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        positions = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        x = self.embedding(ids) + self.position(positions)
        x = self.encoder(x, src_key_padding_mask=ids == 0)
        return self.head(self.norm(x[:, 0]))


CHAR_MODELS: dict[str, type[nn.Module]] = {
    "lstm": CharLSTMClassifier,
    "gru": CharGRUClassifier,
    "transformer": CharTransformerClassifier,
}


def build_char_model(arch: str, hyperparams: dict) -> nn.Module:
    return CHAR_MODELS[arch](**hyperparams)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
