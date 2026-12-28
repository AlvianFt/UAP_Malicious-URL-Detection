"""Load the trained models from ``model/`` and run predictions and LIME explanations.

Nothing here opens or visits a URL: every URL is treated purely as text.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .models import build_char_model, count_parameters
from .preprocessing import CLASSES, CharTokenizer, normalize_url

MODEL_NAMES: list[str] = ["lstm", "gru", "transformer", "bert"]
DISPLAY_NAMES: dict[str, str] = {
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
    "bert": "BERT",
}

# Characters that split a URL into the pieces LIME switches on and off.
URL_SPLIT = r"[/\.\?=&\-_:@%#~+,;!]"


@dataclass
class Prediction:
    model: str
    label: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float


class URLClassifier:
    """One trained model plus everything needed to turn raw URLs into probabilities."""

    def __init__(self, name: str, model_dir: str | Path, device: str | None = None):
        self.name = name
        self.dir = Path(model_dir) / name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.config = json.loads((self.dir / f"{name}_config.json").read_text(encoding="utf-8"))
        self.classes: list[str] = self.config.get("classes", CLASSES)

        if name == "bert":
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            weights = self.dir / "bert_model"
            self.tokenizer = AutoTokenizer.from_pretrained(weights)
            self.model = AutoModelForSequenceClassification.from_pretrained(weights)
            self.max_length = int(self.config["max_length"])
        else:
            self.tokenizer = CharTokenizer.load(self.dir / f"{name}_tokenizer.json")
            self.model = build_char_model(self.config["arch"], self.config["hyperparams"])
            state = torch.load(self.dir / f"{name}_model.pt", map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            self.add_cls = bool(self.config.get("add_cls", False))

        self.model.to(self.device).eval()
        self.num_parameters = count_parameters(self.model)

    @torch.inference_mode()
    def predict_proba(self, urls: list[str], batch_size: int = 256) -> np.ndarray:
        cleaned = [normalize_url(u) for u in urls]
        outputs = []
        for start in range(0, len(cleaned), batch_size):
            chunk = cleaned[start : start + batch_size]
            if self.name == "bert":
                enc = self.tokenizer(
                    chunk, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"
                ).to(self.device)
                logits = self.model(**enc).logits
            else:
                ids, lengths = self.tokenizer.encode(chunk, add_cls=self.add_cls)
                logits = self.model(ids.to(self.device), lengths)
            outputs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def predict(self, url: str) -> Prediction:
        start = time.perf_counter()
        probs = self.predict_proba([url])[0]
        latency = (time.perf_counter() - start) * 1000
        top = int(probs.argmax())
        return Prediction(
            model=self.name,
            label=self.classes[top],
            confidence=float(probs[top]),
            probabilities={c: float(p) for c, p in zip(self.classes, probs)},
            latency_ms=latency,
        )


def ensemble(predictions: list[Prediction]) -> Prediction:
    """Average the probability vectors of several models (soft voting)."""
    classes = list(predictions[0].probabilities)
    mean = np.mean([[p.probabilities[c] for c in classes] for p in predictions], axis=0)
    top = int(mean.argmax())
    return Prediction(
        model="ensemble",
        label=classes[top],
        confidence=float(mean[top]),
        probabilities={c: float(v) for c, v in zip(classes, mean)},
        latency_ms=sum(p.latency_ms for p in predictions),
    )


def explain_with_lime(
    classifier: URLClassifier, url: str, num_samples: int = 400, label: int | None = None
) -> tuple[list[tuple[str, float | None]], str]:
    """Explain one prediction with LIME.

    The URL is cut into pieces at the characters in ``URL_SPLIT``. LIME then
    hides random pieces, watches how the model's probability changes, and fits
    a small linear model to estimate how much each piece pushed the prediction.

    Returns ``(segments, explained_label)`` where ``segments`` is the URL in
    order as ``(text, weight)``; separators get ``None``. A positive weight
    pushed the model toward ``explained_label``.
    """
    from lime.lime_text import LimeTextExplainer

    text = normalize_url(url)
    if not text:
        return [(url, None)], classifier.classes[0]
    if label is None:
        label = int(classifier.predict_proba([text])[0].argmax())

    explainer = LimeTextExplainer(
        class_names=classifier.classes,
        split_expression=URL_SPLIT,
        bow=False,
        mask_string="",
        random_state=42,
    )
    exp = explainer.explain_instance(
        text,
        classifier.predict_proba,
        labels=[label],
        num_features=40,
        num_samples=num_samples,
    )
    indexed = exp.domain_mapper.indexed_string
    weights = dict(exp.as_map()[label])
    word_at_piece = {piece: word for word, piece in enumerate(indexed.positions)}

    segments: list[tuple[str, float | None]] = []
    for piece_index, piece in enumerate(indexed.as_list):
        if not piece:
            continue
        word = word_at_piece.get(piece_index)
        if word is None or re.fullmatch(URL_SPLIT, piece):
            segments.append((piece, None))
        else:
            segments.append((piece, float(weights.get(word, 0.0))))
    return segments, classifier.classes[label]
