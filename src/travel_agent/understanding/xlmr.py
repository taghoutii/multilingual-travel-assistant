"""XLM-R multi-label subcategory classifier (benchmark only). Needs the `ml` group.

Predicts the subcategory set only: each predicted subcategory becomes a request with empty
entities, so it shares the prediction format; entities and splitting are N/A for this contender
(`valid_json` is null). The model directory holds the fine-tuned model and `xlmr_meta.json`
(label order and the decision threshold tuned on validation).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from travel_agent.core.config import HF_CACHE, get_settings
from travel_agent.core.schemas import ParsedQuery, Request
from travel_agent.understanding.base import Prediction, Understander
from travel_agent.understanding.multilabel import decide

META_FILE = "xlmr_meta.json"


def read_meta(model_dir: str) -> dict[str, Any]:
    local = Path(model_dir) / META_FILE
    if local.exists():
        return dict(json.loads(local.read_text("utf-8")))
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(model_dir, META_FILE, cache_dir=str(HF_CACHE))
    return dict(json.loads(Path(path).read_text("utf-8")))


class XlmrUnderstander(Understander):
    name = "xlmr"

    def __init__(
        self, model: Any, tokenizer: Any, labels: list[str], threshold: float, max_length: int
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.labels = labels
        self.threshold = threshold
        self.max_length = max_length
        self.max_labels = get_settings().max_sub_requests

    @classmethod
    def load(cls, model_dir: str, device: str | None = None) -> XlmrUnderstander:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        meta = read_meta(model_dir)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_dir, cache_dir=str(HF_CACHE))
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, cache_dir=str(HF_CACHE)
        ).to(device)
        model.eval()
        return cls(model, tokenizer, meta["labels"], meta["threshold"], meta["max_length"])

    def classify(self, text: str) -> Prediction:
        import torch

        start = time.perf_counter()
        inputs = self.tokenizer(
            text, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            probs = torch.sigmoid(self.model(**inputs).logits.float()).cpu().numpy()
        chosen = decide(probs, self.threshold, self.max_labels)[0]
        parsed = ParsedQuery(requests=[Request(subcategory=self.labels[i]) for i in chosen])
        latency = (time.perf_counter() - start) * 1000
        return Prediction(parsed, None, "", latency, int(inputs["input_ids"].shape[1]), None)

    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        return await asyncio.to_thread(self.classify, text)
