import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.config import get_device, MODELS_DIR
from typing import Optional


def load_model(model_name: str, device: Optional[str]=None):
    device = device or get_device()

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=MODELS_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    return model, tokenizer



@torch.inference_mode()
def classify(model, tokenizer, texts: list[str], hypothesis: str, batch_size: int) -> np.ndarray:
    predictions = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(
            batch,
            [hypothesis] * len(batch),
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        logits = model(**inputs).logits
        probabilities = torch.softmax(logits.float(), dim=-1)
        predictions.append(probabilities.cpu().numpy())

    if not predictions:
        return np.empty((0, model.config.num_labels))

    return np.concatenate(predictions, axis=0)