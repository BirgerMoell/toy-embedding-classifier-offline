from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn


_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def texts_to_embeddingbag_inputs(texts: list[str], vocab: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    ids: list[int] = []
    offsets: list[int] = []
    for t in texts:
        offsets.append(len(ids))
        toks = tokenize(t)
        if not toks:
            toks = ["<unk>"]
        for tok in toks:
            ids.append(vocab.get(tok, vocab["<unk>"]))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class EmbedderClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.embed = nn.EmbeddingBag(vocab_size, embedding_dim, mode="mean")
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, token_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        x = self.embed(token_ids, offsets)
        return self.fc(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict label for a text using saved artifacts.")
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    meta = json.loads((args.artifacts_dir / "meta.json").read_text())
    vocab = json.loads((args.artifacts_dir / "vocab.json").read_text())
    label2id = json.loads((args.artifacts_dir / "label2id.json").read_text())
    id2label = {int(v): k for k, v in label2id.items()}

    model = EmbedderClassifier(
        vocab_size=int(meta["vocab_size"]),
        embedding_dim=int(meta["embedding_dim"]),
        num_classes=len(label2id),
    )
    state = torch.load(args.artifacts_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    token_ids, offsets = texts_to_embeddingbag_inputs([args.text], vocab)
    with torch.no_grad():
        logits = model(token_ids, offsets)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    top = sorted([(id2label[i], float(probs[i])) for i in range(len(probs))], key=lambda t: t[1], reverse=True)[:3]
    pred = top[0][0]
    top_str = ", ".join(f"{c}={p:.3f}" for c, p in top)
    print(f"{pred} ({top_str})")


if __name__ == "__main__":
    main()
