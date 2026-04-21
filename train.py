from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


@dataclass(frozen=True)
class ArtifactsMeta:
    embedding_dim: int
    vocab_size: int
    classes: list[str]


_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def build_vocab(texts: list[str], min_freq: int = 1) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in texts:
        for tok in tokenize(t):
            counts[tok] = counts.get(tok, 0) + 1
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def texts_to_embeddingbag_inputs(texts: list[str], vocab: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    # EmbeddingBag expects:
    # - 1D concatenated token ids
    # - 1D offsets where each sample starts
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


def train_test_split_stratified(
    texts: list[str],
    labels: list[str],
    test_size: float,
    seed: int,
) -> tuple[list[str], list[str], list[str], list[str]]:
    rng = np.random.default_rng(seed)
    by_label: dict[str, list[int]] = {}
    for i, y in enumerate(labels):
        by_label.setdefault(y, []).append(i)

    test_idx: list[int] = []
    train_idx: list[int] = []
    for y, idxs in by_label.items():
        idxs = idxs[:]
        rng.shuffle(idxs)
        n_test = max(1, int(math.floor(len(idxs) * test_size)))
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    x_train = [texts[i] for i in train_idx]
    y_train = [labels[i] for i in train_idx]
    x_test = [texts[i] for i in test_idx]
    y_test = [labels[i] for i in test_idx]
    return x_train, x_test, y_train, y_test


def compute_metrics(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict[str, float]:
    eps = 1e-12
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    precisions = []
    recalls = []
    f1s = []
    for c in classes:
        prec = tp[c] / (tp[c] + fp[c] + eps)
        rec = tp[c] / (tp[c] + fn[c] + eps)
        f1 = 2 * prec * rec / (prec + rec + eps)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / max(1, len(y_true))
    return {
        "accuracy": float(acc),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a toy text classifier on embeddings.")
    parser.add_argument("--data", type=Path, default=Path("data/toy.csv"))
    parser.add_argument("--embedding-dim", type=int, default=48, help="Embedding vector size.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2e-2)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must have columns: text,label")

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()
    x_train, x_test, y_train, y_test = train_test_split_stratified(
        texts=texts,
        labels=labels,
        test_size=args.test_size,
        seed=args.seed,
    )

    vocab = build_vocab(x_train, min_freq=1)
    classes = sorted(set(labels))
    label2id = {c: i for i, c in enumerate(classes)}
    y_train_ids = torch.tensor([label2id[y] for y in y_train], dtype=torch.long)
    y_test_ids = torch.tensor([label2id[y] for y in y_test], dtype=torch.long)

    token_ids_train, offsets_train = texts_to_embeddingbag_inputs(x_train, vocab)
    token_ids_test, offsets_test = texts_to_embeddingbag_inputs(x_test, vocab)

    torch.manual_seed(args.seed)
    model = EmbedderClassifier(vocab_size=len(vocab), embedding_dim=args.embedding_dim, num_classes=len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad(set_to_none=True)
        logits = model(token_ids_train, offsets_train)
        loss = loss_fn(logits, y_train_ids)
        loss.backward()
        opt.step()
        if epoch in {1, 5, 10, args.epochs}:
            print(f"epoch={epoch} loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(token_ids_test, offsets_test)
        pred_ids = torch.argmax(logits, dim=1).cpu().tolist()

    id2label = {i: c for c, i in label2id.items()}
    y_pred = [id2label[i] for i in pred_ids]
    metrics = compute_metrics(y_true=y_test, y_pred=y_pred, classes=classes)
    print(json.dumps(metrics, indent=2))

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.artifacts_dir / "model.pt")
    (args.artifacts_dir / "vocab.json").write_text(json.dumps(vocab, indent=2, sort_keys=True) + "\n")
    (args.artifacts_dir / "label2id.json").write_text(json.dumps(label2id, indent=2, sort_keys=True) + "\n")

    meta = ArtifactsMeta(embedding_dim=args.embedding_dim, vocab_size=len(vocab), classes=classes)
    (args.artifacts_dir / "meta.json").write_text(json.dumps(asdict(meta), indent=2) + "\n")
    print(f"Saved artifacts to {args.artifacts_dir}/")


if __name__ == "__main__":
    main()
