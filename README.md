## Toy embedding classifier

This repo is a minimal example that:

- Generates a **tiny toy text dataset**
- Trains a **small embedding model** (a tiny trainable `EmbeddingBag` text embedder)
- Trains a **classifier** on top of embeddings
- Saves artifacts and runs predictions

### Quickstart

Create a virtualenv and install deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Generate data:

```bash
python data/make_toy_dataset.py
```

Train:

```bash
python train.py
```

Predict:

```bash
python predict.py --text "I updated the API and fixed a production bug"
python predict.py --text "Boil pasta and toss with pesto"
python predict.py --text "My flight was delayed at the airport"
```

### Notes

- Artifacts are written to `artifacts/` (ignored by git).
- The dataset CSV is `data/toy.csv` (ignored by git); regenerate it anytime.
