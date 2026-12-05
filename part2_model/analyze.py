"""Step 6: what did the model rely on? (feature importance for the transformer)

  * shuffle test  - shuffle token order inside each window. The bag-of-tokens
    baseline can't tell the difference by construction, so if the transformer's
    score drops, order and structure matter (RQ3).
  * token-type ablation - replace every token of one type (Pitch, Duration,
    Position, Bar, Chord, ...) with [MASK] and see how much the score drops.

Usage: python analyze.py --task period
"""
import argparse
import random
from collections import Counter

import numpy as np
from sklearn.metrics import f1_score

from common import load_pieces, load_vocab, seed_everything
from finetune import load_finetuned, predict_pieces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["mood", "period"], required=True)
    ap.add_argument("--model", help="default: checkpoints/<task>_pretrained")
    ap.add_argument("--max-len", type=int, default=512)
    a = ap.parse_args()
    seed_everything()

    _, itos, special = load_vocab()
    model, labels, dev = load_finetuned(a.model or f"checkpoints/{a.task}_pretrained")
    te = load_pieces(a.task).query("split == 'test'")
    y, pieces = te[a.task].tolist(), te["ids"].tolist()

    def score(transform=None):
        probs = predict_pieces(model, pieces, special, a.max_len, dev, transform=transform)
        pred = [labels[int(np.argmax(p))] for p in probs]
        return f1_score(y, pred, labels=labels, average="macro", zero_division=0)

    base = score()
    print(f"test macro F1, unchanged input: {base:.3f}\n")

    def shuffled(w):
        w = list(w)
        random.shuffle(w)
        return w
    s = score(shuffled)
    print(f"shuffle test: {s:.3f}  (drop {base - s:+.3f})")
    print("  big drop -> order matters; ~no drop -> the model is basically counting tokens\n")

    ttype = {i: tok.split("_")[0] for i, tok in itos.items()}
    counts = Counter(ttype[i] for p in pieces for i in p)
    print("token-type ablation (masking every token of that type):")
    for t, n in counts.most_common():
        if t in special:
            continue
        f = score(lambda w, t=t: [special["MASK"] if ttype[i] == t else i for i in w])
        print(f"  {t:<12} ({n / sum(counts.values()):>5.1%} of tokens)  F1 {f:.3f}  drop {base - f:+.3f}")


if __name__ == "__main__":
    main()
