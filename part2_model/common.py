"""Shared helpers: loading the token file, chunking, metrics."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

DATA = Path("data")
MANIFEST = DATA / "manifest.csv"
TOKENS = DATA / "tokens.jsonl"
TOKENIZER = DATA / "tokenizer.json"

TASKS = ("mood", "period")


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_pieces(task=None):
    """Return a DataFrame with one row per piece: piece_id, split, mood, period, ids (list[int]).

    If task is given, keep only pieces that have a label for that task.
    """
    man = pd.read_csv(MANIFEST, dtype=str).fillna("")
    rows = [json.loads(l) for l in open(TOKENS)]
    toks = pd.DataFrame(rows)[["piece_id", "ids"]]
    df = man.merge(toks, on="piece_id")
    df = df[df["ids"].map(len) > 0]
    if task:
        df = df[df[task] != ""]
    return df.reset_index(drop=True)


def load_vocab():
    """Token string <-> id maps from the saved MidiTok tokenizer."""
    from miditok import REMI
    tok = REMI(params=TOKENIZER)
    stoi = dict(tok.vocab)
    itos = {i: s for s, i in stoi.items()}
    special = {k: stoi[f"{k}_None"] for k in ("PAD", "BOS", "EOS", "MASK")}
    return stoi, itos, special


def chunk(ids, max_len, stride=None):
    """Split a token list into windows of max_len (default: no overlap)."""
    stride = stride or max_len
    if len(ids) <= max_len:
        return [ids]
    return [ids[i:i + max_len] for i in range(0, len(ids) - max_len + 1, stride)] + (
        [ids[-max_len:]] if (len(ids) - max_len) % stride else [])


def report(y_true, y_pred, labels, title=""):
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    print(f"\n=== {title} ===")
    print(f"accuracy  {acc:.3f}")
    print(f"macro F1  {mf1:.3f}")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
    print("confusion matrix (rows = true, cols = predicted):", labels)
    print(confusion_matrix(y_true, y_pred, labels=labels))
    return {"accuracy": acc, "macro_f1": mf1}


def save_result(name, metrics):
    out = Path("results")
    out.mkdir(exist_ok=True)
    path = out / "results.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps({"run": name, **metrics}) + "\n")
