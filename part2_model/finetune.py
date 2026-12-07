"""Step 5: fine-tune for mood or period.

Training: each step picks pieces (balanced across classes) and a random
512-token window from each, labeled with the piece's label.
Evaluation: cut every piece into windows, average the model's predictions over
all windows, and score the piece as a whole.

Usage:
  python finetune.py --task period                      # from checkpoints/pretrained
  python finetune.py --task period --no-pretrain        # same model, random init (ablation)
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from common import chunk, load_pieces, load_vocab, report, save_result, seed_everything
from model import BertForSequenceClassification, bert_config, device, pad_batch, random_window, wrap


@torch.no_grad()
def predict_pieces(model, pieces, special, max_len, dev, batch=32, transform=None):
    """Return class-probability arrays, one per piece (mean over its windows).
    `transform` optionally edits each window first (used by analyze.py)."""
    model.eval()
    out = []
    for ids in pieces:
        wins = [wrap(transform(w) if transform else w, special) for w in chunk(ids, max_len)]
        probs = []
        for i in range(0, len(wins), batch):
            x, att = pad_batch(wins[i: i + batch], special["PAD"])
            logits = model(input_ids=x.to(dev), attention_mask=att.to(dev)).logits
            probs.append(torch.softmax(logits, -1).cpu())
        out.append(torch.cat(probs).mean(0).numpy())
    return out


def load_finetuned(path):
    dev = device()
    model = BertForSequenceClassification.from_pretrained(path).to(dev)
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return model, labels, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["mood", "period"], required=True)
    ap.add_argument("--pretrained", default="checkpoints/pretrained")
    ap.add_argument("--no-pretrain", action="store_true", help="random init instead (ablation)")
    ap.add_argument("--size", default="small", help="only used with --no-pretrain")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_everything(a.seed)

    stoi, _, special = load_vocab()
    df = load_pieces(a.task)
    labels = sorted(df[a.task].unique())
    l2i = {l: i for i, l in enumerate(labels)}
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    print(f"{a.task}: {len(tr)} train / {len(va)} val / {len(te)} test, labels {labels}")
    if len(va) == 0:
        print("no val pieces; using train for model selection (add more data!)")
        va = tr

    kw = dict(num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i)
    dev = device()
    if a.no_pretrain:
        cfg = bert_config(len(stoi), special, a.size, a.max_len, len(labels))
        cfg.update(kw)
        model = BertForSequenceClassification(cfg)
        lr = max(a.lr, 2e-4)  # random init needs a bigger learning rate
    else:
        model = BertForSequenceClassification.from_pretrained(a.pretrained, **kw)
        lr = a.lr
    model.to(dev)
    run = f"{a.task}/{'scratch' if a.no_pretrain else 'pretrained'}"
    out = Path("checkpoints") / run.replace("/", "_")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # class-balanced sampling: pick a class uniformly, then a piece from it
    by_class = {l: tr[tr[a.task] == l]["ids"].tolist() for l in labels}
    by_class = {l: p for l, p in by_class.items() if p}

    best, t0 = -1.0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(a.steps_per_epoch):
            ys = random.choices(list(by_class), weights=[len(p) ** 0.5 for p in by_class.values()], k=a.batch)
            seqs = [wrap(random_window(random.choice(by_class[y]), a.max_len), special) for y in ys]
            x, att = pad_batch(seqs, special["PAD"])
            y = torch.tensor([l2i[v] for v in ys])
            loss = model(input_ids=x.to(dev), attention_mask=att.to(dev), labels=y.to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
            tot += loss.item()
        probs = predict_pieces(model, va["ids"].tolist(), special, a.max_len, dev)
        pred = [labels[int(np.argmax(p))] for p in probs]
        from sklearn.metrics import f1_score
        f1 = f1_score(va[a.task], pred, labels=labels, average="macro", zero_division=0)
        flag = ""
        if f1 > best:
            best, flag = f1, "  <- best, saved"
            model.save_pretrained(out)
        print(f"epoch {ep:>2}  loss {tot / a.steps_per_epoch:.3f}  val macro F1 {f1:.3f}"
              f"  {time.time() - t0:.0f}s{flag}")

    model, labels, dev = load_finetuned(out)
    probs = predict_pieces(model, te["ids"].tolist(), special, a.max_len, dev)
    pred = [labels[int(np.argmax(p))] for p in probs]
    m = report(te[a.task], pred, labels, f"{run} (test set)")
    save_result(run, m)
    print(f"best model saved in {out}")


if __name__ == "__main__":
    main()
