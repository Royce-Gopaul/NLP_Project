"""Step 4: pretrain a small BERT on unlabeled music with masked-token prediction
(15% of tokens hidden, the model guesses them) - the same idea as BERT for text
and Ji et al.'s pretraining.

Uses every tokenized piece EXCEPT val/test ones, labeled or not, so no test
music leaks into pretraining.

Usage: python pretrain.py --steps 20000 --size small
       (on Colab: Runtime > Change runtime type > GPU first)
"""
import argparse
import random
import time
from pathlib import Path

import torch

from common import load_pieces, load_vocab, seed_everything
from model import BertForMaskedLM, bert_config, device, pad_batch, random_window, wrap


def mask_tokens(ids, att, special, vocab_size, p=0.15):
    """BERT masking: of the chosen 15%, 80% -> [MASK], 10% -> random token, 10% unchanged."""
    labels = ids.clone()
    is_special = torch.zeros_like(ids, dtype=torch.bool)
    for s in special.values():
        is_special |= ids == s
    chosen = (torch.rand(ids.shape) < p) & ~is_special & att.bool()
    labels[~chosen] = -100
    ids = ids.clone()
    r = torch.rand(ids.shape)
    ids[chosen & (r < 0.8)] = special["MASK"]
    rand = chosen & (r >= 0.8) & (r < 0.9)
    ids[rand] = torch.randint(len(special), vocab_size, (int(rand.sum()),))
    return ids, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="small", choices=["tiny", "small", "base"])
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default="checkpoints/pretrained")
    a = ap.parse_args()
    seed_everything()

    stoi, _, special = load_vocab()
    df = load_pieces()
    pieces = df[df.split == "train"]["ids"].tolist()
    lengths = [len(p) for p in pieces]
    print(f"pretraining on {len(pieces)} pieces, {sum(lengths):,} tokens, vocab {len(stoi)}")

    dev = device()
    model = BertForMaskedLM(bert_config(len(stoi), special, a.size, a.max_len)).to(dev)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = max(1, a.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (a.steps - s) / (a.steps - warm))))

    model.train()
    t0, running = time.time(), 0.0
    for step in range(1, a.steps + 1):
        # sample pieces in proportion to length, then a random window from each
        batch = random.choices(pieces, weights=lengths, k=a.batch)
        seqs = [wrap(random_window(p, a.max_len), special) for p in batch]
        ids, att = pad_batch(seqs, special["PAD"])
        inp, labels = mask_tokens(ids, att, special, len(stoi))
        loss = model(input_ids=inp.to(dev), attention_mask=att.to(dev), labels=labels.to(dev)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        running += loss.item()
        if step % 100 == 0 or step == a.steps:
            print(f"step {step:>6}  loss {running / min(step, 100):.3f}  {time.time() - t0:.0f}s")
            running = 0.0
        if step % 5000 == 0 or step == a.steps:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(a.out)
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()
