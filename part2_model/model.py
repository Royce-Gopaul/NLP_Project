"""Model definition and the torch helpers shared by pretrain / finetune / analyze."""
import random

import torch
from transformers import BertConfig, BertForMaskedLM, BertForSequenceClassification


def bert_config(vocab_size, special, size="small", max_len=512, num_labels=2):
    sizes = {
        "tiny": dict(hidden_size=128, num_hidden_layers=2, num_attention_heads=2, intermediate_size=512),
        "small": dict(hidden_size=256, num_hidden_layers=4, num_attention_heads=4, intermediate_size=1024),
        "base": dict(hidden_size=512, num_hidden_layers=6, num_attention_heads=8, intermediate_size=2048),
    }
    return BertConfig(vocab_size=vocab_size, max_position_embeddings=max_len + 2,
                      pad_token_id=special["PAD"], num_labels=num_labels,
                      hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1, **sizes[size])


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def wrap(chunk_ids, special):
    """[BOS] chunk [EOS] — BOS plays the role of BERT's [CLS]."""
    return [special["BOS"]] + list(chunk_ids) + [special["EOS"]]


def pad_batch(seqs, pad_id):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
    return ids, att


def random_window(ids, n):
    if len(ids) <= n:
        return ids
    start = random.randint(0, len(ids) - n)
    return ids[start: start + n]


__all__ = ["BertForMaskedLM", "BertForSequenceClassification", "bert_config", "device",
           "wrap", "pad_batch", "random_window"]
