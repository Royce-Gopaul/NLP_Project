"""Step 3: baselines.

  * majority class  - always predict the most common training label (the floor)
  * bag of tokens   - count each token, ignore order, logistic regression

Also prints the tokens with the largest weights per class (feature importance).

Usage: python baseline.py --task period
"""
import argparse

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from common import load_pieces, load_vocab, report, save_result, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["mood", "period"], required=True)
    ap.add_argument("--top", type=int, default=10, help="top tokens to show per class")
    a = ap.parse_args()
    seed_everything()

    df = load_pieces(a.task)
    _, itos, _ = load_vocab()
    # one "document" per piece: its tokens as space-separated strings
    df["doc"] = df["ids"].map(lambda ids: " ".join(itos[i] for i in ids))
    tr, te = df[df.split == "train"], df[df.split == "test"]
    labels = sorted(df[a.task].unique())
    print(f"{a.task}: {len(tr)} train / {len(te)} test pieces, labels {labels}")

    # majority class
    major = tr[a.task].value_counts().idxmax()
    m = report(te[a.task], [major] * len(te), labels, f"majority class ({major})")
    save_result(f"{a.task}/majority", m)

    # bag of tokens -> log counts -> logistic regression
    vec = CountVectorizer(token_pattern=r"\S+", lowercase=False)
    clf = make_pipeline(vec, FunctionTransformer(np.log1p, accept_sparse=True),
                        LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))
    clf.fit(tr["doc"], tr[a.task])
    m = report(te[a.task], clf.predict(te["doc"]), labels, "bag of tokens + logistic regression")
    save_result(f"{a.task}/bag_of_tokens", m)

    # feature importance: biggest positive weights per class
    lr = clf[-1]
    names = np.array(clf[0].get_feature_names_out())
    coefs = lr.coef_ if len(lr.classes_) > 2 else np.vstack([-lr.coef_[0], lr.coef_[0]])
    print(f"\n=== top {a.top} tokens per class (largest weights) ===")
    for cls, w in zip(lr.classes_, coefs):
        top = names[np.argsort(w)[::-1][: a.top]]
        print(f"{cls:>14}: {', '.join(top)}")


if __name__ == "__main__":
    main()
