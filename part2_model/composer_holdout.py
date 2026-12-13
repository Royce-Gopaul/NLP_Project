"""Does the period model learn period, or just recognise composers?

Compares two 5-fold cross-validations of the bag-of-tokens period baseline:
  * by work     - folds split by `group` (a work never in train and test), like the main split
  * by composer - folds split by composer (a composer never in train and test)

A period with only one composer cannot be learned when that composer is held out,
so its F1 is 0 by construction. "macro F1 (testable)" averages only the periods
that have at least two composers, which is the fair number to compare.

Usage (from part2_model):
  python composer_holdout.py                      # all period data
  python composer_holdout.py --source maestro     # piano performances only: no score-vs-performance cue
  python composer_holdout.py --drop-m21-bach      # without the music21 Bach chorales
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from common import load_pieces, seed_everything

M21_NAMES = {"bach": "Johann Sebastian Bach", "mozart": "Wolfgang Amadeus Mozart",
             "haydn": "Joseph Haydn", "beethoven": "Ludwig van Beethoven",
             "palestrina": "Giovanni Pierluigi da Palestrina", "josquin": "Josquin des Prez",
             "monteverdi": "Claudio Monteverdi", "trecento": "Trecento (various)"}
PERIODS = ["Medieval", "Renaissance", "Baroque", "Classical", "Romantic", "20th century"]


def composers(df):
    """Composer per piece. MAESTRO is looked up by file name, so the result does not
    depend on how the path was written (Windows vs. Linux, which root folder)."""
    meta = {}
    roots = {Path(p).parent.parent for p in df.loc[df.source == "maestro", "midi_path"]}
    for root in roots:
        for csv in root.rglob("maestro-v*.csv"):
            m = pd.read_csv(csv)
            meta.update({Path(f).name: c for f, c in zip(m.midi_filename, m.canonical_composer)})
    out = []
    for _, r in df.iterrows():
        if r.source == "maestro":
            c = meta.get(Path(r.midi_path).name)
            if c is None:
                raise SystemExit(f"No MAESTRO metadata for {r.midi_path}. Run this where the "
                                 "MAESTRO folder from build_manifest.py still exists (your PC).")
            # "Franz Liszt / Ferruccio Busoni" -> "Franz Liszt", so a composer's arrangements
            # are held out together with their own works
            out.append(c.split("/")[0].strip())
        else:
            out.append(M21_NAMES[re.match(r"m21_([a-z]+)_", r.piece_id).group(1)])
    return np.array(out)


def cv(X, y, groups, k=5):
    pred = np.empty(len(y), dtype=object)
    major = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
        major[te] = pd.Series(y[tr]).value_counts().idxmax()
    return pred, major


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="only use pieces from this source (e.g. maestro)")
    ap.add_argument("--drop-m21-bach", action="store_true",
                    help="leave out the music21 Bach chorales (MAESTRO Bach stays)")
    a = ap.parse_args()
    seed_everything()
    df = load_pieces("period")
    if a.source:
        df = df[df.source == a.source]
    if a.drop_m21_bach:
        df = df[~df.piece_id.str.startswith("m21_bach_")]
    df = df.reset_index(drop=True)
    df["composer"] = composers(df)
    docs = df["ids"].map(lambda ids: " ".join(map(str, ids)))
    X = CountVectorizer(token_pattern=r"\S+").fit_transform(docs).astype(float).log1p()
    y = df["period"].values
    labels = [p for p in PERIODS if p in set(y)]

    n_comp = df.groupby("period")["composer"].nunique().reindex(labels)
    testable = [p for p in labels if n_comp[p] >= 2]
    print(f"{len(df)} pieces")
    print("composers per period:")
    print(n_comp.to_string())
    print(f"periods with >= 2 composers (testable when holding out composers): {testable}\n")

    rows = []
    for name, groups in [("by work", df["group"].values), ("by composer", df["composer"].values)]:
        pred, major = cv(X, y, groups)
        f1s = f1_score(y, pred, labels=labels, average=None, zero_division=0)
        rows.append({"split": name,
                     "majority acc": accuracy_score(y, major),
                     "acc": accuracy_score(y, pred),
                     "macro F1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
                     "macro F1 (testable)": f1_score(y, pred, labels=testable, average="macro",
                                                     zero_division=0),
                     **{p: f for p, f in zip(labels, f1s)}})
        print(f"=== 5-fold CV, folds {name} ===")
        print(classification_report(y, pred, labels=labels, zero_division=0))
        print("confusion (rows true, cols pred):", labels)
        print(confusion_matrix(y, pred, labels=labels), "\n")
    res = pd.DataFrame(rows).set_index("split").round(3)
    print(res.T.to_string())
    Path("results").mkdir(exist_ok=True)
    suffix = ("_" + a.source if a.source else "") + ("_no_m21_bach" if a.drop_m21_bach else "")
    res.to_csv(f"results/composer_holdout{suffix}.csv")
    print(f"\nsaved results/composer_holdout{suffix}.csv")


if __name__ == "__main__":
    main()
