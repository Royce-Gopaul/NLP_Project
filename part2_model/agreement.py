"""How much do our mood labelers agree? (the 'ceiling' from the scoring slide)

Input CSV: one row per piece, one column per annotator, e.g.
  path,royce,shahd,rachel,catherine
  pieces/a.mxl,Calm,Calm,Sad,Calm

Prints Cohen's kappa for every pair, the average, Fleiss' kappa for the group,
and writes <input>_agreed.csv with the majority label (ties left blank) that
you can feed to build_manifest.py --team.

Usage: python agreement.py data/mood_annotations.csv
"""
import itertools
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def fleiss_kappa(table):
    """table: pieces x categories matrix of how many raters chose each category."""
    n = table.sum(1)[0]
    p_j = table.sum(0) / table.sum()
    P_i = ((table ** 2).sum(1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e)


def main(path):
    df = pd.read_csv(path, dtype=str)
    raters = [c for c in df.columns if c != "path"]
    full = df.dropna(subset=raters)
    print(f"{len(full)} pieces labeled by all {len(raters)} annotators: {raters}\n")

    ks = []
    for a, b in itertools.combinations(raters, 2):
        k = cohen_kappa_score(full[a], full[b])
        ks.append(k)
        print(f"  {a} vs {b}: kappa {k:.2f}")
    print(f"\naverage pairwise Cohen's kappa: {np.mean(ks):.2f}")

    cats = sorted(set(full[raters].values.ravel()))
    table = np.array([[list(r).count(c) for c in cats] for r in full[raters].values])
    print(f"Fleiss' kappa: {fleiss_kappa(table):.2f}")
    print("(rough guide: <0.2 slight, 0.2-0.4 fair, 0.4-0.6 moderate, 0.6-0.8 substantial)")

    def majority(row):
        c = Counter(v for v in row if isinstance(v, str)).most_common()
        return c[0][0] if c and (len(c) == 1 or c[0][1] > c[1][1]) else ""
    out = pd.DataFrame({"path": df["path"], "mood": df[raters].apply(majority, axis=1), "period": ""})
    dst = path.rsplit(".", 1)[0] + "_agreed.csv"
    out.to_csv(dst, index=False)
    print(f"\nmajority labels -> {dst}  ({(out.mood == '').sum()} ties left blank)")


if __name__ == "__main__":
    main(sys.argv[1])
