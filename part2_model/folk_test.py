"""Out-of-domain test: what do the trained models say about our transcribed folk pieces?

Trains the period model (log counts, as baseline.py) and the mood model (length-
normalized counts, as export_catalog.py) on ALL labeled pieces, then predicts the
merged team pieces in ../team_pieces/merged/*.mid.

Usage (from part2_model):  python folk_test.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from symusic import Score

from common import load_pieces, seed_everything
from tokenize_data import make_tokenizer, merge_tracks

TEAM = Path(__file__).resolve().parent.parent / "team_pieces"


def fit(X, y):
    return LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)


def main():
    seed_everything()
    df = load_pieces()
    vec = CountVectorizer(token_pattern=r"\S+").fit(df["ids"].map(lambda i: " ".join(map(str, i))))
    C = vec.transform(df["ids"].map(lambda i: " ".join(map(str, i)))).astype(float)
    per = df["period"] != ""
    moo = df["mood"] != ""
    period_clf = fit(C[per.values].log1p(), df.loc[per, "period"])
    mood_clf = fit(normalize(C[moo.values].sqrt()), df.loc[moo, "mood"])

    meta = pd.read_csv(TEAM / "pieces.csv", dtype=str).fillna("").set_index("piece")
    tok = make_tokenizer()
    rows = []
    for f in sorted(TEAM.glob("merged/*.mid"), key=lambda p: (len(p.stem), p.stem)):
        seq = tok(merge_tracks(Score(str(f))))
        ids = (seq[0] if isinstance(seq, list) else seq).ids
        c = vec.transform([" ".join(map(str, ids))]).astype(float)
        pp = period_clf.predict_proba(c.log1p())[0]
        mp = mood_clf.predict_proba(normalize(c.sqrt()))[0]
        i, j = pp.argmax(), mp.argmax()
        m = meta.loc[f.stem]
        rows.append({"piece": f.stem, "title": m.title, "origin": m.composer_or_origin,
                     "folk": m.is_folk, "pred_period": period_clf.classes_[i],
                     "p_period": round(pp[i], 2), "pred_mood": mood_clf.classes_[j],
                     "p_mood": round(mp[j], 2)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    folk = out[out.folk == "yes"]
    print("\nfolk pieces, predicted period:", folk.pred_period.value_counts().to_dict())
    print("folk pieces, predicted mood:  ", folk.pred_mood.value_counts().to_dict())
    Path("results").mkdir(exist_ok=True)
    out.to_csv("results/folk_test.csv", index=False)


if __name__ == "__main__":
    main()
