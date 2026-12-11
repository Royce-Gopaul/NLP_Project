"""Step 6: export the recommender's inputs from the baseline classifier.

Writes (by default to ../recommender/, next to recommender.py):
  catalog.csv     piece_id,title,composer,source,year,pred_mood,pred_period,tempo_bpm,
                  p_Joyful,p_Tense,p_Sad,p_Calm
  embeddings.npy  one 32-dim vector per catalog row, same order

How the labels are made:
  * Model = the bag-of-tokens logistic regression from baseline.py (log counts).
  * Pieces that HAVE a gold label get an out-of-fold prediction (5-fold, split by
    `group`), so no piece is labeled by a model that saw it during training.
    Pieces without a gold label get a prediction from a model fit on all labeled pieces.
  * Mood uses length-normalized features (sqrt counts, L2-normalized) by default.
    With baseline.py's log counts, a model trained on short EMOPIA pop clips calls
    ~95% of the long classical pieces Tense; normalizing fixes most of that and also
    scores higher on the EMOPIA test split (0.50 vs 0.42 accuracy).
  * If there are no mood labels yet (no EMOPIA / team data), pred_mood is left blank
    and p_* are 0.25 each.

Embeddings = 32-dim truncated SVD of the length-normalized log token counts.
year and tempo_bpm are left blank: the manifest has no composition year, and the
MIDI tempo is unreliable (MAESTRO files are all 120 BPM by default).

Usage (from part2_model):  python export_catalog.py
                           python export_catalog.py --include-emopia
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

from common import load_pieces, seed_everything

MOODS = ["Joyful", "Tense", "Sad", "Calm"]
REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "recommender"


def make_clf():
    return LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)


def predict_task(X, df, task, n_folds=5):
    """Return (pred labels, prob matrix, classes) for every row of df."""
    y = df[task].values
    has = y != ""
    classes = sorted(set(y[has]))
    pred = np.array([""] * len(df), dtype=object)
    prob = np.zeros((len(df), len(classes)))
    if len(classes) < 2:
        return pred, prob, classes

    lab_idx = np.where(has)[0]
    groups = df["group"].values[lab_idx]
    n_folds = min(n_folds, len(set(groups)))
    for tr, te in GroupKFold(n_splits=n_folds).split(lab_idx, groups=groups):
        clf = make_clf().fit(X[lab_idx[tr]], y[lab_idx[tr]])
        p = np.zeros((len(te), len(classes)))
        p[:, [classes.index(c) for c in clf.classes_]] = clf.predict_proba(X[lab_idx[te]])
        prob[lab_idx[te]] = p
    unl = np.where(~has)[0]
    if len(unl):
        clf = make_clf().fit(X[lab_idx], y[lab_idx])
        p = np.zeros((len(unl), len(classes)))
        p[:, [classes.index(c) for c in clf.classes_]] = clf.predict_proba(X[unl])
        prob[unl] = p
    pred[:] = np.array(classes, dtype=object)[prob.argmax(1)]

    acc = (pred[has] == y[has]).mean()
    print(f"{task}: {has.sum()} labeled pieces, out-of-fold accuracy {acc:.3f} "
          f"(by group, so mostly unseen pieces; not the official test-split number)")
    return pred, prob, classes


def maestro_meta(paths):
    """midi path -> (title, composer) from the MAESTRO csv next to the files."""
    out = {}
    roots = {Path(p).parent.parent for p in paths}
    for root in roots:
        for csv in root.glob("maestro-v*.csv"):
            meta = pd.read_csv(csv)
            for _, r in meta.iterrows():
                out[str(root / r["midi_filename"])] = (r["canonical_title"], r["canonical_composer"])
    return out


def title_composer(df):
    meta = maestro_meta(df.loc[df.source == "maestro", "midi_path"])
    titles, comps = [], []
    for _, r in df.iterrows():
        if r.source == "maestro" and r.midi_path in meta:
            t, c = meta[r.midi_path]
        elif r.source == "music21":
            m = re.match(r"m21_([a-z]+)_(.*)", r.piece_id)
            c, t = (m.group(1).title(), m.group(2)) if m else ("", r.piece_id)
        else:
            t, c = Path(r.midi_path).stem, ""
        titles.append(t)
        comps.append(c)
    return titles, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT), help="where to write catalog.csv / embeddings.npy")
    ap.add_argument("--dim", type=int, default=32, help="embedding size")
    ap.add_argument("--mood-features", choices=["sqrtfreq", "log"], default="sqrtfreq",
                    help="sqrtfreq = length-normalized (default); log = same as baseline.py")
    ap.add_argument("--include-emopia", action="store_true",
                    help="also put the EMOPIA pop clips in the catalog (they are always used for training)")
    a = ap.parse_args()
    seed_everything()

    df = load_pieces()
    print(f"{len(df)} tokenized pieces")
    docs = df["ids"].map(lambda ids: " ".join(map(str, ids)))
    counts = CountVectorizer(token_pattern=r"\S+").fit_transform(docs).astype(float)
    X = counts.log1p()

    p_pred, _, _ = predict_task(X, df, "period")
    X_mood = normalize(counts.sqrt()) if a.mood_features == "sqrtfreq" else X
    m_pred, m_prob, m_classes = predict_task(X_mood, df, "mood")

    keep = np.ones(len(df), bool) if a.include_emopia else (df["source"] != "emopia").values
    emb = TruncatedSVD(n_components=a.dim, random_state=0).fit_transform(normalize(X[keep]))

    cat = df.loc[keep, ["piece_id", "source", "group", "midi_path"]].reset_index(drop=True)
    cat["title"], cat["composer"] = title_composer(cat)
    cat["year"] = np.nan
    cat["pred_mood"] = m_pred[keep]
    cat["pred_period"] = p_pred[keep]
    cat["tempo_bpm"] = np.nan
    for mood in MOODS:
        col = m_prob[keep, m_classes.index(mood)] if mood in m_classes else np.full(keep.sum(), 0.25)
        cat[f"p_{mood}"] = np.round(col, 4)
    cat = cat[["piece_id", "title", "composer", "source", "year", "pred_mood", "pred_period",
               "tempo_bpm", "p_Joyful", "p_Tense", "p_Sad", "p_Calm"]]

    out = Path(a.out_dir)
    cat.to_csv(out / "catalog.csv", index=False)
    np.save(out / "embeddings.npy", emb.astype(np.float32))
    print(f"\nwrote {out / 'catalog.csv'} ({len(cat)} pieces) and embeddings.npy {emb.shape}")
    print("\npredicted period counts:\n" + cat["pred_period"].value_counts().to_string())
    if (cat["pred_mood"] != "").any():
        print("\npredicted mood counts:\n" + cat["pred_mood"].value_counts().to_string())
    else:
        print("\nno mood labels yet -> pred_mood blank (add EMOPIA or team labels and rerun)")


if __name__ == "__main__":
    main()
