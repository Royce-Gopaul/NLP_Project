"""Music recommender: three systems that share one interface.

    RandomRecommender          -> baseline for RQ4 (random pieces)
    LabelRecommender           -> filter by predicted mood/period/tempo, rank by confidence
    LabelEmbeddingRecommender  -> same filter, rank by embedding similarity,
                                  and fill from nearest neighbours if too few matches

Inputs (from the classifier):
    catalog.csv    one row per piece (see make_mock_data.py for the columns)
    embeddings.npy one embedding per piece, same row order
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Label names match the classifier's output (part2_model/build_manifest.py).
MOODS = ["Joyful", "Tense", "Sad", "Calm"]
MOOD_PROB_COL = {m: f"p_{m}" for m in MOODS}
# Folk has no training data yet, so the classifier never predicts it (kept for the parser).
PERIODS = ["Medieval", "Renaissance", "Baroque", "Classical", "Romantic", "20th century", "Folk"]
# Rough year spans, used for "from the 1800s" when the catalog has no composition years.
PERIOD_YEARS = {
    "Medieval": (500, 1400), "Renaissance": (1400, 1600), "Baroque": (1600, 1750),
    "Classical": (1750, 1820), "Romantic": (1820, 1900), "20th century": (1900, 2000),
}


def periods_for_years(year_range):
    lo, hi = year_range
    return [p for p, (a, b) in PERIOD_YEARS.items() if a <= hi and lo < b]


# --------------------------------------------------------------------------
# Query
# --------------------------------------------------------------------------
@dataclass
class Query:
    mood: Optional[str] = None
    period: Optional[str] = None
    year_range: Optional[tuple] = None    # e.g. (1800, 1899) for "the 1800s"
    tempo_range: Optional[tuple] = None   # (min_bpm, max_bpm)
    like_piece_id: Optional[str] = None   # "more like this piece"

    def describe(self) -> str:
        parts = []
        if self.like_piece_id:
            parts.append(f"like {self.like_piece_id}")
        if self.mood:
            parts.append(self.mood)
        if self.period:
            parts.append(self.period)
        if self.year_range:
            parts.append(f"{self.year_range[0]}-{self.year_range[1]}")
        if self.tempo_range:
            parts.append(f"{self.tempo_range[0]}-{self.tempo_range[1]} BPM")
        return ", ".join(parts) or "(no filters)"


MOOD_WORDS = {
    "Joyful": ["happy", "joyful", "joy", "upbeat", "energetic", "cheerful", "lively"],
    "Tense": ["tense", "agitated", "angry", "intense", "dramatic", "anxious", "stormy"],
    "Sad": ["sad", "melancholic", "melancholy", "sorrowful", "gloomy"],
    "Calm": ["calm", "peaceful", "relaxing", "relaxed", "soothing", "gentle"],
}
PERIOD_WORDS = {
    "Medieval": ["medieval"],
    "Renaissance": ["renaissance"],
    "Baroque": ["baroque"],
    "Classical": ["classical"],
    "Romantic": ["romantic"],
    "20th century": ["modern", "20th century", "20th-century", "contemporary"],
    "Folk": ["folk", "traditional"],
}


def parse_query(text: str) -> Query:
    """Very simple keyword parser for natural-language queries.

    Example: "Give me a song from the 1800s that would put me in a happy mood"
    -> Query(mood='Joyful', year_range=(1800, 1899))
    """
    t = text.lower()
    q = Query()

    for mood, words in MOOD_WORDS.items():
        if any(re.search(rf"\b{w}\b", t) for w in words):
            q.mood = mood
            break
    for period, words in PERIOD_WORDS.items():
        if any(w in t for w in words):
            q.period = period
            break

    m = re.search(r"\b(1[0-9]|20)(\d)?0s\b", t)  # 1800s, 1850s, 1900s
    if m:
        start = int(m.group(0)[:-1])
        q.year_range = (start, start + (9 if start % 100 else 99))

    if re.search(r"\b(slow|slowly)\b", t):
        q.tempo_range = (0, 80)
    elif re.search(r"\b(fast|quick|brisk)\b", t):
        q.tempo_range = (120, 300)
    elif "moderate" in t:
        q.tempo_range = (80, 120)

    # piece ids look like P012 (mock data) or maestro_..., m21_bach_..., team_...
    m = re.search(r"\b(?:like|similar to|more like)\s+(P\d+|[a-z0-9]+_[A-Za-z0-9_]+)",
                  text, flags=re.I)
    if m:
        pid = m.group(1)
        q.like_piece_id = pid.upper() if re.fullmatch(r"p\d+", pid, flags=re.I) else pid
    return q


# --------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------
class Catalog:
    def __init__(self, csv_path="catalog.csv", emb_path="embeddings.npy"):
        data_dir = Path(__file__).resolve().parent
        self.df = pd.read_csv(data_dir / csv_path)
        self.emb = np.load(data_dir / emb_path)
        assert len(self.df) == len(self.emb), "catalog and embeddings must have the same rows"
        norms = np.linalg.norm(self.emb, axis=1, keepdims=True)
        self.emb_norm = self.emb / np.clip(norms, 1e-9, None)  # for cosine similarity
        self.index_of = {pid: i for i, pid in enumerate(self.df["piece_id"])}
        # real exports may have no year / tempo yet: then those filters are handled differently
        self.has_year = "year" in self.df and self.df["year"].notna().any()
        self.has_tempo = "tempo_bpm" in self.df and self.df["tempo_bpm"].notna().any()

    def match_mask(self, q: Query, use_tempo=True, use_period=True) -> np.ndarray:
        df = self.df
        mask = np.ones(len(df), dtype=bool)
        if q.mood:
            mask &= (df["pred_mood"] == q.mood).values
        if q.period and use_period:
            mask &= (df["pred_period"] == q.period).values
        if q.year_range and use_period:
            if self.has_year:
                mask &= df["year"].between(*q.year_range).values
            else:  # no years: "1800s" -> periods that overlap the 1800s
                mask &= df["pred_period"].isin(periods_for_years(q.year_range)).values
        if q.tempo_range and use_tempo and self.has_tempo:
            mask &= df["tempo_bpm"].between(*q.tempo_range).values
        return mask


def _resolve_like(cat: Catalog, q: Query) -> Query:
    """For 'more like P012': copy that piece's mood and period into the query."""
    if q.like_piece_id and q.like_piece_id in cat.index_of:
        row = cat.df.iloc[cat.index_of[q.like_piece_id]]
        q = Query(
            mood=q.mood or row["pred_mood"],
            period=q.period or row["pred_period"],
            year_range=q.year_range,
            tempo_range=q.tempo_range,
            like_piece_id=q.like_piece_id,
        )
    return q


def _format(cat: Catalog, idx, scores=None, note="") -> pd.DataFrame:
    out = cat.df.iloc[list(idx)][
        ["piece_id", "title", "composer", "year", "pred_mood", "pred_period", "tempo_bpm"]
    ].copy()
    if scores is not None:
        out["score"] = np.round(scores, 3)
    out["note"] = note
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# System 1: random baseline
# --------------------------------------------------------------------------
class RandomRecommender:
    name = "Random"

    def __init__(self, cat: Catalog, seed=0):
        self.cat = cat
        self.rng = np.random.default_rng(seed)

    def recommend(self, q: Query, k=5) -> pd.DataFrame:
        idx = self.rng.choice(len(self.cat.df), size=k, replace=False)
        return _format(self.cat, idx)


# --------------------------------------------------------------------------
# System 2: label-only
# --------------------------------------------------------------------------
class LabelRecommender:
    name = "Label-only"

    def __init__(self, cat: Catalog):
        self.cat = cat

    def recommend(self, q: Query, k=5) -> pd.DataFrame:
        cat = self.cat
        q = _resolve_like(cat, q)
        note = ""
        mask = cat.match_mask(q)
        if mask.sum() < k and q.tempo_range:           # relax tempo first
            mask = cat.match_mask(q, use_tempo=False)
            note = "tempo filter relaxed"
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return _format(cat, [], note="no matches")

        # rank by classifier confidence in the query mood
        if q.mood:
            conf = cat.df.iloc[idx][MOOD_PROB_COL[q.mood]].values
        else:
            conf = np.zeros(len(idx))
        order = np.argsort(-conf)[:k]
        return _format(cat, idx[order], conf[order], note)


# --------------------------------------------------------------------------
# System 3: label + embeddings
# --------------------------------------------------------------------------
class LabelEmbeddingRecommender:
    name = "Label + embeddings"

    def __init__(self, cat: Catalog, w_sim=0.7):
        self.cat = cat
        self.w_sim = w_sim  # weight on similarity vs. classifier confidence

    def _query_vector(self, q: Query, pool_idx):
        cat = self.cat
        if q.like_piece_id and q.like_piece_id in cat.index_of:
            return cat.emb_norm[cat.index_of[q.like_piece_id]]
        v = cat.emb_norm[pool_idx].mean(axis=0)       # centroid of matching pieces
        return v / max(np.linalg.norm(v), 1e-9)

    def recommend(self, q: Query, k=5) -> pd.DataFrame:
        cat = self.cat
        q = _resolve_like(cat, q)
        note = ""
        mask = cat.match_mask(q)
        if mask.sum() < k and q.tempo_range:
            mask = cat.match_mask(q, use_tempo=False)
            note = "tempo filter relaxed"
        pool = np.where(mask)[0]

        # not enough label matches: fall back to the mood-only pool, then everything
        if len(pool) < k:
            mood_only = cat.match_mask(Query(mood=q.mood), use_tempo=False)
            pool = np.where(mood_only)[0] if mood_only.sum() >= k else np.arange(len(cat.df))
            note = (note + "; " if note else "") + "few exact matches, used nearest by embedding"
        if len(pool) == 0:
            return _format(cat, [], note="no matches")

        qv = self._query_vector(q, np.where(cat.match_mask(q))[0] if mask.any() else pool)
        sim = cat.emb_norm[pool] @ qv
        if q.mood:
            conf = cat.df.iloc[pool][MOOD_PROB_COL[q.mood]].values
        else:
            conf = np.zeros(len(pool))
        score = self.w_sim * sim + (1 - self.w_sim) * conf
        order = np.argsort(-score)[:k]
        return _format(cat, pool[order], score[order], note)


# --------------------------------------------------------------------------
# Quick check
# --------------------------------------------------------------------------
if __name__ == "__main__":
    cat = Catalog()
    systems = [RandomRecommender(cat), LabelRecommender(cat), LabelEmbeddingRecommender(cat)]
    text = "Give me a song from the 1800s that would put me in a happy mood"
    q = parse_query(text)
    print(f"Query: {text}\nParsed: {q.describe()}\n")
    for s in systems:
        print(f"=== {s.name} ===")
        print(s.recommend(q, k=5).to_string(index=False), "\n")
