"""RQ4 evaluation: do the recommendations match what people think?

Step 1:  python evaluate.py
    - runs 10 test queries on 3 systems (Random, Label-only, Label + embeddings)
    - prints the label-match score (% of top-5 matching the query's mood/period/tempo)
    - writes rating_sheet.csv   -> give to the 4 raters (shuffled, system hidden)
    - writes answer_key.csv     -> keep this private until ratings are in

Step 2:  python evaluate.py --score rating_sheet.csv
    or      python evaluate.py --score ratings_rater1.csv ratings_rater2.csv ...
    - reads the filled-in ratings (columns rater1..rater4, scores 1-5); the per-rater
      files come from rating_page.html (see make_rating_page.py)
    - prints the average rating per system
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from recommender import (Catalog, LabelEmbeddingRecommender, LabelRecommender,
                         Query, RandomRecommender, _resolve_like, parse_query,
                         periods_for_years)

HERE = Path(__file__).parent
K = 5
N_RATERS = 4

# 4 mood+period, 3 mood+tempo, 3 "more like this" (seed pieces are picked below)
TEXT_QUERIES = [
    ("mood+period", "Give me a song from the 1800s that would put me in a happy mood"),
    ("mood+period", "I want a calm baroque piece"),
    ("mood+period", "Something sad and romantic"),
    ("mood+period", "A tense modern piece"),
    ("mood+tempo", "A slow sad piece"),
    ("mood+tempo", "A fast joyful piece"),
    ("mood+tempo", "Something calm and slow"),
]


def build_queries(cat: Catalog):
    queries = [(kind, text, parse_query(text)) for kind, text in TEXT_QUERIES]
    # 3 "more like this" seeds, each with a different mood
    rng = np.random.default_rng(7)
    moods = cat.df["pred_mood"].dropna().unique()[:3]
    for mood in moods:
        pid = rng.choice(cat.df[cat.df["pred_mood"] == mood]["piece_id"].values)
        queries.append(("more-like-this", f"More like {pid}", parse_query(f"more like {pid}")))
    return queries


def label_match(cat: Catalog, q: Query, piece_id: str) -> bool:
    """True if the piece satisfies every constraint in the query (using predicted labels)."""
    row = cat.df.iloc[cat.index_of[piece_id]]
    q = _resolve_like(cat, q)
    if q.mood and row["pred_mood"] != q.mood:
        return False
    if q.period and row["pred_period"] != q.period:
        return False
    if q.year_range:
        if cat.has_year and not (q.year_range[0] <= row["year"] <= q.year_range[1]):
            return False
        if not cat.has_year and row["pred_period"] not in periods_for_years(q.year_range):
            return False
    if q.tempo_range and cat.has_tempo and not (q.tempo_range[0] <= row["tempo_bpm"] <= q.tempo_range[1]):
        return False
    return True


def run_eval():
    cat = Catalog()
    systems = [RandomRecommender(cat), LabelRecommender(cat), LabelEmbeddingRecommender(cat)]
    queries = build_queries(cat)

    match_rows, result_rows = [], []
    for qi, (kind, text, q) in enumerate(queries, start=1):
        for s in systems:
            res = s.recommend(q, K)
            hits = [label_match(cat, q, pid) for pid in res["piece_id"]]
            match_rows.append(dict(query_id=qi, query_type=kind, query=text, system=s.name,
                                    n_results=len(res),
                                    label_match=sum(hits) / K))   # missing results count as misses
            for pid in res["piece_id"]:
                result_rows.append(dict(query_id=qi, query=text, piece_id=pid, system=s.name))

    # ---- label match summary ----
    m = pd.DataFrame(match_rows)
    m.to_csv(HERE / "label_match_results.csv", index=False)
    print("Label match (share of top-5 matching the query), average over queries:")
    print(m.groupby("system")["label_match"].mean().round(3).to_string(), "\n")
    print("By query type:")
    print(m.pivot_table(index="query_type", columns="system", values="label_match").round(2).to_string(), "\n")

    # ---- blind rating sheet: one row per (query, piece), shuffled, no system info ----
    r = pd.DataFrame(result_rows)
    key = (r.groupby(["query_id", "query", "piece_id"])["system"]
             .apply(lambda x: " | ".join(sorted(x))).reset_index())
    key = key.sample(frac=1, random_state=123).reset_index(drop=True)
    key.insert(0, "row_id", range(1, len(key) + 1))
    key.to_csv(HERE / "answer_key.csv", index=False)

    sheet = key.merge(cat.df[["piece_id", "title", "composer", "year", "tempo_bpm"]], on="piece_id")
    sheet = sheet.sort_values("row_id")[["row_id", "query_id", "query", "piece_id", "title",
                                         "composer", "year", "tempo_bpm"]]
    for i in range(1, N_RATERS + 1):
        sheet[f"rater{i}"] = ""
    sheet.to_csv(HERE / "rating_sheet.csv", index=False)
    print(f"Wrote rating_sheet.csv ({len(sheet)} rows to rate), answer_key.csv, label_match_results.csv")


def load_ratings(paths):
    """One sheet with every rater column filled; accepts one file per rater
    (e.g. ratings_rater1.csv ... from rating_page.html) or one combined sheet."""
    sheet = None
    for path in paths:
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith("rater")]
        filled = df[cols].apply(pd.to_numeric, errors="coerce")
        part = filled.loc[:, filled.notna().any()].assign(row_id=df["row_id"])
        sheet = part if sheet is None else sheet.merge(part, on="row_id", how="outer",
                                                       suffixes=("", "_dup"))
    return sheet


def score_ratings(paths):
    key = pd.read_csv(HERE / "answer_key.csv")
    sheet = load_ratings(paths)
    rater_cols = [c for c in sheet.columns if c.startswith("rater")]
    print(f"raters found: {', '.join(rater_cols)}")
    sheet["mean_rating"] = sheet[rater_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    merged = sheet[["row_id", "mean_rating"]].merge(key[["row_id", "system"]], on="row_id")
    merged["system"] = merged["system"].str.split(" \\| ")
    merged = merged.explode("system")   # a piece shown by 2 systems counts for both
    print("Average human rating (1-5) per system:")
    print(merged.groupby("system")["mean_rating"].agg(["mean", "count"]).round(2).to_string())


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--score":
        score_ratings(sys.argv[2:])
    else:
        run_eval()
