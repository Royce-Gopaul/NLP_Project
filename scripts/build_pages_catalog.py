"""Build the public, privacy-minimal catalog JSON used by the GitHub Pages demo."""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "recommender" / "catalog.csv"
EMBEDDINGS = ROOT / "recommender" / "embeddings.npy"
OUT = ROOT / "docs" / "catalog.json"
PUBLIC_COLUMNS = ["piece_id", "title", "composer", "pred_mood", "pred_period", *[f"p_{m}" for m in ["Joyful", "Tense", "Sad", "Calm"]]]
CLIP_SECONDS = 15

def main():
    if not CATALOG.exists() or not EMBEDDINGS.exists():
        raise SystemExit("Missing recommender/catalog.csv or embeddings.npy. Run part2_model/export_catalog.py first.")
    df = pd.read_csv(CATALOG).fillna("")
    emb = np.load(EMBEDDINGS)
    manifest_path = ROOT / "part2_model" / "data" / "manifest.csv"
    if not manifest_path.exists():
        raise SystemExit("Missing part2_model/data/manifest.csv. Rebuild model data before adding playable previews.")
    manifest = pd.read_csv(manifest_path, dtype=str).fillna("").drop_duplicates("piece_id").set_index("piece_id")
    from symusic import Score
    if len(df) != len(emb):
        raise SystemExit("Catalog and embedding row counts differ.")
    missing = set(PUBLIC_COLUMNS) - set(df.columns)
    if missing:
        raise SystemExit(f"Catalog lacks required columns: {sorted(missing)}")
    norms = np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-9)
    normalized = emb / norms
    rows = df[PUBLIC_COLUMNS].to_dict(orient="records")
    previews = 0
    for row, vector in zip(rows, normalized):
        row["embedding"] = np.round(vector, 6).tolist()
        row["preview"] = ""
        if row["piece_id"] not in manifest.index:
            continue
        midi_path = Path(manifest.loc[row["piece_id"], "midi_path"])
        if not midi_path.is_absolute():
            midi_path = ROOT / "part2_model" / midi_path
        if not midi_path.exists():
            continue
        try:
            score = Score(str(midi_path), ttype="second")
            start = score.start()
            midi = score.clip(start, start + CLIP_SECONDS).shift_time(-start).to("tick").dumps_midi()
            if midi:
                row["preview"] = base64.b64encode(midi).decode("ascii")
                previews += 1
        except Exception:
            continue
    OUT.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(rows)} public catalog entries ({previews} playable {CLIP_SECONDS}s previews) to {OUT}")

if __name__ == "__main__":
    main()
