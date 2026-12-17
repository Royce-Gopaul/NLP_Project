"""Join each team piece's OMR pages into one score.

    python team_pieces/merge_pages.py

Reads team_pieces/pieces.csv (which pages to use, time signature fixes) and the
per-page Audiveris files in team_pieces/originals/<piece>/ (or a corrected copy in
team_pieces/fixed/<piece>/ if one exists: put MuseScore-corrected pages there with the
same file names). Writes team_pieces/merged/<piece>.musicxml and .mid, and prints a
quality table (measures whose length does not match the time signature).
"""
import copy
import warnings
from pathlib import Path

import pandas as pd
from music21 import converter, metadata, meter, stream

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent


def page_file(piece, n):
    for base in (HERE / "fixed" / piece, HERE / "originals" / piece):
        hits = sorted(base.glob(f"*pg{n}.mxl")) + sorted(base.glob(f"*pg{n}.musicxml"))
        if hits:
            return hits[0]
    return None


def merge(piece, pages, ts):
    scores = [converter.parse(str(page_file(piece, n))) for n in pages]
    n_parts = min(len(s.parts) for s in scores)
    out = stream.Score()
    for i in range(n_parts):
        part = stream.Part(id=f"P{i + 1}")
        num = 0
        for s in scores:
            for m in s.parts[i].getElementsByClass("Measure"):
                m = copy.deepcopy(m)
                num += 1
                m.number = num
                if num == 1 and ts:  # OMR missed the time signature
                    for old in m.getElementsByClass("TimeSignature"):
                        m.remove(old)
                    m.insert(0, meter.TimeSignature(ts))
                part.append(m)
        out.insert(0, part)
    return out, n_parts, [len(s.parts) for s in scores]


def bad_measures(score):
    bad = total = 0
    for p in score.parts:
        ms = list(p.getElementsByClass("Measure"))
        for j, m in enumerate(ms):
            total += 1
            ts = m.getContextByClass("TimeSignature")
            if ts and 0 < j < len(ms) - 1 and abs(m.duration.quarterLength - ts.barDuration.quarterLength) > 1e-6:
                bad += 1
    return bad, total


def main():
    meta = pd.read_csv(HERE / "pieces.csv", dtype=str).fillna("")
    outdir = HERE / "merged"
    outdir.mkdir(exist_ok=True)
    rows = []
    for _, r in meta.iterrows():
        pages = [int(p) for p in r.use_pages.split(";") if p]
        pages = [p for p in pages if page_file(r.piece, p)]
        if not pages:
            rows.append(dict(piece=r.piece, status="no usable pages"))
            continue
        score, n_parts, page_parts = merge(r.piece, pages, r.time_signature)
        score.metadata = metadata.Metadata(title=r.title, composer=r.composer_or_origin)
        bad, total = bad_measures(score)
        score.write("musicxml", fp=str(outdir / f"{r.piece}.musicxml"), makeNotation=False)
        score.write("midi", fp=str(outdir / f"{r.piece}.mid"))
        note = "" if len(set(page_parts)) == 1 else f"parts per page {page_parts}, kept {n_parts}"
        rows.append(dict(piece=r.piece, pages=len(pages), parts=n_parts,
                         measures=total // max(n_parts, 1), bad_measures=f"{bad}/{total}",
                         notes=len(score.recurse().notes), status=r.status, note=note))
    print(pd.DataFrame(rows).fillna("").to_string(index=False))


if __name__ == "__main__":
    main()
