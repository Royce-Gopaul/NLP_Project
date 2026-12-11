"""Step 1: collect pieces from each source into data/manifest.csv and data/midi/.

One row per piece: piece_id, source, group, midi_path, mood, period, split

`group` is what we split on. Every row in a group lands in the same split, so
the model never sees part of a test piece (e.g. two MAESTRO performances of the
same sonata, or several EMOPIA clips from one song).

Usage examples:
  python build_manifest.py --music21                      # free, built into music21
  python build_manifest.py --music21 --maestro ~/maestro-v3.0.0
  python build_manifest.py --emopia ~/EMOPIA_1.0
  python build_manifest.py --team data/team_labels.csv    # our own labeled pieces
  (combine any of these flags in one run)
"""
import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd

from common import DATA, MANIFEST

MIDI_DIR = DATA / "midi"

# Composer -> period. Matched by substring on lowercase names, first match wins,
# so put more specific names first. Edit this to match the team's period labels.
COMPOSER_PERIOD = [
    ("c.p.e. bach", "Classical"), ("cpebach", "Classical"),
    ("ciconia", "Medieval"), ("trecento", "Medieval"), ("machaut", "Medieval"),
    ("josquin", "Renaissance"), ("palestrina", "Renaissance"), ("monteverdi", "Renaissance"),
    ("bach", "Baroque"), ("handel", "Baroque"), ("scarlatti", "Baroque"), ("corelli", "Baroque"),
    ("vivaldi", "Baroque"), ("purcell", "Baroque"), ("rameau", "Baroque"), ("couperin", "Baroque"),
    ("mozart", "Classical"), ("haydn", "Classical"), ("clementi", "Classical"),
    ("beethoven", "Classical"),
    ("schubert", "Romantic"), ("chopin", "Romantic"), ("liszt", "Romantic"), ("schumann", "Romantic"),
    ("mendelssohn", "Romantic"), ("brahms", "Romantic"), ("tchaikovsky", "Romantic"),
    ("rachmaninoff", "Romantic"), ("grieg", "Romantic"), ("mussorgsky", "Romantic"),
    ("franck", "Romantic"), ("weber", "Romantic"), ("verdi", "Romantic"), ("albéniz", "Romantic"),
    ("albeniz", "Romantic"), ("fauré", "Romantic"), ("faure", "Romantic"), ("balakirev", "Romantic"),
    ("scriabin", "20th century"), ("debussy", "20th century"), ("ravel", "20th century"),
    ("prokofiev", "20th century"), ("schoenberg", "20th century"), ("berg", "20th century"),
    ("bartók", "20th century"), ("bartok", "20th century"), ("stravinsky", "20th century"),
    ("joplin", "20th century"), ("ives", "20th century"), ("janáček", "20th century"),
]

# music21 corpus composers worth using (name -> how many files to take at most)
MUSIC21_COMPOSERS = {
    "bach": 400, "palestrina": 150, "josquin": 50, "monteverdi": 100, "trecento": 100,
    "mozart": 50, "haydn": 50, "beethoven": 50,
}

# EMOPIA quadrant -> our mood label (Russell's circumplex, same as the Mood Labels slide)
EMOPIA_MOOD = {"Q1": "Joyful", "Q2": "Tense", "Q3": "Sad", "Q4": "Calm"}


def period_for(composer):
    c = composer.lower()
    for key, period in COMPOSER_PERIOD:
        if key in c:
            return period
    return ""


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:80]


def split_for(group, val=0.1, test=0.15):
    """Deterministic split from a hash of the group id, so reruns give the same split."""
    h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else "val" if h < test + val else "train"


def to_midi(src, dst):
    """Convert MusicXML / kern / etc. to MIDI with music21. Returns True on success."""
    from music21 import converter
    if dst.exists():
        return True
    try:
        converter.parse(str(src)).write("midi", fp=str(dst))
        if dst.exists():
            return True
        print(f"  skip {src.name}: no MIDI written")
        return False
    except Exception as e:  # some corpus files fail to parse; just skip them
        print(f"  skip {src.name}: {type(e).__name__}")
        return False


def from_music21(max_scale=1.0):
    from music21 import corpus
    rows = []
    for comp, cap in MUSIC21_COMPOSERS.items():
        paths, seen = [], set()
        for p in corpus.getComposer(comp):
            p = Path(p)
            if p.stem in seen:  # same piece in two formats
                continue
            seen.add(p.stem)
            paths.append(p)
        paths = sorted(paths)[: max(1, int(cap * max_scale))]
        print(f"music21/{comp}: {len(paths)} files")
        for p in paths:
            pid = f"m21_{comp}_{slug(p.stem)}"
            dst = MIDI_DIR / f"{pid}.mid"
            if to_midi(p, dst):
                rows.append(dict(piece_id=pid, source="music21", group=pid, midi_path=str(dst),
                                 mood="", period=period_for(comp)))
    return rows


def from_maestro(root):
    root = Path(root).expanduser()
    meta = pd.read_csv(next(root.glob("maestro-v*.csv")))
    rows = []
    for _, r in meta.iterrows():
        period = period_for(r["canonical_composer"])
        if not period:
            continue
        pid = "maestro_" + slug(Path(r["midi_filename"]).stem)
        # many pieces are performed several times -> group by composer + title
        group = "maestro_" + slug(r["canonical_composer"] + "_" + r["canonical_title"])
        rows.append(dict(piece_id=pid, source="maestro", group=group,
                         midi_path=str(root / r["midi_filename"]), mood="", period=period))
    print(f"maestro: {len(rows)} performances with a known period")
    return rows


def from_emopia(root):
    root = Path(root).expanduser()
    rows = []
    for p in sorted(root.glob("**/midis/*.mid")):
        q, *song, _clip = p.stem.split("_")  # Q1_<youtube id>_2
        if q not in EMOPIA_MOOD:
            continue
        rows.append(dict(piece_id="emopia_" + slug(p.stem), source="emopia",
                         group="emopia_" + slug("_".join(song)), midi_path=str(p),
                         mood=EMOPIA_MOOD[q], period=""))
    print(f"emopia: {len(rows)} clips")
    return rows


def from_team(csv_path):
    """Our own labels. CSV columns: path, mood, period  (path = MusicXML/MXL/MIDI file;
    either label may be blank). Use the agreed mood after the agreement check."""
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    rows = []
    for _, r in df.iterrows():
        src = Path(r["path"]).expanduser()
        pid = "team_" + slug(src.stem)
        dst = src if src.suffix.lower() in (".mid", ".midi") else MIDI_DIR / f"{pid}.mid"
        if dst == src or to_midi(src, dst):
            rows.append(dict(piece_id=pid, source="team", group=pid, midi_path=str(dst),
                             mood=r.get("mood", ""), period=r.get("period", "")))
    print(f"team: {len(rows)} pieces")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--music21", action="store_true", help="use music21's built-in corpus")
    ap.add_argument("--music21-scale", type=float, default=1.0,
                    help="fraction of the per-composer caps to use (e.g. 0.1 for a quick test)")
    ap.add_argument("--maestro", help="path to the unzipped MAESTRO folder")
    ap.add_argument("--emopia", help="path to the unzipped EMOPIA folder")
    ap.add_argument("--team", help="CSV of our own labeled pieces")
    a = ap.parse_args()

    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.music21:
        rows += from_music21(a.music21_scale)
    if a.maestro:
        rows += from_maestro(a.maestro)
    if a.emopia:
        rows += from_emopia(a.emopia)
    if a.team:
        rows += from_team(a.team)
    if not rows:
        ap.error("pick at least one source")

    df = pd.DataFrame(rows).drop_duplicates("piece_id")
    df["split"] = df["group"].map(split_for)
    df.to_csv(MANIFEST, index=False)
    print(f"\nwrote {MANIFEST}: {len(df)} pieces")
    for task in ("period", "mood"):
        sub = df[df[task] != ""]
        if len(sub):
            print(f"\n{task} counts by split:")
            print(pd.crosstab(sub[task], sub["split"]))


if __name__ == "__main__":
    main()
