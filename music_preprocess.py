"""
Symbolic representation + preprocessing for the music NLP project.

Input : folder with piece*/piece*_pg*.mxl  (OMR output, MusicXML)
Output: tokens.jsonl, vocab.json, preprocess_report.json

Run:  python music_preprocess.py "Data_music_sheets " out_dir
"""
import glob, json, os, re, sys, tempfile, zipfile, warnings
from collections import Counter
from fractions import Fraction

warnings.filterwarnings("ignore")
from music21 import converter, stream, note, chord, interval, pitch, key, meter

# ---------------------------------------------------------------- settings
# Durations (in quarter notes) that tokens are allowed to take. OMR output has
# noisy lengths, so every duration is snapped to the nearest value here.
DUR_GRID = [0.125, 0.25, 1/3, 0.5, 2/3, 0.75, 1, 4/3, 1.5, 2, 2.5, 3, 4, 6, 8]
MAX_REST = 8.0


def snap(d):
    d = float(d)
    return min(DUR_GRID, key=lambda g: abs(g - d))


def dur_tok(d):
    s = snap(d)
    return "D_" + (f"{s:.2f}".rstrip("0").rstrip("."))


# ---------------------------------------------------------------- step 1: load
def natural_page_key(path):
    return int(re.search(r"_pg(\d+)", os.path.basename(path)).group(1))


def load_score(path):
    """Parse a .mxl. Audiveris sometimes writes <divisions>0</divisions>,
    which crashes music21; patch it to 4 (same value the other pages use)."""
    try:
        return converter.parse(path), False
    except ZeroDivisionError:
        z = zipfile.ZipFile(path)
        name = [n for n in z.namelist() if n.endswith(".xml") and "META" not in n][0]
        xml = z.read(name).decode("utf-8").replace("<divisions>0</divisions>", "<divisions>4</divisions>")
        tmp = os.path.join(tempfile.mkdtemp(), "patched.musicxml")
        open(tmp, "w", encoding="utf-8").write(xml)
        return converter.parse(tmp), True


# ---------------------------------------------------------------- step 2: merge pages
def merge_pages(scores):
    """Join the pages of one piece into one Score, part by part, in page order."""
    n_parts = min(len(s.parts) for s in scores)
    merged = stream.Score()
    ts_by_page = []
    for i in range(n_parts):
        p = stream.Part(id=f"P{i}")
        for s in scores:
            for m in s.parts[i].getElementsByClass("Measure"):
                p.append(m)
        merged.insert(0, p)
    return merged, n_parts


# ---------------------------------------------------------------- step 3: key normalisation
def estimate_key(score):
    """Use music21's key analysis. Returns (tonic_name, mode)."""
    k = score.analyze("key")
    return k.tonic.name, k.mode


def transposition_to_C(tonic, mode):
    """Interval that moves the tonic to C (major) or A (minor)."""
    target = pitch.Pitch("C" if mode == "major" else "A")
    iv = interval.Interval(pitch.Pitch(tonic), target)
    # choose the shorter direction (-6..+5 semitones)
    semis = iv.semitones % 12
    if semis > 6:
        semis -= 12
    return semis


# ---------------------------------------------------------------- step 4: clean one part into events
def part_to_events(part, semitone_shift):
    """Return a list of measures; each measure is a list of events
    ('N', [midi,...], dur) or ('R', None, dur). Ties are merged, grace notes
    dropped, consecutive rests merged, durations snapped."""
    part = part.stripTies(inPlace=False)
    measures = []
    for m in part.getElementsByClass("Measure"):
        events = []
        for el in m.flatten().notesAndRests:
            if el.duration.isGrace or el.duration.quarterLength <= 0:
                continue
            d = float(el.duration.quarterLength)
            if isinstance(el, note.Rest):
                if events and events[-1][0] == "R":
                    events[-1] = ("R", None, min(events[-1][2] + d, MAX_REST))
                else:
                    events.append(("R", None, min(d, MAX_REST)))
            else:
                midis = sorted({p.midi + semitone_shift for p in el.pitches})
                if not midis:  # empty chord from a bad OMR read
                    continue
                events.append(("N", midis, d))
        measures.append(events)
    return measures


# ---------------------------------------------------------------- step 5: tokenise
def tokenise_part(measures, scheme, melody_only):
    """scheme='abs'  -> pitch tokens (key-normalised, e.g. N_E4) + duration tokens
       scheme='int'  -> interval tokens (I_+2) + duration tokens (transposition-free)
       melody_only   -> chords are reduced to their top note"""
    toks, prev = [], None
    for m in measures:
        toks.append("BAR")
        for kind, midis, d in m:
            if kind == "R":
                toks += ["REST", dur_tok(d)]
                continue
            if melody_only or len(midis) == 1:
                top = midis[-1]
                if scheme == "abs":
                    toks.append("N_" + pitch.Pitch(midi=top).nameWithOctave.replace("-", "b"))
                else:
                    toks.append("I_START" if prev is None else f"I_{top - prev:+d}")
                prev = top
            else:  # chord, full view only
                if scheme == "abs":
                    toks.append("CH_" + ".".join(pitch.Pitch(midi=x).nameWithOctave.replace("-", "b") for x in midis))
                else:
                    root = midis[0]
                    toks.append("CH_" + ".".join(str(x - root) for x in midis))
                    prev = midis[-1]
            toks.append(dur_tok(d))
    return toks


# ---------------------------------------------------------------- quality check
def bar_quality(score, tol=0.05):
    """OMR often drops or adds notes. Compare each measure length with the
    most common measure length of that part (ignores the first/last bar,
    which are often pickup/partial bars)."""
    bad = tot = 0
    for p in score.parts:
        lens = [round(float(m.duration.quarterLength), 3) for m in p.getElementsByClass("Measure")]
        if len(lens) < 3:
            continue
        mode_len = Counter(lens).most_common(1)[0][0]
        inner = lens[1:-1]
        tot += len(inner)
        bad += sum(abs(l - mode_len) > tol for l in inner)
    return {"inner_bars": tot, "irregular_bars": bad, "irregular_pct": round(100 * bad / tot, 1) if tot else None}


# ---------------------------------------------------------------- main
def main(src, out):
    os.makedirs(out, exist_ok=True)
    report, rows, vocab = {"patched_files": [], "pieces": {}}, [], Counter()
    piece_dirs = sorted(glob.glob(os.path.join(src, "piece*/")), key=lambda p: int(re.search(r"piece(\d+)", p).group(1)))
    for d in piece_dirs:
        pid = os.path.basename(os.path.normpath(d))
        files = sorted(glob.glob(os.path.join(d, "*.mxl")), key=natural_page_key)
        scores = []
        for f in files:
            s, patched = load_score(f)
            if patched:
                report["patched_files"].append(os.path.relpath(f, src))
            scores.append(s)
        merged, n_parts = merge_pages(scores)
        tonic, mode = estimate_key(merged)
        shift = transposition_to_C(tonic, mode)
        parts = [part_to_events(p, shift) for p in merged.parts]
        row = {
            "piece": pid, "pages_used": len(files), "n_parts": n_parts,
            "key_estimate": f"{tonic} {mode}", "shift_semitones": shift,
            "quality": bar_quality(merged),
            "views": {
                "melody_abs": tokenise_part(parts[0], "abs", True),
                "melody_int": tokenise_part(parts[0], "int", True),
                "full_abs": [], "full_int": [],
            },
        }
        for k, p in enumerate(parts):
            row["views"]["full_abs"] += [f"PART_{k}"] + tokenise_part(p, "abs", False)
            row["views"]["full_int"] += [f"PART_{k}"] + tokenise_part(p, "int", False)
        for v in row["views"].values():
            vocab.update(v)
        rows.append(row)
        report["pieces"][pid] = {k: row[k] for k in ("pages_used", "n_parts", "key_estimate", "shift_semitones", "quality")}
        report["pieces"][pid]["tokens"] = {k: len(v) for k, v in row["views"].items()}

    with open(os.path.join(out, "tokens.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    specials = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
    vocab_list = specials + [t for t, _ in vocab.most_common()]
    json.dump({"tokens": vocab_list, "counts": dict(vocab)}, open(os.path.join(out, "vocab.json"), "w"), indent=1)
    report["vocab_size"] = len(vocab_list)
    json.dump(report, open(os.path.join(out, "preprocess_report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
