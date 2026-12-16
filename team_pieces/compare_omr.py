"""Compare OMR output with hand-corrected ground truth.

Usage:  python compare_omr.py ground_truth_folder omr_folder
Files are paired by name (piece1.musicxml <-> piece1.mxl is fine).
"""
import csv, sys
from collections import Counter
from pathlib import Path
from music21 import converter

EXT = {".musicxml", ".mxl", ".xml"}
KINDS = ["wrong_pitch", "wrong_rhythm", "wrong_position", "missing", "extra"]


def load(path):
    """Return parts -> list of measures -> list of (beat offset, pitch, length)."""
    score = converter.parse(path)
    parts = []
    for part in score.parts:
        measures = []
        for m in part.getElementsByClass("Measure"):
            notes = []
            for el in m.flatten().notes:           # includes all voices
                if "ChordSymbol" in el.classes:
                    continue
                for p in el.pitches:               # chords become single notes
                    notes.append((round(float(el.offset), 3), p.nameWithOctave,
                                  round(float(el.quarterLength), 3)))
            measures.append(notes)
        parts.append(measures)
    return parts


def matches(a, b):
    return sum((Counter(a) & Counter(b)).values())


def align(gt, omr):
    """Pair up measures so one dropped or added bar doesn't shift the rest."""
    n, m = len(gt), len(omr)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = max(best[i + 1][j + 1] + matches(gt[i], omr[j]) + 0.001,
                             best[i + 1][j], best[i][j + 1])
    i = j = 0
    while i < n or j < m:
        if i < n and j < m and best[i][j] == best[i + 1][j + 1] + matches(gt[i], omr[j]) + 0.001:
            yield gt[i], omr[j]; i += 1; j += 1
        elif i < n and (j == m or best[i][j] == best[i + 1][j]):
            yield gt[i], []; i += 1
        else:
            yield [], omr[j]; j += 1


def compare_measure(gt, omr, tally):
    common = Counter(gt) & Counter(omr)
    tally["correct"] += sum(common.values())
    left_gt = list((Counter(gt) - common).elements())
    left_omr = list((Counter(omr) - common).elements())
    # tuple positions: 0 = offset, 1 = pitch, 2 = length
    for kind, same in [("wrong_pitch", (0, 2)), ("wrong_rhythm", (0, 1)),
                       ("wrong_position", (1, 2))]:
        for note in left_gt[:]:
            hit = next((o for o in left_omr if all(o[k] == note[k] for k in same)), None)
            if hit:
                tally[kind] += 1
                left_gt.remove(note)
                left_omr.remove(hit)
    tally["missing"] += len(left_gt)
    tally["extra"] += len(left_omr)


def score_piece(gt_path, omr_path):
    gt, omr = load(gt_path), load(omr_path)
    tally = Counter()
    for k in range(max(len(gt), len(omr))):        # parts/staves matched in order
        a = gt[k] if k < len(gt) else []
        b = omr[k] if k < len(omr) else []
        for x, y in align(a, b):
            compare_measure(x, y, tally)
    tally["gt_notes"] = sum(len(m) for p in gt for m in p)
    tally["omr_notes"] = sum(len(m) for p in omr for m in p)
    return tally


def metrics(t):
    c, g, o = t["correct"], t["gt_notes"], t["omr_notes"]
    return {"precision": c / o if o else 0,
            "recall": c / g if g else 0,
            "accuracy": c / (g + o - c) if g + o - c else 0,
            "error_rate": 1 - c / g if g else 0}


def main(gt_dir, omr_dir):
    def files(d):
        found = {}
        for f in sorted(Path(d).rglob("*")):        # also looks in subfolders
            if f.suffix.lower() in EXT:
                if f.stem in found:
                    print(f"WARNING: two files named {f.stem}: {found[f.stem]} and {f}")
                found[f.stem] = f
        return found
    gt, omr = files(gt_dir), files(omr_dir)
    key = lambda k: k.lower().removesuffix("corrected").replace("_", "").replace("-", "").replace(" ", "")
    gt = {key(k): v for k, v in gt.items()}
    omr = {key(k): v for k, v in omr.items()}
    print("OMR files found:", ", ".join(sorted(omr)) or "none")
    rows, total = [], Counter()
    for name in sorted(gt):
        if name not in omr:
            print(f"WARNING: no OMR file for {name}")
            continue
        try:
            t = score_piece(gt[name], omr[name])
        except Exception as e:
            print(f"SKIPPED {name}: could not read {gt[name].name} or {omr[name].name} ({type(e).__name__}: {e})")
            continue
        total += t
        rows.append((name, t))
    for name in sorted(set(omr) - set(gt)):
        print(f"WARNING: no ground truth for {name}")
    if not rows:
        sys.exit("No matching files found.")
    rows.append(("ALL", total))
    cols = ["piece", "gt_notes", "omr_notes", "correct"] + KINDS + \
           ["precision", "recall", "accuracy", "error_rate"]
    with open("omr_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for name, t in rows:
            m = metrics(t)
            w.writerow({"piece": name, **{c: t[c] for c in cols[1:9]},
                        **{k: round(v, 4) for k, v in m.items()}})
            print(f"{name}: " + ", ".join(f"{k} {v:.1%}" for k, v in m.items()))
    print("Saved omr_results.csv")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
