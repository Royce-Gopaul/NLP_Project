"""Mood annotation page: humans label classical pieces, so we can check the mood model.

1) Build the page (picks PER_PERIOD pieces per period from catalog.csv, one per group):
       python make_annotation_page.py              -> annotation_page.html
2) Each annotator opens annotation_page.html, picks their name, listens to each
   piece (first 45 s), picks Joyful / Tense / Sad / Calm, and downloads
   mood_<name>.csv. Titles and model predictions are hidden on purpose.
3) Merge the files (run from recommender/) into the format agreement.py reads (path + one column per annotator):
       python make_annotation_page.py --merge mood_catherine.csv mood_shahd.csv ...
       -> ../part2_model/data/mood_annotations.csv
4) From part2_model:
       python agreement.py data/mood_annotations.csv      (kappa + majority labels)
5) Compare the model with the humans:
       python make_annotation_page.py --compare ../part2_model/data/mood_annotations_agreed.csv

Note on build_manifest.py --team: these pieces are already in the manifest (MAESTRO /
music21), so adding them with --team would create duplicates under new ids, possibly
in a different split. Use them as a classical-music mood TEST set (step 5) instead.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_rating_page import CLIP_SECONDS, clip_midi

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "part2_model"
ANNOTATORS = ["catherine", "shahd", "rachel", "royce"]
MOODS = ["Joyful", "Tense", "Sad", "Calm"]
PERIODS = ["Medieval", "Renaissance", "Baroque", "Classical", "Romantic", "20th century"]
PER_PERIOD = 8
OUT_CSV = MODEL / "data" / "mood_annotations.csv"


def pick_pieces(seed=0):
    """PER_PERIOD pieces per (gold) period, at most one per group, MAESTRO first where
    possible (real piano recordings are easier to judge than choral MIDI)."""
    man = pd.read_csv(MODEL / "data" / "manifest.csv", dtype=str).fillna("")
    man = man[(man.source != "emopia") & (man.period != "")]
    rng = np.random.default_rng(seed)
    picks = []
    for period in PERIODS:
        sub = man[man.period == period].sample(frac=1, random_state=int(rng.integers(1e6)))
        sub = sub.drop_duplicates("group")
        sub = pd.concat([sub[sub.source == "maestro"], sub[sub.source != "maestro"]])
        picks.append(sub.head(PER_PERIOD))
    out = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)
    out.insert(0, "item", range(1, len(out) + 1))
    return out


def build():
    pieces = pick_pieces()
    rows = []
    for _, r in pieces.iterrows():
        p = Path(r.midi_path)
        p = p if p.is_absolute() else MODEL / p
        try:
            midi = "data:audio/midi;base64," + __import__("base64").b64encode(clip_midi(p)).decode()
        except Exception as e:
            print(f"  could not clip {r.piece_id}: {e}")
            midi = ""
        rows.append({"item": int(r["item"]), "path": r.midi_path, "midi": midi})
    page = (TEMPLATE.replace("__ROWS__", json.dumps(rows))
                    .replace("__ANNOTATORS__", json.dumps(ANNOTATORS))
                    .replace("__MOODS__", json.dumps(MOODS))
                    .replace("__CLIP__", str(CLIP_SECONDS)))
    out = HERE / "annotation_page.html"
    out.write_text(page)
    print(f"{len(rows)} pieces: " + ", ".join(f"{p} {(pieces.period == p).sum()}" for p in PERIODS))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def merge(paths):
    merged = None
    for path in paths:
        df = pd.read_csv(path, dtype=str)
        merged = df if merged is None else merged.merge(df, on="path", how="outer")
    cols = ["path"] + [a for a in ANNOTATORS if a in merged.columns]
    merged = merged[cols]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}: {len(merged)} pieces, annotators {cols[1:]}")
    print("next, from part2_model:  python agreement.py data/mood_annotations.csv")


def compare(agreed_path):
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    agreed = pd.read_csv(agreed_path, dtype=str).fillna("")
    agreed = agreed[agreed.mood != ""]
    man = pd.read_csv(MODEL / "data" / "manifest.csv", dtype=str)[["piece_id", "midi_path"]]
    cat = pd.read_csv(HERE / "catalog.csv", dtype=str)[["piece_id", "pred_mood"]]
    df = agreed.merge(man, left_on="path", right_on="midi_path").merge(cat, on="piece_id")
    print(f"{len(df)} pieces with a human majority label")
    print(f"model accuracy vs humans: {accuracy_score(df.mood, df.pred_mood):.3f}   "
          f"macro F1: {f1_score(df.mood, df.pred_mood, labels=MOODS, average='macro', zero_division=0):.3f}")
    print(classification_report(df.mood, df.pred_mood, labels=MOODS, zero_division=0))
    print("human labels:", df.mood.value_counts().to_dict())


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Mood annotation</title>
<script src="https://cdn.jsdelivr.net/combine/npm/tone@14.7.58,npm/@magenta/music@1.23.1/es6/core.js,npm/focus-visible@5,npm/html-midi-player@1.5.0"></script>
<style>
 body{font:15px/1.45 -apple-system,system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#222}
 header{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #ddd;z-index:5}
 .row{border:1px solid #e3e3e3;border-radius:8px;padding:12px 14px;margin:12px 0}
 .row.done{border-color:#9bc59d;background:#f6fbf6}
 .q{font-weight:600}.meta{color:#666;font-size:13px;margin:2px 0 8px}
 midi-player{width:100%;margin:6px 0}
 .play{font-size:14px;padding:6px 14px;margin:6px 0;cursor:pointer}
 .moods button{min-width:84px;height:34px;margin-right:6px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer;font-size:15px}
 .moods button.on{background:#2f6fde;color:#fff;border-color:#2f6fde}
 select,.dl{font-size:15px;padding:5px 10px}
 .guide{font-size:13px;color:#444;margin-top:6px}.guide b{color:#222}
</style></head><body>
<header>
 <b>Mood annotation</b> &nbsp; I am:
 <select id="who"></select>
 &nbsp; <span id="progress"></span> &nbsp;
 <button class="dl" onclick="download()">Download my labels</button>
 <div class="guide">Listen (first __CLIP__ s) and pick the ONE mood the music mostly expresses. Judge the music, not what you know about the piece.<br>
  <b>Joyful</b>: happy, bright, energetic (positive, high energy) &nbsp;·&nbsp;
  <b>Tense</b>: agitated, dramatic, anxious, angry (negative, high energy) &nbsp;·&nbsp;
  <b>Sad</b>: melancholic, sorrowful, heavy (negative, low energy) &nbsp;·&nbsp;
  <b>Calm</b>: peaceful, gentle, relaxed (positive, low energy)</div>
</header>
<div id="list"></div>
<script>
const ROWS=__ROWS__, ANNOTATORS=__ANNOTATORS__, MOODS=__MOODS__;
const who=document.getElementById('who');
ANNOTATORS.forEach(a=>who.add(new Option(a,a)));
who.value=localStorage.getItem('mood_who')||ANNOTATORS[0];
const key=()=>'mood_'+who.value;
let labels={};
function load(){labels=JSON.parse(localStorage.getItem(key())||'{}');render();}
function save(){localStorage.setItem(key(),JSON.stringify(labels));}
who.onchange=()=>{localStorage.setItem('mood_who',who.value);load();};
function render(){
 const list=document.getElementById('list');list.innerHTML='';
 ROWS.forEach(r=>{
  const div=document.createElement('div');div.className='row'+(labels[r.item]?' done':'');
  div.innerHTML=`<div class="q">Piece ${r.item}</div>
   <div class="player">${r.midi?'<button class="play">▶ Listen</button>':'<span class="meta">(audio unavailable)</span>'}</div>
   <div class="moods"></div>`;
  const pb=div.querySelector('.play');
  if(pb)pb.onclick=()=>{const m=document.createElement('midi-player');
   m.setAttribute('sound-font','');m.src=r.midi;pb.replaceWith(m);
   m.addEventListener('load',()=>m.start(),{once:true});};
  const mc=div.querySelector('.moods');
  MOODS.forEach(mood=>{const b=document.createElement('button');b.textContent=mood;
   if(labels[r.item]===mood)b.className='on';
   b.onclick=()=>{labels[r.item]=mood;save();div.className='row done';
     mc.querySelectorAll('button').forEach(x=>x.className=(x.textContent===mood?'on':''));progress();};
   mc.appendChild(b);});
  list.appendChild(div);
 });
 progress();
}
function progress(){document.getElementById('progress').textContent=
 Object.keys(labels).length+' / '+ROWS.length+' labeled';}
function csvCell(v){v=String(v??'');return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v;}
function download(){
 const n=Object.keys(labels).length;
 if(n<ROWS.length&&!confirm(`Only ${n} of ${ROWS.length} labeled. Download anyway?`))return;
 const lines=['path,'+who.value];
 ROWS.forEach(r=>lines.push(csvCell(r.path)+','+(labels[r.item]||'')));
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv'}));
 a.download='mood_'+who.value+'.csv';a.click();
}
load();
</script></body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", nargs="+", help="per-annotator CSVs downloaded from the page")
    ap.add_argument("--compare", help="the *_agreed.csv written by agreement.py")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge)
    elif a.compare:
        compare(a.compare)
    else:
        build()
