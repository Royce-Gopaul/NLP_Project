"""Build a one-file listening + rating page for the blind rating sheet.

    python make_rating_page.py            # reads rating_sheet.csv -> rating_page.html

Each piece is cut to its first CLIP_SECONDS (from the first note) and embedded in
the HTML as MIDI, played in the browser with html-midi-player (needs internet for
the player and piano sound). The page never shows which system picked a piece.

Raters open rating_page.html, pick their rater number, click 1-5 for each row,
and press "Download my ratings". Progress is saved in the browser, so they can stop
and come back. Then score everything with:

    python evaluate.py --score ratings_rater1.csv ratings_rater2.csv ...
"""
import base64
import html
import json
import re
from pathlib import Path

import pandas as pd
from symusic import Score

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "part2_model"
CLIP_SECONDS = 45


def clip_midi(path):
    s = Score(str(path), ttype="second")
    start = s.start()
    s = s.clip(start, start + CLIP_SECONDS).shift_time(-start)
    return s.to("tick").dumps_midi()


def main():
    sheet = pd.read_csv(HERE / "rating_sheet.csv", dtype=str).fillna("")
    man = pd.read_csv(MODEL / "data" / "manifest.csv", dtype=str).set_index("piece_id")
    rater_cols = [c for c in sheet.columns if c.startswith("rater")]

    cat = pd.read_csv(HERE / "catalog.csv", dtype=str).fillna("").set_index("piece_id")
    # "More like <piece_id>" queries: show the reference piece by name and let raters hear it
    seeds = {}
    for q in sheet["query"].unique():
        m = re.match(r"More like (\S+)$", q)
        if m and m.group(1) in cat.index:
            seeds[q] = m.group(1)

    midis = {}
    for pid in set(sheet["piece_id"]) | set(seeds.values()):
        p = Path(man.loc[pid, "midi_path"])
        p = p if p.is_absolute() else MODEL / p
        try:
            midis[pid] = "data:audio/midi;base64," + base64.b64encode(clip_midi(p)).decode()
        except Exception as e:
            print(f"  could not clip {pid}: {e}")
    print(f"embedded {len(midis)} pieces ({CLIP_SECONDS}s each)")

    rows = sheet.drop(columns=rater_cols).to_dict("records")
    for r in rows:
        r["midi"] = midis.get(r["piece_id"], "")
        seed = seeds.get(r["query"])
        if seed:
            r["query"] = f"More like: {cat.loc[seed, 'title']} ({cat.loc[seed, 'composer']})"
            r["seed_midi"] = midis.get(seed, "")
    page = (TEMPLATE.replace("__ROWS__", json.dumps(rows))
                    .replace("__COLUMNS__", json.dumps(list(sheet.columns)))
                    .replace("__RATERS__", json.dumps(rater_cols))
                    .replace("__CLIP__", str(CLIP_SECONDS)))
    out = HERE / "rating_page.html"
    out.write_text(page)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Music recommender: blind rating</title>
<script src="https://cdn.jsdelivr.net/combine/npm/tone@14.7.58,npm/@magenta/music@1.23.1/es6/core.js,npm/focus-visible@5,npm/html-midi-player@1.5.0"></script>
<style>
 body{font:15px/1.45 -apple-system,system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#222}
 header{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #ddd;z-index:5}
 .row{border:1px solid #e3e3e3;border-radius:8px;padding:12px 14px;margin:12px 0}
 .row.done{border-color:#9bc59d;background:#f6fbf6}
 .q{font-weight:600}.meta{color:#666;font-size:13px;margin:2px 0 8px}
 midi-player{width:100%;margin:6px 0}
 .play{font-size:14px;padding:6px 14px;margin:6px 0;cursor:pointer}
 .scores button{width:42px;height:34px;margin-right:6px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer;font-size:15px}
 .scores button.on{background:#2f6fde;color:#fff;border-color:#2f6fde}
 select,.dl{font-size:15px;padding:5px 10px}
</style></head><body>
<header>
 <b>Blind rating</b> &nbsp; I am:
 <select id="rater"></select>
 &nbsp; <span id="progress"></span> &nbsp;
 <button class="dl" onclick="download()">Download my ratings</button>
 <div class="meta">For each row: listen (first __CLIP__ s), then rate how well the piece fits the query.
  1 = not at all, 3 = somewhat, 5 = perfect fit. Your answers are saved in this browser.</div>
</header>
<div id="list"></div>
<script>
const ROWS=__ROWS__, COLUMNS=__COLUMNS__, RATERS=__RATERS__;
const sel=document.getElementById('rater');
RATERS.forEach(r=>sel.add(new Option(r,r)));
sel.value=localStorage.getItem('rating_rater')||RATERS[0];
const key=()=> 'ratings_'+sel.value;
let scores={};
function load(){scores=JSON.parse(localStorage.getItem(key())||'{}');render();}
function save(){localStorage.setItem(key(),JSON.stringify(scores));}
sel.onchange=()=>{localStorage.setItem('rating_rater',sel.value);load();};
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML;}
function render(){
 const list=document.getElementById('list');list.innerHTML='';
 ROWS.forEach(r=>{
  const div=document.createElement('div');div.className='row'+(scores[r.row_id]?' done':'');
  div.innerHTML=`<div class="q">${esc(r.row_id)}. Query: “${esc(r.query)}”</div>
   ${r.seed_midi?'<div class="player"><button class="play" data-src="seed_midi">▶ Listen to the reference piece</button></div><div class="meta">Recommended piece:</div>':''}
   <div class="meta">${esc(r.title)} — ${esc(r.composer)}</div>
   <div class="player">${r.midi?'<button class="play">▶ Listen</button>':'<span class="meta">(audio unavailable)</span>'}</div>
   <div class="scores"></div>`;
  div.querySelectorAll('.play').forEach(pb=>pb.onclick=()=>{const m=document.createElement('midi-player');
   m.setAttribute('sound-font','');m.src=r[pb.dataset.src||'midi'];pb.replaceWith(m);
   m.addEventListener('load',()=>m.start(),{once:true});});
  const sc=div.querySelector('.scores');
  [1,2,3,4,5].forEach(n=>{const b=document.createElement('button');b.textContent=n;
   if(scores[r.row_id]==n)b.className='on';
   b.onclick=()=>{scores[r.row_id]=n;save();div.className='row done';
     sc.querySelectorAll('button').forEach(x=>x.className=(x.textContent==n?'on':''));progress();};
   sc.appendChild(b);});
  list.appendChild(div);
 });
 progress();
}
function progress(){document.getElementById('progress').textContent=
 Object.keys(scores).length+' / '+ROWS.length+' rated';}
function csvCell(v){v=String(v??'');return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v;}
function download(){
 const n=Object.keys(scores).length;
 if(n<ROWS.length&&!confirm(`Only ${n} of ${ROWS.length} rated. Download anyway?`))return;
 const lines=[COLUMNS.join(',')];
 ROWS.forEach(r=>lines.push(COLUMNS.map(c=>csvCell(c===sel.value?(scores[r.row_id]||''):(RATERS.includes(c)?'':r[c]))).join(',')));
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv'}));
 a.download='ratings_'+sel.value+'.csv';a.click();
}
load();
</script></body></html>
"""

if __name__ == "__main__":
    main()
