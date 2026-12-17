"""Run from the repo root: python update_site.py"""
from pathlib import Path

path = Path("docs/index.html")
html = path.read_text(encoding="utf-8")

card = '\n      <div class="card"><h3>{}</h3><p class="muted">{}</p></div>'
last = "because tied pieces were excluded.</p></div>"
new_cards = (
    card.format("Composer matters", "With whole composers held out, token-count period macro F1 fell from 0.85 to 0.44. BERT was not tested this way.")
    + card.format("Label match", "94% of top-5 results matched the query’s labels for both label-based systems, against 4% for random. This checks the filter, not listener preference.")
    + card.format("Next steps", "Test on unseen composers, collect more classical mood labels, and add reliable year and tempo information.")
)

edits = [
    (last, last + new_cards),
    ("period and mood classification.</p></div>",
     "period and mood classification. We also measured how well people agree on mood.</p></div>"),
    ("<b>music21</b>Parse the score", "<b>MidiTok</b>REMI tokenizer"),
    ("<b>Tokens</b>Note, duration, chord", "<b>Tokens</b>Bar, position, pitch, duration"),
    ("Transformer / embeddings", "BERT / token counts"),
    ("A transformer or embedding classifier, pretrained on unlabeled music and then fine-tuned. We follow the recipe from Ji et al. (2021), who treat music like a language.",
     "A small BERT (3.4M parameters), pretrained to predict hidden tokens and then fine-tuned, following the recipe from Ji et al. (2021)."),
    ('<span class="chip">music21</span>', '<span class="chip">music21</span><span class="chip">MidiTok</span>'),
    ("<td>1820–1900</td><td>music21, MAESTRO</td>", "<td>1820–1900</td><td>MAESTRO</td>"),
    ("parsing notes, chords, measures, intervals and rhythm with music21", "converting MIDI files into REMI tokens with MidiTok"),
    ("Developed the OMR workflow with Shahd and prepared page-level score outputs.",
     "Developed the OMR workflow with Shahd, hand-corrected the outputs, and ran the note-level OMR evaluation."),
]

missing = [old for old, _ in edits if html.count(old) != 1]
if missing:
    raise SystemExit("Nothing changed. Could not find exactly once:\n" + "\n".join(missing))
for old, new in edits:
    html = html.replace(old, new)
path.write_text(html, encoding="utf-8")
print(f"Updated {path} with {len(edits)} edits.")
