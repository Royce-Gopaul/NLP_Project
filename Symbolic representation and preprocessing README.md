# Symbolic representation and preprocessing

Turns OMR output (MusicXML, `.mxl`) from scanned sheet music into token
sequences that an NLP-style model can read.

## Files
| File | What it is |
|---|---|
| `music_preprocess.py` | The full pipeline (load, clean, merge, normalise key, tokenise) |
| `processed/tokens.jsonl` | One line per piece, with 4 token views |
| `processed/vocab.json` | Token list (258 tokens, 4 special tokens first) and counts |
| `processed/preprocess_report.json` | Per-piece key, shift, token counts, bar quality |
| `processed/dataset_overview.png` | Graph of tokens and OMR noise per piece |

## How to run
```
pip install music21
python music_preprocess.py "Data_music_sheets " processed
```
First argument: folder with `piece*/piece*_pg*.mxl`. Second: output folder.

## Steps
1. Parse each `.mxl` with music21. `piece1_pg4.mxl` has `<divisions>0</divisions>`
   (an Audiveris bug), so it is patched to 4.
2. Merge the pages of each piece, in page order, part by part.
3. Clean: merge ties, drop grace notes and empty chords, merge consecutive
   rests, snap durations to a fixed grid.
4. Estimate the key and transpose to C major or A minor.
5. Tokenise.

## Token views (keys in `tokens.jsonl` > `views`)
| View | Example | Use |
|---|---|---|
| `melody_abs` | `BAR N_C4 D_1 N_C#5 D_1` | Pitch name + duration, melody only |
| `melody_int` | `BAR I_START D_1 I_+13 D_1` | Interval from previous note, no absolute pitch |
| `full_abs` | `PART_0 BAR N_C4 D_1 CH_F4.C#5 D_1` | All parts, with chords |
| `full_int` | `PART_0 BAR I_START D_1 CH_0.7 D_1` | All parts, interval style |

Other tokens: `BAR`, `REST`, `PART_k`, `D_<quarter notes>`.
Reserved in `vocab.json`: `<PAD> <UNK> <BOS> <EOS>`.

## Known limits
- `piece2_pg2` has no `.mxl` file, so piece 2 only has page 1.
- OMR errors: some pieces have many bars with the wrong length (piece 5: 72%,
  piece 2: 38%). See the graph and `preprocess_report.json`.
- Pieces 2 and 5 have no usable key signature, so the key is only an estimate.
- Quarter tones (maqam music) are not captured by OMR.
- Only 10 pieces, so split carefully (for example by bar windows).
