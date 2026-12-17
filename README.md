# Transcription and Analysis of Music

CSCI-SHU 376 Natural Language Processing, Team 1: Royce Gopaul, Shahd Kamal, Rachel Te, Catherine Yi.

We treat symbolic music as a language:

1. **Part 1 (OMR):** sheet music images → MusicXML with Audiveris.
2. **Part 2 (classification):** MIDI → REMI tokens → predict **period** (Medieval, Renaissance, Baroque, Classical, Romantic, 20th century) and **mood** (Joyful, Tense, Sad, Calm).
3. **Recommender:** natural-language queries ("a calm baroque piece") → pieces, using the predicted labels and embeddings, evaluated with blind human ratings.

## Directory map

```
NLP_Project/
├── README.md                  this file
├── part2_model/               Part 2: data, tokenization, classifiers (run scripts from here)
│   ├── build_manifest.py      collect music21 / MAESTRO / EMOPIA / team pieces -> data/manifest.csv
│   ├── tokenize_data.py       MIDI -> REMI tokens -> data/tokens.jsonl
│   ├── baseline.py            majority class + bag-of-tokens logistic regression
│   ├── pretrain.py, finetune.py, analyze.py, model.py   small BERT (GPU/Colab), shuffle test, ablation
│   ├── agreement.py           inter-annotator agreement (Cohen's / Fleiss' kappa)
│   ├── export_catalog.py      predictions + embeddings for every piece -> ../recommender/catalog.csv, embeddings.npy
│   ├── composer_holdout.py    period test with whole composers held out (period vs. composer confound)
│   ├── folk_test.py           out-of-domain test on our transcribed folk pieces
│   ├── common.py              shared helpers
│   └── README.md              details of the model pipeline
├── recommender/               query -> recommended pieces, and the human studies
│   ├── recommender.py         3 systems: Random, Label-only, Label + embeddings; keyword query parser
│   ├── evaluate.py            10 test queries, label-match score, blind rating sheet, scoring of ratings
│   ├── add_piece.py           add an uploaded MusicXML/MIDI piece: classify, embed, Folk flag, append to catalog
│   ├── make_rating_page.py    listening page for the blind recommender ratings (RQ3)
│   └── make_annotation_page.py listening page for human mood labels, merge + compare with the model
└── team_pieces/               Part 1 output used in Part 2 (10 folk pieces + Beethoven test piece)
    ├── pieces.csv             title, origin, folk flag, pages, status of each piece
    ├── originals/             Audiveris output per page (.mxl, .omr); page images live in the team Drive
    ├── corrected/             hand-corrected scores, used to compare accuracy of Audiveris output
    ├── compare_omr.py         compare the hand-corrected score and raw Audiveris output with music21
    ├── omr_results.csv        prints precision, recall, accuracy and error rate and saves to csv
    ├── merged/                one MusicXML + MIDI per piece (built by merge_pages.py)
    ├── merge_pages.py         join pages, fix missing time signatures, report bad measures
    └── FIXES.md               measures still to correct by hand, files to re-export from Audiveris
```

Generated files (data, catalog, rating sheets, HTML pages) are not committed; see `.gitignore`.
The blind-study files (`answer_key.csv`, filled-in rating sheets) must stay out of the repo.

## Quickstart

```bash
pip install -r part2_model/requirements.txt
```

Download the MAESTRO v3 MIDI-only zip (magenta.tensorflow.org/datasets/maestro) and EMOPIA 2.2
(zenodo.org/records/5257995) and unzip them. Then:

```bash
cd part2_model
python build_manifest.py --music21 --maestro PATH/maestro-v3.0.0 --emopia PATH/EMOPIA_2.2
python tokenize_data.py
python baseline.py --task period        # and --task mood
python export_catalog.py                # writes ../recommender/catalog.csv, embeddings.npy, models.joblib
# BERT (GPU recommended, e.g. Colab A100)
python pretrain.py --steps 20000
python finetune.py --task period --epochs 20 --seed 0   # seeds 0-2; --no-pretrain for the ablation
python finetune.py --task mood --epochs 20 --seed 0
python analyze.py --task period                         # shuffle test + token ablation
python composer_holdout.py              # optional analyses
python folk_test.py

cd ../recommender
python recommender.py                   # example query on all three systems
python evaluate.py                      # label match + rating_sheet.csv + answer_key.csv
python make_rating_page.py              # rating_page.html for raters
python make_annotation_page.py          # annotation_page.html for mood annotators
```

After the human studies:

```bash
cd recommender
python evaluate.py --score ratings_*.csv     # one file per rater, named after them
python make_annotation_page.py --merge mood_catherine.csv mood_shahd.csv mood_rachel.csv mood_royce.csv
cd ../part2_model && python agreement.py data/mood_annotations.csv
cd ../recommender && python make_annotation_page.py --compare ../part2_model/data/mood_annotations_agreed.csv
```

Team pieces: `python team_pieces/merge_pages.py` (from the repo root).

Add a new piece to the catalog (e.g. an upload from the website); Folk is a flag the
uploader sets, never a model prediction, and a query containing "folk" filters on it:

```bash
cd recommender
python add_piece.py ../team_pieces/merged/piece10.mid --title "Feng Yang Hua Gu" --composer "Chinese traditional" --folk
python add_piece.py song.mxl --dry-run            # classify only
python add_piece.py --remove user_feng_yang_hua_gu   # undo
```

From Python: `from add_piece import add_piece, remove_piece`.

## OMR evaluation (Part 1)

`team_pieces/corrected/` holds hand-corrected versions of the page-level Audiveris files in `team_pieces/originals/`. To compare them, run from the repo root:

```bash
pip install music21
python team_pieces/compare_omr.py team_pieces/corrected team_pieces/originals
```

Files are matched by name, ignoring case, underscores, hyphens, spaces and a trailing `corrected` (`piece1pg1corrected.mxl` matches `piece1_pg1.mxl`). A note is correct only if its pitch, length and position in the measure all match.

The script writes `omr_results.csv` to the folder you run it from; the saved copy is `team_pieces/omr_results.csv`. It has note counts, error types, precision, recall, accuracy and error rate for each page, plus a pooled `ALL` row.

`piece1_pg4` (a cadenza page with no notes to compare) is excluded from the evaluation.

## GitHub Pages demo

The existing project website and interactive demo are together in `docs/index.html` (the demo is the `#demo` section). The old `docs/demo.html` URL redirects to it. GitHub Pages publishes main/docs at https://royce-gopaul.github.io/NLP_Project/. The demo uses the public, read-only snapshot in `docs/catalog.json`, including 15-second MIDI samples that play directly on the page; rebuild it after exporting a new catalog with:

```bash
python scripts/build_pages_catalog.py
```

Upload classification needs a separate Python service because GitHub Pages only serves static files. Deploy `demo_api.py` on a Python host with `requirements-demo.txt`, with the generated `recommender/models.joblib` and its matching `recommender/catalog.csv` and `recommender/embeddings.npy` available in the checkout. Start it with `uvicorn demo_api:app --host 0.0.0.0 --port 8000`, then set `window.MUSIC_DEMO_API` in the inline script in `docs/index.html` to that service's HTTPS URL. Set `MUSIC_DEMO_ORIGINS` on the API to the GitHub Pages origin (for example, `https://<user>.github.io`) to restrict browser requests. Uploads are classified without adding them to the catalog; the Folk checkbox is returned as a user-selected tag, not a model prediction.

## Results

| Test split | Majority | Bag of tokens | BERT (pretrained, 3 seeds) |
|---|---|---|---|
| Period (265 pieces), macro F1 | 0.09 | 0.84 | 0.88 ± 0.01 |
| Mood, EMOPIA (208 clips), macro F1 | 0.10 | 0.42 | 0.52 ± 0.02 |

- Period with whole composers held out (bag of tokens, 5-fold): macro F1 0.85 → 0.44 (periods with ≥ 2 composers).
- Mood agreement on 48 classical pieces: Cohen's κ 0.34, Fleiss' κ 0.33.
- Recommender label match (top 5): Label-only 0.94, Label + embeddings 0.94, Random 0.04.
- Blind listener ratings (1–5): Label + embeddings 3.93, Label-only 3.55, Random 3.01.

Full results and analysis are in the final report.

## Branches

- `main`: the integrated project.
- `part2-model`: Royce's original model code (merged into main).
- `part2-recommender`: Part 2 data, recommender, studies and team pieces (merged into main).
