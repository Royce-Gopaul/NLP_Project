# Transcription and Analysis of Music

CSCI-SHU 376 Natural Language Processing, Team 1: Royce Gopaul, Shahd Kamal, Rachel Te, Catherine Yi.

We treat symbolic music as a language:

1. **Part 1 (OMR):** sheet music images → MusicXML with Audiveris / oemer.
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
│   ├── make_rating_page.py    listening page for the blind recommender ratings (RQ4)
│   └── make_annotation_page.py listening page for human mood labels, merge + compare with the model
├── team_pieces/               Part 1 output used in Part 2 (10 folk pieces + 1 classical test page)
│   ├── pieces.csv             title, origin, folk flag, pages, status of each piece
│   ├── originals/             Audiveris output per page (.mxl, .omr); page images live in the team Drive
│   ├── merged/                one MusicXML + MIDI per piece (built by merge_pages.py)
│   ├── merge_pages.py         join pages, fix missing time signatures, report bad measures
│   └── FIXES.md               measures still to correct by hand, files to re-export from Audiveris
└── report/                    final report (ACL format): report.tex, references.bib, acl.sty, acl_natbib.bst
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
python export_catalog.py                # writes ../recommender/catalog.csv and embeddings.npy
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
python evaluate.py --score ratings_rater1.csv ratings_rater2.csv ratings_rater3.csv ratings_rater4.csv
python make_annotation_page.py --merge mood_catherine.csv mood_shahd.csv mood_rachel.csv
cd ../part2_model && python agreement.py data/mood_annotations.csv
cd ../recommender && python make_annotation_page.py --compare ../part2_model/data/mood_annotations_agreed.csv
```

Team pieces: `python team_pieces/merge_pages.py` (from the repo root).

## Results so far

| | Majority | Bag of tokens |
|---|---|---|
| Period, test split (264 pieces) | 0.36 acc | 0.89 acc / 0.85 macro F1 |
| Period, composers held out (5-fold) | | 0.47 acc / 0.37 macro F1 |
| Mood, EMOPIA test (208 clips) | 0.24 acc | 0.42 acc / 0.42 macro F1 |

Recommender label match (top 5): Label-only 0.94, Label + embeddings 0.94, Random 0.04.
Human ratings and mood agreement are pending. See `report/report.tex`.

## Branches

- `main`: the integrated project.
- `part2-model`: Royce's original model code.
- `part2-recommender`: Part 2 data, recommender, studies, team pieces and report (this work).
