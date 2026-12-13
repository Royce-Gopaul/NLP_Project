# Mood + period classification from symbolic music

Part 2 of *Transcription and Analysis of Music* (CSCI-SHU 376, Team 1).
Model, baselines, and feature-importance analysis.

```
MusicXML / MIDI ─► music21 ─► MidiTok REMI tokens ─┬─► bag of tokens ─► logistic regression   (baseline)
                                                    └─► small BERT: pretrain (masked tokens)
                                                                    ─► fine-tune ─► "Calm", "Baroque"
```

## Setup

```bash
pip install -r requirements.txt
```

For pretraining and fine-tuning, use a GPU. On Colab: upload this folder (or clone the repo), then
**Runtime → Change runtime type → T4 GPU**, then `!pip install -r requirements.txt` and run the commands below with a leading `!`.
Every script prints `--help`.

## Run order

| Step | Command | What it makes |
|---|---|---|
| 1. Collect data | `python build_manifest.py --music21 [--maestro DIR] [--emopia DIR] [--team CSV]` | `data/manifest.csv`, `data/midi/` |
| 2. Tokenize | `python tokenize_data.py` | `data/tokens.jsonl`, `data/tokenizer.json` |
| 3. Baselines | `python baseline.py --task period` (and `--task mood`) | majority + bag-of-tokens scores, top tokens per class |
| 4. Pretrain | `python pretrain.py --steps 20000` | `checkpoints/pretrained/` |
| 5. Fine-tune | `python finetune.py --task period` | `checkpoints/period_pretrained/`, test scores |
| 5b. Ablation | `python finetune.py --task period --no-pretrain` | same model without pretraining (our version of Ji's 34.5 → 42.9) |
| 6. Analysis | `python analyze.py --task period` | shuffle test (RQ3) + token-type ablation |
| Labels | `python agreement.py data/mood_annotations.csv` | Cohen's / Fleiss' kappa + majority labels |
| 7. Catalog | `python export_catalog.py` | `../recommender/catalog.csv`, `embeddings.npy` for the recommender |
| 8. Extra tests | `python composer_holdout.py [--source maestro]`, `python folk_test.py` | period with composers held out; predictions for `../team_pieces/merged/` |

Every score is appended to `results/results.jsonl`, so you can build the RQ3 table from that file.

Quick smoke test (about 5 minutes on a laptop):
```bash
python build_manifest.py --music21 --music21-scale 0.12
python tokenize_data.py
python baseline.py --task period
python pretrain.py --size tiny --steps 200 --max-len 256
python finetune.py --task period --epochs 3 --steps-per-epoch 30 --max-len 256
python analyze.py --task period --max-len 256
```
Use the same `--max-len` for all three model steps.

## Data sources

| Source | Gives us | How to get it |
|---|---|---|
| music21 corpus | **period**: Medieval, Renaissance, Baroque (Bach), Classical | built in, nothing to download |
| MAESTRO v3 | **period** for ~1,200 piano performances, using the composer → period map in `build_manifest.py` | download the *MIDI-only* zip from magenta.tensorflow.org/datasets/maestro |
| EMOPIA | **mood**: 1,087 pop-piano clips in Russell's 4 quadrants (Q1 Joyful, Q2 Tense, Q3 Sad, Q4 Calm) | zenodo.org/records/5257995 |
| Our pieces | mood + period for our own pieces (Part 1 output) | CSV with columns `path,mood,period`, passed as `--team` |

**Splits** are made by `group`, so every performance of the same piece (MAESTRO) and every clip from the same song (EMOPIA) lands in the same split. Splits come from a hash, so they stay the same across reruns and machines. Shahd's split pipeline can replace this; just keep the `split` column in `manifest.csv`.

**Label names.** Edit `COMPOSER_PERIOD` and `EMOPIA_MOOD` in `build_manifest.py` so they match the labels on our slides.

## Design choices (and why)

* **One merged track, no instrument tokens.** In the first test, the baseline scored a *perfect* 1.0 by learning "choir instrument = Renaissance, piano = Baroque" from how each source happened to save its files. All parts are now merged into a single track.
* **No velocity or tempo tokens.** Printed scores have flat loudness and MAESTRO performances don't, so these tokens would let the model detect the *source* (score vs. performance) instead of the period.
* **No BPE.** Tokens stay readable (`Pitch_60`, `Duration_1.0.8`), so the feature-importance output means something.
* **Class-balanced sampling and macro F1.** Rare labels count as much as common ones.
* **Pretraining uses train-split music only**, so test pieces never leak in.

## Things to watch out for

* **Period vs. composer.** In the music21 corpus, a "period" is mostly one composer (Baroque is almost all Bach). A model can score well by recognising Bach rather than the Baroque. Ways to check: add MAESTRO for more composers per period, and if there's time, hold out whole *composers* for the test set.
* **Score vs. performance.** MAESTRO is performed MIDI (rubato, uneven timing), while music21 and our Part 1 output are clean scores. If MAESTRO pieces end up in a different period than the score pieces, the model can learn "messy timing = Romantic." Check the per-source confusion matrices.
* **EMOPIA is pop.** The final mood numbers should come from our own labeled classical pieces. EMOPIA is for training.
* **Small test sets give noisy scores.** With fewer than ~50 test pieces, rerun `finetune.py` with `--seed 1`, `--seed 2` and report the mean.

## Files

```
build_manifest.py   step 1: sources -> manifest.csv (+ MIDI conversion via music21)
tokenize_data.py    step 2: MIDI -> REMI tokens (MidiTok)
baseline.py         step 3: majority + bag-of-tokens logistic regression, top tokens
model.py            BERT config + batching helpers
pretrain.py         step 4: masked-token pretraining
finetune.py         step 5: classification, piece-level evaluation
analyze.py          step 6: shuffle test + token-type ablation
agreement.py        annotator agreement (kappa) + majority labels
common.py           paths, data loading, chunking, metrics
```
