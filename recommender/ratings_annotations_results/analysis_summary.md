# Recommender human study results

Processed the recommendation rating files and mood annotation files with the repository evaluation scripts. The raw CSVs are unchanged.

## Recommendation ratings

| Recommendation system | Mean rating (1–5) | Rated system appearances |
|---|---:|---:|
| Label + embeddings | 3.93 | 50 |
| Label-only | 3.55 | 47 |
| Random | 3.01 | 50 |

Inputs: `ratings_rater3.csv` and `ratings_rater4.csv` (125 rated rows per file).

## Mood annotations

Pairwise Cohen’s kappa was **0.34** (Fleiss’ kappa: **0.33**). Agreement was fair by the guide in `part2_model/agreement.py`.

A strict majority label was available for 24 pieces; the other 24 were ties and were left unlabeled in the majority file.

## Model versus majority labels

On the 24 pieces with a non-tied human label, the model reached **37.5% accuracy** and **0.243 macro F1**. Per-class F1: Joyful 0.36 (6 pieces), Tense 0.61 (9), Sad 0.00 (5), Calm 0.00 (4).

Treat this as an exploratory result because it excludes tied pieces.

## Generated files

- `../part2_model/data/mood_annotations.csv` — merged mood labels.
- `../part2_model/data/mood_annotations_agreed.csv` — strict-majority labels; ties are blank.
