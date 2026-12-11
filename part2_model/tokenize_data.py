"""Step 2: turn every MIDI in the manifest into REMI tokens with MidiTok.

Writes data/tokenizer.json (the vocabulary) and data/tokens.jsonl
(one line per piece: {"piece_id": ..., "ids": [...]}).

Choices that matter (see README):
  * use_velocities=False -> drop loudness. Scores have flat velocity but MAESTRO
    performances don't, so velocity would let the model guess the *source*
    instead of the period.
  * no tempo tokens   -> same reason; tempo markings are inconsistent across sources.
  * all parts merged into ONE track, instrument tokens off -> otherwise the
    model learns 'choir sound = Renaissance, piano = Baroque' from how each
    source happened to save its files, not from the music.
  * no BPE            -> keeps tokens readable for the feature-importance step.
"""
import json

import pandas as pd
from miditok import REMI, TokenizerConfig
from symusic import Score
from tqdm import tqdm

from common import MANIFEST, TOKENIZER, TOKENS


def make_tokenizer():
    config = TokenizerConfig(
        pitch_range=(21, 109),
        beat_res={(0, 4): 8, (4, 12): 4},
        use_velocities=False,
        use_chords=True,
        use_tempos=False,
        use_time_signatures=False,
        use_programs=False,
        special_tokens=["PAD", "BOS", "EOS", "MASK"],
    )
    return REMI(config)


def merge_tracks(score):
    """Put every note from every part into a single piano track."""
    from symusic import Track
    merged = Track(program=0, is_drum=False)
    for t in score.tracks:
        if not t.is_drum:
            merged.notes.extend(t.notes)
    merged.notes.sort(key=lambda n: (n.time, n.pitch))
    score.tracks.clear()
    score.tracks.append(merged)
    return score


def main():
    man = pd.read_csv(MANIFEST, dtype=str).fillna("")
    tok = make_tokenizer()
    tok.save(TOKENIZER)
    n_ok = 0
    with open(TOKENS, "w") as f:
        for _, r in tqdm(man.iterrows(), total=len(man)):
            try:
                seq = tok(merge_tracks(Score(r["midi_path"])))
                if isinstance(seq, list):  # one sequence per track; we have one track
                    seq = seq[0]
                ids = seq.ids
            except Exception as e:
                print(f"  skip {r['piece_id']}: {type(e).__name__}: {e}")
                ids = []
            f.write(json.dumps({"piece_id": r["piece_id"], "ids": ids}) + "\n")
            n_ok += bool(ids)
    print(f"tokenized {n_ok}/{len(man)} pieces, vocab size {len(tok)} -> {TOKENS}")


if __name__ == "__main__":
    main()
