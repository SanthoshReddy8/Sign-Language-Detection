import argparse
from collections import Counter

import numpy as np

import config
from src.prediction import Recognizer, load_classifier, predict_probabilities
from src.preprocessing import load_recording, recording_paths
from src.text_builder import TextBuilder


def score_take(model, take, action):
    """Compare a complete window with the words emitted by streaming that same take from rest."""
    best = int(np.argmax(predict_probabilities(model, take)))
    builder = TextBuilder(confirm_words=False)
    recognizer = Recognizer(model, builder)
    for sample in take:
        recognizer.update(sample)
    scores = Counter(takes=1, window=int(config.ACTIONS[best] == action))
    if builder.words == [action]:
        scores["text"] += 1
    elif not builder.words:
        scores["missed"] += 1
    else:
        scores["wrong"] += 1
    return scores


def print_row(name, scores):
    print(f"{name:<16} {scores['takes']:>6} {scores['window']:>8} {scores['text']:>8} "
          f"{scores['missed']:>8} {scores['wrong']:>8}")


def main():
    parser = argparse.ArgumentParser(description="Replay recordings through the saved model without a camera.")
    parser.add_argument("--session", help="only replay this exact signer_timestamp folder name")
    args = parser.parse_args()
    recordings = {action: recording_paths(action, args.session) for action in config.ACTIONS}
    if not any(recordings.values()):
        parser.error(f"No recordings found for {args.session or 'any session'} in {config.DATASET_DIR}")

    model = load_classifier()
    print(f"Recording replay: {args.session or 'all sessions'}")
    print("These takes may include training data. This is not an independent accuracy estimate.")
    print("Window = correct full take; Text = exactly one correct word; Wrong includes extra words.")
    print(f"{'Sign':<16} {'Takes':>6} {'Window':>8} {'Text':>8} {'Missed':>8} {'Wrong':>8}")
    total = Counter()
    for action, paths in recordings.items():
        scores = Counter()
        for path in paths:
            scores.update(score_take(model, load_recording(path), action))
        print_row(action, scores)
        total.update(scores)
    print_row("Total", total)
    print(f"Window matches: {total['window'] / total['takes']:.2%}   "
          f"Text matches: {total['text'] / total['takes']:.2%}")


if __name__ == "__main__":
    main()