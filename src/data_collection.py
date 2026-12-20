import argparse
import re
import time

import cv2
import numpy as np

import config
from src.hand_tracking import HandTracker, extract_keypoints
from src.webcam import Sampler, Webcam

WINDOW = "Data collection - press q to quit"
GET_READY_SECONDS = 2.0
SPACE, QUIT = ord(" "), ord("q")


def show(frame, text, color, progress=0.0):
    """Display the frame with a status line and progress bar, and return the key pressed, if any."""
    width = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (width, 56), (40, 40, 40), -1)
    cv2.rectangle(frame, (0, 48), (int(width * progress), 56), color, -1)
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    cv2.imshow(WINDOW, frame)
    return cv2.waitKey(1) & 0xFF


def wait_for_start(cam, tracker, action):
    """Show the live feed until Space is pressed. Returns False if the user quit."""
    while (frame := cam.read()) is not None:
        tracker.draw(frame, tracker.process(frame))
        key = show(frame, f"Next sign: {action} - press Space to start", (255, 255, 255))
        if key == SPACE:
            return True
        if key == QUIT:
            return False
    return False


def record_sequence(cam, tracker, action, progress, retake):
    """Record one sample. Returns the (SEQUENCE_LENGTH, NUM_FEATURES) array, or None if the user quit."""
    notice = "No hand seen, again: " if retake else "Get ready: "
    start = time.monotonic()
    while (elapsed := time.monotonic() - start) < GET_READY_SECONDS:
        frame = cam.read()
        if frame is None:
            return None
        tracker.draw(frame, tracker.process(frame))
        if show(frame, f"{notice}{action} {progress}", (0, 200, 255), elapsed / GET_READY_SECONDS) == QUIT:
            return None

    sampler = Sampler()
    sequence = []
    while len(sequence) < config.SEQUENCE_LENGTH:
        frame = cam.read()
        if frame is None:
            return None
        results = tracker.process(frame)
        if sampler.due():
            sequence.append(extract_keypoints(results))
        tracker.draw(frame, results)
        text = f"Sign {action} now {progress}"
        if show(frame, text, (0, 0, 255), len(sequence) / config.SEQUENCE_LENGTH) == QUIT:
            return None
    return np.array(sequence)


def collect(actions, signer):
    """Record one session: dataset/<SIGN>/<signer>_<timestamp>/<n>.npy for each sign."""
    session = f"{signer}_{time.strftime('%Y%m%d-%H%M%S')}"
    with Webcam() as cam, HandTracker() as tracker:
        for action in actions:
            if not wait_for_start(cam, tracker, action):
                return
            folder = config.DATASET_DIR / action / session
            saved, retake = 0, False
            while saved < config.SEQUENCES_PER_ACTION:
                progress = f"({saved + 1}/{config.SEQUENCES_PER_ACTION})"
                sequence = record_sequence(cam, tracker, action, progress, retake)
                if sequence is None:
                    return
                retake = np.count_nonzero(sequence.any(axis=1)) < config.MIN_HAND_FRAMES
                if retake:
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / f"{saved}.npy", sequence)
                saved += 1
            print(f"{action}: saved {saved} sequences to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record one session of sign samples.")
    parser.add_argument("signs", nargs="*", type=str.upper, help="signs to record (default: all in config.ACTIONS)")
    parser.add_argument("--signer", default="signer1", help="name of the person signing (letters, digits, - and _)")
    args = parser.parse_args()

    unknown = [sign for sign in args.signs if sign not in config.ACTIONS]
    if unknown:
        parser.error(f"unknown sign(s): {', '.join(unknown)}. Choose from: {', '.join(config.ACTIONS)}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.signer):
        parser.error("--signer may only contain letters, digits, - and _")

    collect(args.signs or config.ACTIONS, args.signer)
    cv2.destroyAllWindows()
