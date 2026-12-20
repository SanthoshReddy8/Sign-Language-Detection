import argparse
import json
from collections import deque

import cv2
import numpy as np

import config
from src.hand_tracking import HandTracker, draw_hand, extract_keypoints
from src.preprocessing import load_recording, normalize_keypoints, recording_paths
from src.text_builder import TextBuilder
from src.webcam import Sampler, Webcam

WINDOW = "Sign Language Recognition"
FONT = cv2.FONT_HERSHEY_SIMPLEX
HEADER_HEIGHT, PANEL_HEIGHT, BUTTON_HEIGHT, MARGIN = 40, 190, 34, 12
BACKGROUND, BUTTON, WHITE, GREY = (30, 30, 30), (70, 70, 70), (255, 255, 255), (150, 150, 150)
GREEN, AMBER = (90, 220, 90), (0, 190, 255)
KEYS = {ord(" "): "add", 13: "add", 8: "undo", ord("c"): "clear", ord("p"): "pause", ord("q"): "quit"}


def predict_probabilities(model, window):
    """Return the probability of each sign for a full window of raw keypoints."""
    batch = normalize_keypoints(np.asarray(window))[np.newaxis]
    return model.predict_on_batch(batch)[0]


class Recognizer:
    """Process one raw landmark sample at a time, starting with an empty scene."""

    def __init__(self, model, builder):
        self.model = model
        self.builder = builder
        self.window = np.zeros((config.SEQUENCE_LENGTH, config.NUM_FEATURES), dtype=np.float32)
        self.recent = deque(maxlen=config.SMOOTHING_FRAMES)
        self.reset()

    def reset(self):
        self.window.fill(0)
        self.recent.clear()
        self.gap = 0
        self.label, self.confidence = None, 0.0
        self.builder.reset_tracking()

    def update(self, keypoints):
        self.window[:-1] = self.window[1:]
        self.window[-1] = keypoints
        self.label, self.confidence = None, 0.0
        self.gap = 0 if keypoints.any() else self.gap + 1
        if 0 < self.gap <= config.HAND_GAP_FRAMES:
            return
        if self.gap == config.HAND_GAP_FRAMES + self.builder.stable_frames:
            self.window.fill(0)
        if self.gap or np.count_nonzero(self.window.any(axis=1)) < config.MIN_HAND_FRAMES:
            self.recent.clear()
            self.builder.update(None)
            return

        self.recent.append(predict_probabilities(self.model, self.window))
        probabilities = np.mean(self.recent, axis=0)
        best = int(np.argmax(probabilities))
        self.label, self.confidence = config.ACTIONS[best], float(probabilities[best])
        self.builder.update(self.label if self.confidence >= config.CONFIDENCE_THRESHOLD else None)


def put_text(canvas, text, x, y, scale=0.6, color=WHITE, thickness=1):
    cv2.putText(canvas, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def text_width(text, scale, thickness=1):
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def fit_tail(text, max_width, scale, thickness):
    """Drop leading words until the text fits, so the newest words stay visible."""
    words = text.split(" ")
    while len(words) > 1 and text_width(text, scale, thickness) > max_width:
        words.pop(0)
        text = "... " + " ".join(words)
    return text


def button_layout(width, top, paused, confirm_words=config.CONFIRM_WORDS):
    """Return [(action, label, (x1, y1, x2, y2))] for a row of equal-width buttons."""
    buttons = [("undo", "Undo"), ("clear", "Clear"), ("pause", "Resume" if paused else "Pause"), ("quit", "Quit")]
    if confirm_words:
        buttons.insert(0, ("add", "Add word"))
    button_width = (width - MARGIN * (len(buttons) + 1)) // len(buttons)
    lefts = [MARGIN + i * (button_width + MARGIN) for i in range(len(buttons))]
    return [(action, label, (left, top, left + button_width, top + BUTTON_HEIGHT))
            for (action, label), left in zip(buttons, lefts)]


def draw_ui(frame, builder, label, confidence, paused):
    """Compose the window: title, video, recognized sign, text and buttons. Returns (canvas, buttons)."""
    height, width = frame.shape[:2]
    canvas = np.full((HEADER_HEIGHT + height + PANEL_HEIGHT, width, 3), BACKGROUND, dtype=np.uint8)
    title = "SIGN LANGUAGE RECOGNITION"
    put_text(canvas, title, (width - text_width(title, 0.7, 2)) // 2, 28, 0.7, WHITE, 2)

    canvas[HEADER_HEIGHT:HEADER_HEIGHT + height] = frame
    if paused:
        put_text(canvas, "PAUSED", (width - text_width("PAUSED", 1.2, 3)) // 2, HEADER_HEIGHT + height // 2, 1.2, AMBER, 3)

    top = HEADER_HEIGHT + height
    accepted = confidence >= config.CONFIDENCE_THRESHOLD
    put_text(canvas, "Recognized Sign:", MARGIN, top + 26, color=GREY)
    put_text(canvas, "Confidence:", MARGIN, top + 52, color=GREY)
    if label:
        color = GREEN if accepted else GREY
        put_text(canvas, label.replace("_", " "), 190, top + 26, 0.7, color, 2)
        put_text(canvas, f"{confidence:.0%}", 190, top + 52, 0.7, color, 2)
    else:
        put_text(canvas, "paused" if paused else "-", 190, top + 26, color=GREY)
    cv2.line(canvas, (MARGIN, top + 64), (width - MARGIN, top + 64), BUTTON, 1)

    put_text(canvas, "Recognized Text:", MARGIN, top + 86, color=GREY)
    pending = f"[{builder.pending.replace('_', ' ')}?]" if builder.pending else ""
    sentence = fit_tail(builder.text, width - 3 * MARGIN - text_width(pending, 0.7, 2), 0.7, 2)
    put_text(canvas, sentence, MARGIN, top + 114, 0.7, WHITE, 2)
    pending_x = MARGIN + (text_width(sentence, 0.7, 2) + MARGIN if sentence else 0)
    put_text(canvas, pending, pending_x, top + 114, 0.7, AMBER, 2)

    buttons = button_layout(width, top + 126, paused, builder.confirm_words)
    for action, text, (x1, y1, x2, y2) in buttons:
        highlighted = action == "add" and builder.pending
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BUTTON, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), AMBER if highlighted else GREY, 1)
        put_text(canvas, text, (x1 + x2 - text_width(text, 0.5)) // 2, y1 + 22, 0.5)
    hint = "Backspace: undo   C: clear   P: pause/resume   Q: quit"
    if builder.confirm_words:
        hint = "Space: add word   " + hint
    put_text(canvas, hint, MARGIN, top + 180, 0.42, GREY)
    return canvas, buttons


def load_classifier():
    if not config.MODEL_PATH.exists():
        raise SystemExit(f"{config.MODEL_PATH} not found. Train the model first: python -m src.train")
    metadata = config.MODEL_PATH.with_suffix(".json")
    try:
        settings = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read {metadata}. Restore it with the model or retrain: python -m src.train") from error
    if settings != config.model_settings():
        raise SystemExit("Sign order or sampling settings do not match the saved model. "
                         "Restore config.py or retrain: python -m src.train")
    import keras

    model = keras.models.load_model(config.MODEL_PATH, compile=False)
    if (model.input_shape[1:] != (config.SEQUENCE_LENGTH, config.NUM_FEATURES)
            or model.output_shape[-1] != len(config.ACTIONS)):
        raise SystemExit("The saved model does not match config.py (ACTIONS, SEQUENCE_LENGTH or MAX_HANDS). "
                         "Retrain: python -m src.train")
    model.predict_on_batch(np.zeros((1, config.SEQUENCE_LENGTH, config.NUM_FEATURES), dtype=np.float32))
    return model


def demo_frames():
    """Play the middle take of each available sign, separated by one second without a hand."""
    clips = []
    for action in config.ACTIONS:
        paths = recording_paths(action)
        if paths:
            clips.append((action, paths[len(paths) // 2]))
    if not clips:
        raise SystemExit(f"No recordings found in {config.DATASET_DIR}. Run: python -m src.data_collection")

    gap = np.zeros((config.SAMPLE_FPS, config.NUM_FEATURES), dtype=np.float32)
    for number, (action, path) in enumerate(clips, start=1):
        take = load_recording(path)
        for index, sample in enumerate(np.concatenate((take, gap))):
            frame = np.full((480, 640, 3), (41, 38, 35), dtype=np.uint8)
            title = f"Recording {number}/{len(clips)}: {action.replace('_', ' ')}"
            put_text(frame, title, MARGIN, 28, 0.65, WHITE, 2)
            progress = min(1.0, (index + 1) / len(take))
            cv2.line(frame, (0, 42), (int(640 * progress), 42), AMBER, 3)
            if not sample.any():
                status = "No hand detected" if index < len(take) else "Recording complete"
                put_text(frame, status, (640 - text_width(status, 0.7)) // 2, 265, 0.7, GREY)
            for hand in sample.reshape(-1, 21, 3):
                if hand.any():
                    points = [(int(point[0] * 640), int(point[1] * 432)) for point in hand]
                    draw_hand(frame[48:], points)
            yield frame, sample


class RecognitionWindow:
    def __init__(self, model, demo):
        self.demo = demo
        self.builder = TextBuilder(confirm_words=config.CONFIRM_WORDS and not demo)
        self.recognizer = Recognizer(model, self.builder)
        self.paused = False
        self.clicks = []
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.on_mouse)

    def on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append((x, y))

    def show(self, frame):
        label = None if self.paused else self.recognizer.label
        canvas, buttons = draw_ui(frame, self.builder, label, self.recognizer.confidence, self.paused)
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(10 if self.demo else 1) & 0xFF
        actions = {KEYS.get(ord(chr(key).lower()))}
        actions.update(action for x, y in self.clicks for action, _, (x1, y1, x2, y2) in buttons
                       if x1 <= x <= x2 and y1 <= y <= y2)
        self.clicks.clear()

        if "quit" in actions or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return False
        if "add" in actions:
            self.builder.confirm()
        if "undo" in actions:
            self.builder.backspace()
        if "clear" in actions:
            self.builder.clear()
        if "pause" in actions:
            self.paused = not self.paused
        if "clear" in actions or ("pause" in actions and not self.demo):
            self.recognizer.reset()
        return True


def run_demo(app):
    playback = demo_frames()
    sampler = Sampler()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    while True:
        if not app.paused and sampler.due():
            item = next(playback, None)
            if item is None:
                break
            frame, sample = item
            app.recognizer.update(sample)
        if not app.show(frame):
            break


def run_live(app):
    splash = np.full((480, 640, 3), BACKGROUND, dtype=np.uint8)
    put_text(splash, "Starting camera...", 220, 240)
    cv2.imshow(WINDOW, splash)
    cv2.waitKey(1)

    with Webcam() as cam, HandTracker() as tracker:
        sampler = Sampler()
        while (frame := cam.read()) is not None:
            if not app.paused:
                results = tracker.process(frame)
                tracker.draw(frame, results)
                if sampler.due():
                    app.recognizer.update(extract_keypoints(results))
            if not app.show(frame):
                break


def main():
    parser = argparse.ArgumentParser(description="Recognize signs from a webcam or recorded landmarks.")
    parser.add_argument("--demo", action="store_true", help="replay one recording per sign without a webcam")
    args = parser.parse_args()
    app = RecognitionWindow(load_classifier(), args.demo)
    try:
        if args.demo:
            run_demo(app)
        else:
            run_live(app)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    finally:
        cv2.destroyAllWindows()
    print(app.builder.text)


if __name__ == "__main__":
    main()
