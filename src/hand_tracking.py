import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

import config

vision = mp.tasks.vision
HAND_LABELS = ("Left", "Right")
HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS


def draw_hand(frame, points):
    for connection in HAND_CONNECTIONS:
        cv2.line(frame, points[connection.start], points[connection.end], (0, 255, 0), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1, cv2.LINE_AA)


def ensure_hand_model():
    """Download MediaPipe's hand landmark model on first use."""
    if config.HAND_MODEL_PATH.exists():
        return
    config.HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the MediaPipe hand model to {config.HAND_MODEL_PATH} ...")
    partial = config.HAND_MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(config.HAND_MODEL_URL, partial)
    partial.replace(config.HAND_MODEL_PATH)


class HandTracker:
    def __init__(self):
        ensure_hand_model()
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(config.HAND_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.MAX_HANDS,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def process(self, frame):
        """Detect hands in a BGR frame and return MediaPipe's HandLandmarkerResult."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        # VIDEO mode rejects timestamps that do not strictly increase.
        self._timestamp_ms = max(self._timestamp_ms + 1, int(time.monotonic() * 1000))
        return self.landmarker.detect_for_video(image, self._timestamp_ms)

    def draw(self, frame, results):
        height, width = frame.shape[:2]
        for hand in results.hand_landmarks:
            points = [(int(lm.x * width), int(lm.y * height)) for lm in hand]
            draw_hand(frame, points)

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def extract_keypoints(results):
    """Flatten a detection into a (NUM_FEATURES,) vector of x, y, z per landmark; a missing hand is zeros."""
    hands = np.zeros((config.MAX_HANDS, 21, 3), dtype=np.float32)
    filled = set()
    for landmarks, handedness in zip(results.hand_landmarks, results.handedness):
        # With two hands, each keeps a fixed slot by handedness label (mirrored frames swap the label, consistently).
        slot = HAND_LABELS.index(handedness[0].category_name) if config.MAX_HANDS == 2 else 0
        if slot in filled:  # both hands got the same label: use the free slot
            slot = 1 - slot
        filled.add(slot)
        hands[slot] = [(lm.x, lm.y, lm.z) for lm in landmarks]
    return hands.flatten()


if __name__ == "__main__":
    from src.webcam import Webcam

    with Webcam() as cam, HandTracker() as tracker:
        while (frame := cam.read()) is not None:
            tracker.draw(frame, tracker.process(frame))
            cv2.imshow("Hand tracking test - press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()
