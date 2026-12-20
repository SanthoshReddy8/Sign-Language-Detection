import sys
import time

import cv2

import config

# On Windows the default backend (MSMF) took about 15 s to open the camera; DirectShow takes about 1 s.
BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


class Sampler:
    """Paces landmark sampling so recorded and live sequences span the same time at any camera frame rate."""

    def __init__(self, fps=config.SAMPLE_FPS):
        self.interval = 1 / fps
        self.next = time.monotonic()

    def due(self):
        now = time.monotonic()
        if now < self.next:
            return False
        self.next = max(self.next + self.interval, now)  # steady schedule, without catching up after a stall
        return True


class Webcam:
    def __init__(self, index=config.CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index, BACKEND)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Check CAMERA_INDEX in config.py.")

    def read(self):
        """Return the next frame mirrored (selfie view), or None if the camera stopped delivering."""
        ok, frame = self.cap.read()
        return cv2.flip(frame, 1) if ok else None

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


if __name__ == "__main__":
    with Webcam() as cam:
        while (frame := cam.read()) is not None:
            cv2.imshow("Webcam test - press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()
