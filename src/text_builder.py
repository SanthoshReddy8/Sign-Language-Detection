import config


class TextBuilder:
    """Turns noisy per-frame predictions into a running sentence."""

    def __init__(self, stable_frames=config.STABLE_FRAMES, confirm_words=config.CONFIRM_WORDS):
        self.stable_frames = stable_frames
        self.confirm_words = confirm_words
        self.clear()

    def clear(self):
        self.words = []
        self.pending = None  # stable sign waiting for the user to confirm it
        self.reset_tracking()

    def reset_tracking(self):
        """Forget the current gesture without discarding text or a pending word."""
        self._candidate = None
        self._count = 0
        self._last_stable = None

    def update(self, label):
        """Feed one prediction per frame (None = no confident sign)."""
        if label != self._candidate:
            self._candidate = label
            self._count = 0
        self._count += 1
        if self._count != self.stable_frames:
            return

        # A held sign is offered once; a stable pause (None) lets the same sign be offered again.
        if label is not None and label != self._last_stable:
            self.pending = label
            if not self.confirm_words:
                self.confirm()
        self._last_stable = label

    def confirm(self):
        """Add the pending word to the sentence. Returns True if a word was added."""
        if self.pending is None:
            return False
        self.words.append(self.pending)
        self.pending = None
        return True

    def backspace(self):
        if self.words:
            self.words.pop()

    @property
    def text(self):
        return " ".join(self.words).replace("_", " ")
