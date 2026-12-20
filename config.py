from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "sign_language_lstm.keras"

ACTIONS = ["HELLO", "THANK_YOU", "YES", "NO", "HELP", "PLEASE", "SORRY", "STOP", "HOW", "ARE", "YOU"]

# Camera and hand tracking
CAMERA_INDEX = 0
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"  # downloaded on first run
HAND_MODEL_URL = "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task"
MAX_HANDS = 1               # 1 or 2; changing it means re-recording the dataset and retraining
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Data shape
SEQUENCE_LENGTH = 30                     # landmark samples per take
SAMPLE_FPS = 15                          # samples per second: a take lasts SEQUENCE_LENGTH / SAMPLE_FPS = 2 s
SEQUENCES_PER_ACTION = 30                # takes recorded per sign in one collection session
NUM_FEATURES = MAX_HANDS * 21 * 3        # 21 landmarks x (x, y, z) per hand
MIN_HAND_FRAMES = SEQUENCE_LENGTH // 2   # a sequence needs a visible hand in at least this many samples

# Training
EPOCHS = 100
BATCH_SIZE = 16
TEST_SPLIT = 0.2
RANDOM_SEED = 42

# Live prediction
CONFIDENCE_THRESHOLD = 0.8  # minimum probability to accept a sign
SMOOTHING_FRAMES = 5        # predictions averaged to reduce flicker
STABLE_FRAMES = 4           # consecutive predictions a sign must hold before it counts as a word
HAND_GAP_FRAMES = 2
CONFIRM_WORDS = True        # True: the user confirms each word; False: words are added automatically


def model_settings():
	"""Settings that determine how a classifier interprets input samples and output labels."""
	return {
		"actions": ACTIONS,
		"sequence_length": SEQUENCE_LENGTH,
		"sample_fps": SAMPLE_FPS,
		"num_features": NUM_FEATURES,
	}
