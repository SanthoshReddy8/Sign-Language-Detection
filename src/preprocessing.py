import numpy as np
from sklearn.model_selection import GroupShuffleSplit

import config

MIDDLE_FINGER_MCP = 9


def normalize_keypoints(keypoints):
    """Make each hand wrist-relative and size-invariant. Accepts any array shaped (..., NUM_FEATURES).

    The wrist's own slot keeps its absolute x, y so the hand's movement across the frame is preserved.
    """
    hands = np.asarray(keypoints, dtype=np.float32).reshape(*np.shape(keypoints)[:-1], -1, 21, 3)
    wrist = hands[..., :1, :]
    relative = hands - wrist
    hand_size = np.linalg.norm(relative[..., MIDDLE_FINGER_MCP : MIDDLE_FINGER_MCP + 1, :], axis=-1, keepdims=True)
    relative = relative / np.where(hand_size > 0, hand_size, 1)  # undetected hands are all zeros and stay zeros
    relative[..., 0, :2] = wrist[..., 0, :2]
    return relative.reshape(np.shape(keypoints))


def recording_paths(action, session=None):
    """List takes by session and recording number, including recordings with custom names."""
    paths = (config.DATASET_DIR / action).glob("*/*.npy")
    if session is not None:
        paths = (path for path in paths if path.parent.name == session)
    return sorted(paths, key=lambda path: (path.parent.name, not path.stem.isdecimal(),
                                           int(path.stem) if path.stem.isdecimal() else path.stem))


def load_recording(path):
    """Read one raw take before normalization, playback or evaluation."""
    try:
        sequence = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        raise SystemExit(f"Cannot read recording {path}: {error}") from error
    expected = (config.SEQUENCE_LENGTH, config.NUM_FEATURES)
    if sequence.shape != expected:
        raise SystemExit(f"{path} has shape {sequence.shape}, expected {expected}. "
                         "Check SEQUENCE_LENGTH and MAX_HANDS or record it again.")
    if sequence.dtype.kind not in "fiu" or not np.isfinite(sequence).all():
        raise SystemExit(f"{path} contains invalid landmarks. Record it again.")
    if np.count_nonzero(sequence.any(axis=1)) < config.MIN_HAND_FRAMES:
        raise SystemExit(f"{path} has too few visible hand samples. Record it again.")
    return sequence.astype(np.float32, copy=False)


def load_dataset():
    """Return normalized X (samples, SEQUENCE_LENGTH, NUM_FEATURES), integer labels y, and each sample's session."""
    sequences, labels, sessions = [], [], []
    for label, action in enumerate(config.ACTIONS):
        for path in recording_paths(action):
            sequences.append(load_recording(path))
            labels.append(label)
            sessions.append(path.parent.name)
    if not sequences:
        raise SystemExit(f"No recordings found in {config.DATASET_DIR}. Run: python -m src.data_collection")
    return normalize_keypoints(np.stack(sequences)), np.array(labels), np.array(sessions)


def split_takes(labels, fraction):
    """Reserve the last fraction of each sign in the supplied order."""
    remaining, held_out = [], []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        if len(indices) < 2:
            raise SystemExit(f"Not enough takes of {config.ACTIONS[label]} for training, validation and testing. "
                             "Record more samples with python -m src.data_collection.")
        size = min(len(indices) - 1, max(1, round(len(indices) * fraction)))
        remaining.extend(indices[:-size])
        held_out.extend(indices[-size:])
    return np.array(remaining), np.array(held_out)


def split_dataset(X, y, sessions):
    """Prefer a separate signer, then a separate session, with every sign on both sides."""
    signers = np.array([session.rsplit("_", 1)[0] for session in sessions])
    sign_count = len(np.unique(y))
    for kind, groups in (("signer", signers), ("session", sessions)):
        if len(set(groups)) < 2:
            continue
        splitter = GroupShuffleSplit(n_splits=20, test_size=config.TEST_SPLIT, random_state=config.RANDOM_SEED)
        valid = [(train, test) for train, test in splitter.split(X, y, groups)
                 if len(np.unique(y[train])) == len(np.unique(y[test])) == sign_count]
        if valid:
            train, test = min(valid, key=lambda split: abs(len(split[1]) / len(y) - config.TEST_SPLIT))
            print(f"Test set: held-out {kind}(s) {', '.join(sorted(set(groups[test])))}")
            break
    else:
        print(f"WARNING: No independent session split covers all signs. Using the last {config.TEST_SPLIT:.0%} "
              "of each sign's takes. Accuracy may be optimistic. Record a second complete session, "
              "ideally with another signer.")
        train, test = split_takes(y, config.TEST_SPLIT)

    train = np.random.default_rng(config.RANDOM_SEED).permutation(train)
    return X[train], X[test], y[train], y[test]


if __name__ == "__main__":
    X, y, sessions = load_dataset()
    print(f"X: {X.shape}  y: {y.shape}")
    for label, action in enumerate(config.ACTIONS):
        print(f"  {action}: {np.sum(y == label)} sequences")
    for session in sorted(set(sessions)):
        print(f"  session {session}: {np.sum(sessions == session)} sequences")
