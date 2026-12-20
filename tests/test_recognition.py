import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import config
from src.evaluate import score_take
from src.prediction import Recognizer, load_classifier
from src.preprocessing import normalize_keypoints, split_dataset, split_takes
from src.text_builder import TextBuilder


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.hand = np.ones(config.NUM_FEATURES, dtype=np.float32)
        self.empty = np.zeros_like(self.hand)
        self.model = Mock()
        self.model.predict_on_batch.return_value = np.eye(len(config.ACTIONS))[:1]
        self.builder = TextBuilder(confirm_words=True)
        self.recognizer = Recognizer(self.model, self.builder)

    def feed(self, sample, count):
        for _ in range(count):
            self.recognizer.update(sample)

    def test_gaps_do_not_count_as_predictions_or_duplicate_words(self):
        self.feed(self.empty, config.SEQUENCE_LENGTH)
        self.feed(self.hand, config.MIN_HAND_FRAMES - 1)
        self.model.predict_on_batch.assert_not_called()
        self.feed(self.hand, config.STABLE_FRAMES - 1)
        self.feed(self.empty, config.HAND_GAP_FRAMES)
        self.assertIsNone(self.builder.pending)
        self.feed(self.hand, 1)
        self.assertTrue(self.builder.confirm())
        self.feed(self.hand, config.SEQUENCE_LENGTH)
        self.assertFalse(self.builder.confirm())
        self.feed(self.empty, config.HAND_GAP_FRAMES + config.STABLE_FRAMES)
        self.assertFalse(self.recognizer.window.any())
        self.feed(self.hand, config.SEQUENCE_LENGTH)
        self.assertTrue(self.builder.confirm())
        self.assertEqual(self.builder.words, [config.ACTIONS[0]] * 2)

    def test_pause_preserves_pending_word_and_clear_restarts_stability(self):
        self.feed(self.hand, config.SEQUENCE_LENGTH)
        self.recognizer.reset()
        self.assertTrue(self.builder.confirm())
        self.assertTrue(self.builder.text)
        self.builder.clear()
        self.feed(self.hand, config.MIN_HAND_FRAMES + config.STABLE_FRAMES - 2)
        self.assertFalse(self.builder.confirm())
        self.feed(self.hand, 1)
        self.assertTrue(self.builder.confirm())
        self.builder.backspace()
        self.assertEqual(self.builder.text, "")

    def test_clear_discards_both_stable_and_partial_signs(self):
        builder = TextBuilder(stable_frames=2, confirm_words=False)
        for _ in range(2):
            builder.update("THANK_YOU")
            builder.clear()
            builder.update("THANK_YOU")
            self.assertEqual(builder.text, "")
            builder.update("THANK_YOU")
            self.assertEqual(builder.text, "THANK YOU")
            builder.clear()

    def test_replay_counts_uncertain_prediction_as_missed(self):
        take = np.tile(self.hand, (config.SEQUENCE_LENGTH, 1))
        self.assertEqual(score_take(self.model, take, config.ACTIONS[0])["text"], 1)
        self.assertEqual(score_take(self.model, take, config.ACTIONS[1])["wrong"], 1)
        self.model.predict_on_batch.return_value = np.full((1, len(config.ACTIONS)), 1 / len(config.ACTIONS))
        self.assertEqual(score_take(self.model, take, config.ACTIONS[0])["missed"], 1)

    def test_reordered_labels_rejected_before_loading_weights(self):
        metadata = json.dumps(config.model_settings())
        with (patch.object(Path, "exists", return_value=True),
              patch.object(Path, "read_text", return_value=metadata),
              patch.object(config, "ACTIONS", config.ACTIONS[::-1]),
              self.assertRaisesRegex(SystemExit, "Sign order")):
            load_classifier()


class DatasetTests(unittest.TestCase):
    def test_normalization_preserves_motion_and_absent_hand(self):
        samples = np.zeros((2, 2, 21, 3), dtype=np.float32)
        samples[:, 0, 0] = [[0.2, 0.3, 0], [0.4, 0.5, 0]]
        samples[:, 0, 9] = [[0.2, 0.5, 0], [0.4, 0.9, 0]]
        result = normalize_keypoints(samples.reshape(2, -1)).reshape(samples.shape)
        np.testing.assert_allclose(result[:, 0, 0], samples[:, 0, 0])
        np.testing.assert_allclose(result[:, 0, 9, 1], 1)
        self.assertFalse(result[:, 1].any())

    def test_full_signer_and_session_holdout(self):
        labels = np.tile([0, 1], 10)
        for names in (["alex_1", "sam_2"], ["alex_1", "alex_2"]):
            with self.subTest(names=names):
                sessions = np.repeat(names, 10)
                train, test, train_labels, test_labels = split_dataset(np.arange(20), labels, sessions)
                self.assertTrue(set(sessions[train]).isdisjoint(sessions[test]))
                self.assertEqual(set(train_labels), {0, 1})
                self.assertEqual(set(test_labels), {0, 1})

    def test_single_session_uses_last_takes_and_keeps_validation_separate(self):
        labels = np.repeat([0, 1], 10)
        with patch.object(config, "TEST_SPLIT", 0.2):
            train, test, train_labels, _ = split_dataset(np.arange(20), labels, np.repeat("alex_1", 20))
        self.assertEqual(set(test), {8, 9, 18, 19})
        fit, validation = split_takes(train_labels, 0.2)
        self.assertTrue(set(train).isdisjoint(test))
        self.assertTrue(set(fit).isdisjoint(validation))
        self.assertEqual(set(train_labels[validation]), {0, 1})
        with self.assertRaisesRegex(SystemExit, "Not enough takes"):
            split_takes(np.array([0, 0, 1]), 0.2)