from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from hand_quality import EXPERIMENTS, QualityHands, active_window, in_window, indices_for, sampling_window, wrist_matches
from phase3_features import COORD_COUNT, FEATURE_COUNT, valid_sequences
from preprocess_quality import cached_clip


class HandQualityTest(unittest.TestCase):
    def test_static_or_ambiguous_motion_keeps_complete_clip(self):
        motion = np.zeros(90)
        self.assertIsNone(active_window(motion, 30))
        self.assertEqual(sampling_window(len(motion), None, 30), (0, 89))
        self.assertFalse(in_window(indices_for((0, 89)), None).any())

    def test_motion_window_preserves_margin_holds_and_at_least_sixty_percent(self):
        motion = np.zeros(120)
        motion[38:51] = 0.10
        motion[66:80] = 0.12
        core = active_window(motion, 30)
        self.assertIsNotNone(core)
        self.assertLessEqual(core[0], 38)
        self.assertGreaterEqual(core[1], 79)
        kept = sampling_window(len(motion), core, 30)
        self.assertLessEqual(kept[0], core[0] - 9)
        self.assertGreaterEqual(kept[1], core[1] + 9)
        self.assertGreaterEqual(kept[1] - kept[0] + 1, 72)
        samples = indices_for(kept)
        self.assertEqual(samples.shape, (30,))
        self.assertTrue(in_window(samples, core).any())

    @staticmethod
    def result(side=None):
        if side is None:
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        points = [SimpleNamespace(x=0.25, y=0.5, z=-0.1) for _ in range(21)]
        category = SimpleNamespace(category_name=side, score=0.9)
        return SimpleNamespace(hand_landmarks=[points], handedness=[[category]])

    def test_retry_is_used_only_on_empty_detection_and_maps_crop_coordinates(self):
        detector = QualityHands(EXPERIMENTS["center_retry"])
        detector._task = Mock()
        detector._retry = Mock()
        detector._task.detect_for_video.side_effect = [self.result("Right"), self.result(), self.result()]
        detector._retry.detect.side_effect = [self.result("Left"), self.result()]
        frame = np.zeros((48, 80, 3), dtype=np.uint8)
        original = detector.extract(frame, 0)
        self.assertEqual(original.presence.tolist(), [False, True])
        detector._retry.detect.assert_not_called()
        recovered = detector.extract(frame, 33)
        self.assertEqual(recovered.presence.tolist(), [True, False])
        np.testing.assert_allclose(recovered.coordinates[0, 0], [0.3125, 0.5, -0.075])
        missed = detector.extract(frame, 66)
        self.assertEqual(missed.presence.tolist(), [False, False])
        np.testing.assert_array_equal(missed.coordinates, np.zeros((2, 21, 3)))

    def test_schema_keeps_absent_coordinates_zero(self):
        empty = np.zeros((30, FEATURE_COUNT), dtype=np.float32)
        self.assertTrue(valid_sequences(empty))
        self.assertFalse(empty[:, COORD_COUNT:].any())

    def test_wrist_gate_rejects_neck_detection_and_wrong_side(self):
        pose = np.zeros((7, 3), dtype=np.float32)
        pose[1:3, :2] = [(0.3, 0.4), (0.7, 0.4)]
        pose[5:7, :2] = [(0.32, 0.65), (0.72, 0.55)]
        visible = np.array([False, True, True, False, False, True, True])
        near_left = SimpleNamespace(x=0.33, y=0.67)
        neck = SimpleNamespace(x=0.48, y=0.33)
        self.assertTrue(wrist_matches(near_left, "Left", (pose, visible), 0.75))
        self.assertFalse(wrist_matches(near_left, "Right", (pose, visible), 0.75))
        self.assertFalse(wrist_matches(neck, "Left", (pose, visible), 0.75))
        visible[5] = False
        self.assertFalse(wrist_matches(near_left, "Left", (pose, visible), 0.75))

    def test_phase31_cache_keeps_alignment_metadata_and_rebuilds_corruption(self):
        sequence = np.zeros((30, FEATURE_COUNT), dtype=np.float32)
        metadata = {"sample_start": 4, "sample_end": 26, "source_frames": 30}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "a.mp4"
            clip.write_bytes(b"test data")
            with patch("preprocess_quality.extract_clip", return_value=(sequence, metadata)) as extract:
                settings = EXPERIMENTS["wrist_gated_retry"]
                self.assertFalse(cached_clip(clip, root, settings, True)[2])
                actual, info, hit = cached_clip(clip, root, settings, True)
                self.assertTrue(hit)
                self.assertEqual(info, metadata)
                np.testing.assert_array_equal(actual, sequence)
                next(root.glob("*.npz")).write_bytes(b"damaged")
                self.assertFalse(cached_clip(clip, root, settings, True)[2])
                self.assertEqual(extract.call_count, 2)


if __name__ == "__main__":
    unittest.main()
