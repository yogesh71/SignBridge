import unittest
from unittest.mock import patch

import cv2
import mediapipe as mp
import numpy as np

from hand_landmarks import HandLandmarkExtractor, pack_landmarks


containers = mp.tasks.components.containers


def result_with(*hands):
    """Build a Tasks result with distinct coordinates for each hand."""
    categories = []
    landmarks = []
    for side, offset, confidence in hands:
        categories.append([containers.Category(category_name=side, score=confidence)])
        landmarks.append([
            containers.NormalizedLandmark(x=offset + i / 100, y=0.6, z=-i / 100)
            for i in range(21)
        ])
    return mp.tasks.vision.HandLandmarkerResult(categories, landmarks, [])


class LandmarkFeaturesTest(unittest.TestCase):
    def test_native_model_processes_a_blank_video_frame(self):
        blank = np.zeros((192, 192, 3), dtype=np.uint8)
        with HandLandmarkExtractor(video=True) as extractor:
            packed = extractor.extract(blank, timestamp_ms=0)
        self.assertEqual(packed.detections, ())
        np.testing.assert_array_equal(packed.presence, [False, False])
        np.testing.assert_array_equal(packed.features, np.zeros(126))

    def test_no_hands_returns_fixed_shapes_and_types(self):
        packed = pack_landmarks(result_with())
        self.assertEqual(packed.coordinates.shape, (2, 21, 3))
        self.assertEqual(packed.features.shape, (126,))
        self.assertEqual(packed.features.dtype, np.float32)
        self.assertEqual(packed.presence.dtype, np.bool_)
        np.testing.assert_array_equal(packed.features, np.zeros(126))
        np.testing.assert_array_equal(packed.presence, [False, False])

    def test_single_hand_uses_its_slot_and_zeros_other_hand(self):
        for side, slot in (("Left", 0), ("Right", 1)):
            with self.subTest(side=side):
                packed = pack_landmarks(result_with((side, 0.1, 0.9)))
                np.testing.assert_allclose(packed.coordinates[slot, 3], [0.13, 0.6, -0.03])
                np.testing.assert_array_equal(packed.coordinates[1 - slot], np.zeros((21, 3)))
                self.assertEqual(packed.presence.tolist(), [slot == 0, slot == 1])

    def test_two_hands_are_flattened_left_then_right_in_xyz_order(self):
        packed = pack_landmarks(result_with(("Right", 0.5, 0.95), ("Left", 0.1, 0.8)))
        np.testing.assert_array_equal(packed.presence, [True, True])
        expected = [value for offset in (0.1, 0.5) for i in range(21)
                    for value in (offset + i / 100, 0.6, -i / 100)]
        np.testing.assert_allclose(packed.features, expected)

    def test_duplicate_labels_keep_both_detections_and_pack_best_score(self):
        packed = pack_landmarks(result_with(("Right", 0.2, 0.9), ("Right", 0.5, 0.75)))
        self.assertEqual(len(packed.detections), 2)
        np.testing.assert_array_equal(packed.presence, [False, True])
        np.testing.assert_allclose(packed.coordinates[1, 0], [0.2, 0.6, 0.0])

    def test_video_miss_does_not_reuse_previous_landmarks(self):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        with patch("hand_landmarks.VISION.HandLandmarker.create_from_options") as factory:
            task = factory.return_value
            task.detect_for_video.side_effect = [result_with(("Left", 0.2, 0.9)), result_with()]
            with HandLandmarkExtractor(video=True) as extractor:
                first = extractor.extract(frame, timestamp_ms=0)
                second = extractor.extract(frame, timestamp_ms=33)
            self.assertEqual(factory.call_args.args[0].num_hands, 2)
            self.assertEqual([call.args[1] for call in task.detect_for_video.call_args_list], [0, 33])
            task.close.assert_called_once()
        self.assertEqual(first.presence.tolist(), [True, False])
        self.assertEqual(second.presence.tolist(), [False, False])
        np.testing.assert_array_equal(second.features, np.zeros(126))

    def test_already_mirrored_input_is_unflipped_and_converted_to_rgb(self):
        frame = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
        with patch("hand_landmarks.VISION.HandLandmarker.create_from_options") as factory:
            task = factory.return_value
            task.detect.return_value = result_with(("Right", 0.2, 0.9))
            with HandLandmarkExtractor() as extractor:
                packed = extractor.extract(cv2.flip(frame, 1), input_mirrored=True)
            image = task.detect.call_args.args[0]
        np.testing.assert_array_equal(image.numpy_view(), frame[:, :, ::-1])
        self.assertEqual(packed.presence.tolist(), [False, True])

    def test_timestamp_mode_is_explicit(self):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        with patch("hand_landmarks.VISION.HandLandmarker.create_from_options"):
            with HandLandmarkExtractor(video=True) as extractor:
                with self.assertRaisesRegex(ValueError, "timestamp_ms"):
                    extractor.extract(frame)
            with HandLandmarkExtractor() as extractor:
                with self.assertRaisesRegex(ValueError, "timestamp_ms"):
                    extractor.extract(frame, timestamp_ms=1)


if __name__ == "__main__":
    unittest.main()
