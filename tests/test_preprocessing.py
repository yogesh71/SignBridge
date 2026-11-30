import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from asl_citizen import OFFICIAL_COLUMNS, SPLITS
from hand_landmarks import FrameLandmarks, LANDMARK_COUNT
from phase3_features import BodyNormalizer, COORD_COUNT, FEATURE_COUNT, FRAME_COUNT, POSE_POINTS, valid_sequences
from preprocess_dataset import cached_clip, load_samples, sampled_frames, uniform_indices


class PreprocessingTest(unittest.TestCase):
    def test_uniform_sampling_covers_both_endpoints_and_repeats_short_clips(self):
        long_clip = uniform_indices(100)
        self.assertEqual(long_clip.shape, (30,))
        self.assertEqual((long_clip[0], long_clip[-1]), (0, 99))
        self.assertTrue(np.isin(np.diff(long_clip), [3, 4]).all())
        short_clip = uniform_indices(3)
        np.testing.assert_array_equal(np.unique(short_clip), [0, 1, 2])
        self.assertEqual(short_clip.size, 30)
        np.testing.assert_array_equal(uniform_indices(1), np.zeros(30))
        with self.assertRaises(ValueError):
            uniform_indices(0)

    def test_sampling_falls_back_to_decoded_length_when_metadata_is_wrong(self):
        class Capture:
            def __init__(self):
                self.position = -1

            def get(self, _property):
                return 2.0

            def grab(self):
                self.position += 1
                return self.position < 3

            def retrieve(self):
                return True, np.full((2, 2, 3), self.position, dtype=np.uint8)

            release = Mock()

        captures = [Capture(), Capture(), Capture()]
        with patch("preprocess_dataset.open_video", side_effect=captures) as open_video:
            indices, frames, _ = sampled_frames(Path("sample.mp4"))
        self.assertEqual(open_video.call_count, 3)
        self.assertEqual(captures[0].release.call_count, 3)
        np.testing.assert_array_equal(indices, uniform_indices(3))
        self.assertEqual({index: int(frame[0, 0, 0]) for index, frame in frames.items()}, {0: 0, 1: 1, 2: 2})

    def test_normalizer_preserves_body_relative_motion_and_masks_missing_points(self):
        coordinates = np.zeros((2, LANDMARK_COUNT, 3), dtype=np.float32)
        coordinates[0, 0] = (0.7, 0.8, -0.08)
        hands = FrameLandmarks(coordinates, np.array([True, False]), ())
        pose = np.zeros((len(POSE_POINTS), 3), dtype=np.float32)
        pose[1:3] = [(0.3, 0.4, 0.1), (0.7, 0.4, 0.1)]
        visible = np.array([False, True, True, False, False, False, False])
        body = BodyNormalizer()
        result = body.encode(hands, pose, visible, (400, 800, 3))
        np.testing.assert_allclose(result[:3], [0.5, 0.5, -0.2], atol=1e-6)
        np.testing.assert_array_equal(result[63:126], 0)
        np.testing.assert_array_equal(result[COORD_COUNT:COORD_COUNT + 42], [1] * 21 + [0] * 21)
        self.assertEqual(result[-1], 1)
        np.testing.assert_allclose(result[129:135], [-0.5, 0, 0, 0.5, 0, 0], atol=1e-6)

        coordinates[0, 0, 0] += 0.1
        missed = body.encode(hands, np.zeros_like(pose), np.zeros_like(visible), (400, 800, 3))
        np.testing.assert_allclose(missed[:3], [0.75, 0.5, -0.2], atol=1e-6)
        np.testing.assert_array_equal(missed[126:COORD_COUNT], 0)
        self.assertEqual(missed[-1], 0)
        fresh = BodyNormalizer().encode(hands, np.zeros_like(pose), np.zeros_like(visible), (400, 800, 3))
        self.assertFalse(np.allclose(fresh[:3], missed[:3]))

    def test_sequence_validation_rejects_non_finite_and_mask_inconsistent_coordinates(self):
        zeros = np.zeros((FRAME_COUNT, FEATURE_COUNT), dtype=np.float32)
        self.assertTrue(valid_sequences(zeros))
        for index, value in ((0, 0.5), (0, np.nan), (0, np.inf), (COORD_COUNT, 0.5)):
            with self.subTest(index=index, value=value):
                bad = zeros.copy()
                bad[0, index] = value
                self.assertFalse(valid_sequences(bad))
        self.assertFalse(valid_sequences(zeros.astype(np.float64)))

    def test_cache_resumes_and_rebuilds_corrupt_or_changed_entries(self):
        sequence = np.zeros((FRAME_COUNT, FEATURE_COUNT), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            path.write_bytes(b"version one")
            with patch("preprocess_dataset.extract_clip", return_value=sequence) as extract:
                self.assertFalse(cached_clip(path, Path(directory))[1])
                self.assertTrue(cached_clip(path, Path(directory))[1])
                next(Path(directory).glob("*.npy")).write_bytes(b"invalid")
                self.assertFalse(cached_clip(path, Path(directory))[1])
                path.write_bytes(b"version two")
                self.assertFalse(cached_clip(path, Path(directory))[1])
                self.assertEqual(extract.call_count, 3)

    def test_phase1_manifest_cannot_move_video_to_other_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            official = root / "official"
            selected = root / "selected"
            for path in (official, selected):
                (path / "splits").mkdir(parents=True)
                for split in SPLITS:
                    self.write_manifest(path, split, split)
            (selected / "vocabulary.csv").write_text("rank,gloss,asl_lex_code\n1,HELLO,ABC\n")
            _, class_ids, samples = load_samples(official, selected)
            self.assertEqual(class_ids, {"HELLO": 0})
            self.assertEqual([sample.split for sample in samples], list(SPLITS))
            self.write_manifest(selected, "train", "test")
            with self.assertRaisesRegex(ValueError, "exactly the official train rows"):
                load_samples(official, selected)

    @staticmethod
    def write_manifest(root: Path, split: str, video_split: str) -> None:
        with (root / "splits" / f"{split}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(OFFICIAL_COLUMNS)
            writer.writerow([video_split, f"{video_split}-HELLO.mp4", "HELLO", "ABC"])


if __name__ == "__main__":
    unittest.main()
