import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from phase3_features import COORD_COUNT
from recognition import (
    AttemptDetails, Candidate, Capture, InferenceEngine, Mode, Prediction, RecognitionSession, Sampling,
    State, TimedFrame, sampling_plan, uniform_time_grid,
)
from recognition_diagnostics import DiagnosticsRecorder, PracticeStats


class CaptureDiagnosticsTest(unittest.TestCase):
    def test_irregular_live_grid_chooses_real_frames_and_preserves_endpoints(self):
        frame = np.zeros((72, 96, 3), dtype=np.uint8)
        times = [0, 30, 63, 190, 220, 253]
        frames = tuple(TimedFrame.from_bgr(t, frame) for t in times)
        grid = uniform_time_grid(frames)
        np.testing.assert_array_equal(grid, [0, 2, 2, 3, 3, 5])
        plan = sampling_plan(frames, 20, trim=True, live=True)
        np.testing.assert_array_equal(plan.source_grid, grid)
        self.assertEqual((plan.indices[0], plan.indices[-1]), (0, len(frames)-1))
        self.assertEqual(len(plan.indices), 30)
        self.assertTrue(set(plan.indices).issubset(set(grid)))

    def test_timed_take_excludes_countdown_and_post_deadline_frames(self):
        session = RecognitionSession(Mode.MANUAL, 30, timed=True, take_seconds=1, record_raw=True)
        keyboard = np.full((72, 96, 3), 200, dtype=np.uint8)
        sign = np.full_like(keyboard, 20)
        session.feed(keyboard, 0)
        session.toggle_manual()
        session.feed(keyboard, 1190)
        self.assertGreater(session.countdown_ms, 0)
        session.feed(sign, 1210)
        self.assertEqual(session.state, State.SIGNING)
        self.assertIsNone(session.toggle_manual())
        session.feed(sign, 2200)
        event = session.feed(keyboard, 2210)
        self.assertEqual(event.controls, "timed")
        self.assertEqual([frame.timestamp_ms for frame in event.frames], [1210, 2200])
        self.assertTrue(all((frame.raw == sign).all() for frame in event.frames))
        self.assertEqual(event.finish_ms, 2210)

    def test_practice_counts_all_completed_attempts_and_only_accepted_errors(self):
        stats = PracticeStats("THANKYOU")
        stats.record(Prediction(1, State.RECOGNIZED, (Candidate("THANKYOU", .8),)))
        stats.record(Prediction(1, State.RECOGNIZED, (Candidate("GOOD", .9),)))
        stats.record(Prediction(2, State.RECOGNIZED, (Candidate("GOOD", .6),)))
        stats.record(Prediction(3, State.UNCERTAIN, (Candidate("GOOD", .4),), "Below the confidence threshold"))
        summary = stats.summary()
        self.assertEqual(summary["attempts"], 3)
        self.assertEqual(summary["accuracy"], 1/3)
        self.assertEqual(summary["rejection_rate"], 1/3)
        self.assertEqual(summary["misclassifications"], {"GOOD": 1})

    def test_diagnostics_save_unscaled_bgr_features_and_rejection_reason(self):
        image = np.full((64, 84, 3), 5, dtype=np.uint8)
        image[:, :, 2] = 100
        frames = tuple(TimedFrame.from_bgr(t, image, 32, record_raw=True) for t in (100, 133))
        self.assertEqual(frames[0].image.shape[1], 32)
        capture = Capture(1, frames, 30, 133, 133, live=True, controls="timed")
        sequence = np.zeros((30, 197), dtype=np.float32)
        sequence[10:, COORD_COUNT] = 1
        plan = Sampling((0, 1), (0, 1), np.repeat([0, 1], 15), np.arange(2))
        prediction = Prediction(1, State.UNCERTAIN, (Candidate("GOOD", .8),), "Too short")
        with TemporaryDirectory() as directory:
            recorder = DiagnosticsRecorder(Path(directory), threshold=.5, intended="THANKYOU")
            recorder.write_attempt(capture, prediction, AttemptDetails(plan, sequence, True), intended="THANKYOU")
            attempt = recorder.path / "attempt-0001"
            np.testing.assert_array_equal(np.load(attempt / "frames_bgr.npy"), [image, image])
            np.testing.assert_array_equal(np.load(attempt / "timestamps_ms.npy"), [0, 33])
            np.testing.assert_array_equal(np.load(attempt / "features.npy"), sequence)
            metadata = json.loads((attempt / "capture.json").read_text())
            self.assertAlmostEqual(metadata["hand_coverage"]["any"], 2 / 3)
            self.assertEqual(metadata["sampling"]["estimated_signing_window"]["end_ms"], 33)
            self.assertEqual(metadata["prediction"]["reason"], "Too short")
            self.assertTrue(metadata["scores_diagnostic_only"])
            self.assertEqual(len(metadata["sampling"]["sampled_source_indices"]), 30)

    def test_diagnostic_scores_cannot_override_quality_rejection(self):
        frame = np.zeros((72, 96, 3), dtype=np.uint8)
        frames = tuple(TimedFrame.from_bgr(t, frame) for t in (0, 33))
        capture = Capture(3, frames, 30, 33, 33)
        engine = InferenceEngine()
        with patch.object(engine, "encode", return_value=np.zeros((30, 197), dtype=np.float32)):
            result, details = engine.analyze(capture, diagnostics=True)
        self.assertIs(result.state, State.UNCERTAIN)
        self.assertEqual(result.reason, "Capture is too short")
        self.assertEqual(len(result.candidates), 3)
        self.assertIsNone(result.gloss)
        self.assertTrue(details.scores_diagnostic_only)


if __name__ == "__main__":
    unittest.main()
