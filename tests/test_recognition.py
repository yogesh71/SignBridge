import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from phase3_features import COORD_COUNT, valid_sequences
from recognition import (
    Candidate, Capture, InferenceEngine, Mode, Prediction, RecognitionSession, Sampling, State, TimedFrame,
    Transcript, prediction_decision, sampling_plan, stability_views,
)
from recognize_webcam import Interface


class MotionStub:
    def __init__(self):
        self.values = []
        self.lag = 3
        self.energy = 0.0

    def append(self, _frame):
        self.values.append(self.energy)


class RecognitionTest(unittest.TestCase):
    frame = np.zeros((72, 96, 3), dtype=np.uint8)

    def test_timestamped_buffer_rejects_nonmonotonic_and_keeps_its_own_pixels(self):
        session = RecognitionSession(Mode.MANUAL, 30)
        bgr = self.frame.copy()
        session.feed(bgr, 0)
        session.toggle_manual()
        bgr[:] = 30
        session.feed(bgr, 33)
        with self.assertRaisesRegex(ValueError, "increase"):
            session.feed(bgr, 33)
        capture = session.toggle_manual()
        self.assertEqual([f.timestamp_ms for f in capture.frames], [0, 33])
        self.assertFalse(capture.frames[0].image.any())
        self.assertEqual(capture.finish_ms, 33)
        self.assertIs(session.state, State.PROCESSING)

    def test_sampling_retains_short_windows_and_repeats_indices(self):
        frames = tuple(TimedFrame.from_bgr(i*33, self.frame) for i in range(12))
        plan = sampling_plan(frames, 30, trim=True)
        self.assertIsNone(plan.active)
        self.assertEqual(plan.window, (0, 11))
        self.assertEqual(plan.indices.shape, (30,))
        np.testing.assert_array_equal(np.unique(plan.indices), np.arange(12))

    def test_temporal_views_preserve_order_and_missing_masks(self):
        sequence = np.zeros((30, 197), dtype=np.float32)
        sequence[:, 0] = np.arange(30)
        sequence[:, COORD_COUNT] = 1
        views = stability_views(sequence)
        self.assertEqual(views.shape, (3, 30, 197))
        np.testing.assert_array_equal(views[0], sequence)
        self.assertTrue((np.diff(views[:, :, 0], axis=1) >= 0).all())
        self.assertTrue(valid_sequences(views))

    def test_confidence_and_stability_are_both_required(self):
        for probabilities, expected, votes in (
            ([[.51, .49], [.40, .60], [.55, .45]], State.RECOGNIZED, 2),
            ([[.70, .30], [.30, .70], [.40, .60]], State.UNCERTAIN, 1),
            ([[.48, .29, .23], [.52, .40, .08], [.52, .47, .01]], State.UNCERTAIN, 3),
        ):
            with self.subTest(probabilities=probabilities):
                state, actual, _ = prediction_decision(np.array(probabilities), .50)
                self.assertIs(state, expected)
                self.assertEqual(actual, votes)

    def test_auto_event_closes_on_quiet_and_a_separate_repeat_commits_once(self):
        session = RecognitionSession(Mode.AUTOMATIC, 30)
        session._motion = motion = MotionStub()
        now = 0
        for expected in (1, 2):
            for _ in range(4):
                session.feed(self.frame, now)
                now += 40
            motion.energy = .06
            for _ in range(8):
                self.assertIsNone(session.feed(self.frame, now))
                now += 40
            self.assertIs(session.state, State.SIGNING)
            motion.energy = 0
            while (event := session.feed(self.frame, now)) is None:
                now += 40
            now += 40
            self.assertEqual(event.event_id, expected)
            self.assertGreaterEqual(event.finish_ms - event.boundary_ms, 480)
            prediction = Prediction(event.event_id, State.RECOGNIZED, (Candidate("YES", .9),))
            self.assertTrue(session.resolve(prediction))
            self.assertFalse(session.resolve(prediction))
            self.assertEqual(session.transcript.entries, ["YES"] * expected)

    def test_continuous_motion_past_limit_requires_quiet_before_new_event(self):
        session = RecognitionSession(Mode.AUTOMATIC, 30)
        session._motion = motion = MotionStub()
        motion.energy = .06
        states = []
        for now in range(0, 6900, 50):
            self.assertIsNone(session.feed(self.frame, now))
            states.append(session.state)
        self.assertIn(State.UNCERTAIN, states)
        self.assertIsNot(session.state, State.SIGNING)
        self.assertFalse(session.transcript.entries)
        motion.energy = 0
        for now in range(6900, 7500, 50):
            session.feed(self.frame, now)
        motion.energy = .06
        for now in range(7500, 7900, 50):
            session.feed(self.frame, now)
        self.assertIs(session.state, State.SIGNING)

    def test_transcript_edit_undo_clear_and_stale_event(self):
        transcript = Transcript()
        self.assertTrue(transcript.commit(1, "YES"))
        self.assertFalse(transcript.commit(1, "YES"))
        self.assertTrue(transcript.commit(2, "YES"))
        self.assertTrue(transcript.replace(0, " Hello "))
        self.assertFalse(transcript.replace(0, " "))
        self.assertEqual(transcript.entries, ["Hello", "YES"])
        transcript.undo()
        self.assertEqual(transcript.entries, ["Hello"])
        transcript.clear()
        self.assertFalse(transcript.commit(2, "YES"))
        self.assertTrue(transcript.commit(3, "YES"))

    def test_edit_input_is_separate_from_recognition_controls(self):
        session = RecognitionSession(Mode.MANUAL, 30)
        session.transcript.commit(1, "YES")
        interface = Interface(session, live=False)
        interface.controls(ord("e"))
        for key in (127, 127, 127, ord("q"), ord("u"), 13):
            self.assertFalse(interface.controls(key)[0])
        self.assertEqual(session.transcript.entries, ["qu"])
        self.assertTrue(interface.controls(ord("q"))[0])

    def test_native_frozen_inference_and_idle_quality_gate(self):
        torch.set_num_threads(1)
        engine = InferenceEngine()
        self.assertEqual(len(engine.glosses), 40)
        self.assertEqual(engine.threshold, .50)
        frames = tuple(TimedFrame.from_bgr(i*33, self.frame) for i in range(15))
        sample = Capture(1, frames, 30, 462, 462)
        result = engine.infer(sample)
        self.assertIs(result.state, State.UNCERTAIN)
        self.assertFalse(result.candidates)
        self.assertEqual(result.reason, "No clear signing motion")
        with torch.inference_mode():
            scores = engine.model(torch.zeros(3, 30, 197)).softmax(dim=1)
        self.assertEqual(tuple(scores.shape), (3, 40))
        torch.testing.assert_close(scores.sum(dim=1), torch.ones(3))

    def test_quality_gates_skip_classification_for_missing_hands_or_shoulders(self):
        engine = InferenceEngine()
        engine.model = Mock(side_effect=AssertionError("Low-quality input should not reach the classifier"))
        frames = tuple(TimedFrame.from_bgr(i*33, self.frame) for i in range(30))
        capture = Capture(2, frames, 30, 957, 957)
        selected = Sampling((0, 29), (5, 20), np.arange(30))
        without_hands = np.zeros((30, 197), dtype=np.float32)
        without_shoulders = without_hands.copy()
        without_shoulders[:, COORD_COUNT] = 1
        cases = (
            (without_hands, "Too few frames with visible hands"),
            (without_shoulders, "Keep both shoulders in frame"),
        )
        with patch("recognition.sampling_plan", return_value=selected):
            for sequence, reason in cases:
                with self.subTest(reason=reason), patch.object(engine, "encode", return_value=sequence):
                    result = engine.infer(capture)
                    self.assertIs(result.state, State.UNCERTAIN)
                    self.assertEqual(result.reason, reason)
                    self.assertFalse(result.candidates)
        engine.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
