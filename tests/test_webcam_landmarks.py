import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from hand_landmarks import DEFAULT_MODEL, FrameLandmarks, HandDetection
from webcam_landmarks import default_camera_index, draw_overlay, run_webcam


class WebcamTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((160, 201, 3), dtype=np.uint8)
        left = np.tile(np.array([0.25, 0.5, 0.0], dtype=np.float32), (21, 1))
        right = np.tile(np.array([0.6, 0.3, -0.2], dtype=np.float32), (21, 1))
        self.result = FrameLandmarks(
            np.stack([left, right]), np.array([True, True]),
            (HandDetection("Left", 0.9, left), HandDetection("Right", 0.9, right)),
        )

    def test_macos_default_uses_facetime_index_in_opencv_order(self):
        cameras = {"SPCameraDataType": [
            {"spcamera_model-id": "FaceTime HD Camera", "spcamera_unique-id": "EAB7"},
            {"spcamera_model-id": "iPhone18,3", "spcamera_unique-id": "6183"},
        ]}
        with patch("webcam_landmarks.sys.platform", "darwin"), patch("webcam_landmarks.subprocess.run") as run:
            run.return_value.stdout = json.dumps(cameras)
            self.assertEqual(default_camera_index(), 1)
            cameras["SPCameraDataType"].pop()
            run.return_value.stdout = json.dumps(cameras)
            self.assertEqual(default_camera_index(), 0)

    def test_macos_default_falls_back_when_camera_inventory_is_unavailable(self):
        with (
            patch("webcam_landmarks.sys.platform", "darwin"),
            patch("webcam_landmarks.subprocess.run", side_effect=OSError),
        ):
            self.assertEqual(default_camera_index(), 0)

    def test_camera_probe_waits_for_bgr_and_skips_mediapipe(self):
        with (
            patch("webcam_landmarks.cv2.VideoCapture") as video_capture,
            patch("webcam_landmarks.HandLandmarkExtractor") as factory,
            patch("webcam_landmarks.sleep"),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            capture = video_capture.return_value
            capture.isOpened.return_value = True
            capture.read.side_effect = [(True, self.frame[..., 0]), (True, self.frame)]
            capture.getBackendName.return_value = "AVFOUNDATION"
            run_webcam(1, DEFAULT_MODEL, mirrored=True, debug=False, probe=True)
            self.assertIn("Camera 1 (AVFOUNDATION): 201x160 BGR uint8 frame", stdout.getvalue())
            capture.release.assert_called_once()
            factory.assert_not_called()

    def test_open_camera_without_frames_times_out_and_releases(self):
        with (
            patch("webcam_landmarks.cv2.VideoCapture") as video_capture,
            patch("webcam_landmarks.monotonic_ns", side_effect=[0, 4_000_000_001]),
            patch("webcam_landmarks.HandLandmarkExtractor") as factory,
        ):
            capture = video_capture.return_value
            capture.isOpened.return_value = True
            capture.read.return_value = (False, None)
            with self.assertRaisesRegex(RuntimeError, "opened but delivered no BGR frames"):
                run_webcam(1, DEFAULT_MODEL, mirrored=True, debug=False)
            capture.release.assert_called_once()
            factory.assert_not_called()

    def test_mirror_moves_landmarks_but_preserves_labels_and_features(self):
        original_features = self.result.features.copy()
        for mirrored, expected_x in ((False, 50), (True, 150)):
            with self.subTest(mirrored=mirrored):
                with (
                    patch("webcam_landmarks.cv2.circle") as circle,
                    patch("webcam_landmarks.cv2.line") as line,
                    patch("webcam_landmarks.put_text") as text,
                ):
                    draw_overlay(self.frame, self.result, 30.0, mirrored=mirrored, debug=True)
                    self.assertEqual(circle.call_count, 42)
                    self.assertEqual(line.call_count, 42)
                    self.assertEqual(circle.call_args_list[0].args[1], (expected_x, 80))
                    labels = [call.args[1] for call in text.call_args_list]
                    self.assertEqual(labels[:2], ["Left", "Right"])
                    self.assertIn("FPS 30.0", labels[2])
                    self.assertIn("Features (126,)  |  Detections 2", labels)
                    self.assertIn("Left: wrist x=0.250 y=0.500 z=0.000", labels)
        np.testing.assert_array_equal(self.result.features, original_features)

    def test_camera_recovers_after_failed_read_and_releases_on_q(self):
        with (
            patch("webcam_landmarks.HandLandmarkExtractor") as factory,
            patch("webcam_landmarks.cv2.VideoCapture") as video_capture,
            patch("webcam_landmarks.cv2.imshow") as show,
            patch("webcam_landmarks.cv2.destroyAllWindows") as destroy,
            patch("webcam_landmarks.cv2.waitKey", return_value=ord("Q")),
            patch("webcam_landmarks.sleep"),
        ):
            extractor = factory.return_value.__enter__.return_value
            extractor.extract.return_value = self.result
            capture = video_capture.return_value
            capture.isOpened.return_value = True
            capture.read.side_effect = [(False, None), (True, self.frame)]
            run_webcam(0, DEFAULT_MODEL, mirrored=True, debug=False)
            self.assertIs(extractor.extract.call_args.args[0], self.frame)
            show.assert_called_once()
            capture.release.assert_called_once()
            destroy.assert_called_once()
            factory.return_value.__exit__.assert_called_once()

    def test_camera_open_failure_still_releases_capture(self):
        with (
            patch("webcam_landmarks.cv2.VideoCapture") as video_capture,
            patch("webcam_landmarks.HandLandmarkExtractor") as factory,
        ):
            capture = video_capture.return_value
            capture.isOpened.return_value = False
            with self.assertRaisesRegex(RuntimeError, "Could not open camera 0"):
                run_webcam(0, DEFAULT_MODEL, mirrored=True, debug=False)
            capture.release.assert_called_once()
            factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
