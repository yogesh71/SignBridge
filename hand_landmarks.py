"""MediaPipe hand landmarks for OpenCV image and video frames."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
HAND_ORDER = ("Left", "Right")
LANDMARK_COUNT = 21
VISION = mp.tasks.vision


@dataclass(frozen=True)
class HandDetection:
    handedness: str
    confidence: float
    landmarks: NDArray[np.float32]


@dataclass(frozen=True)
class FrameLandmarks:
    coordinates: NDArray[np.float32]  # (2, 21, 3), left then right
    presence: NDArray[np.bool_]  # (2,), in the same order
    detections: tuple[HandDetection, ...]

    @property
    def features(self) -> NDArray[np.float32]:
        """Return left XYZ triplets followed by right XYZ triplets, shape (126,)."""
        return self.coordinates.reshape(-1)


def pack_landmarks(result: VISION.HandLandmarkerResult) -> FrameLandmarks:
    """Assign detections to anatomical slots and keep both overlays on label collisions."""
    coordinates = np.zeros((len(HAND_ORDER), LANDMARK_COUNT, 3), dtype=np.float32)
    presence = np.zeros(len(HAND_ORDER), dtype=np.bool_)
    detections = []
    for categories, landmarks in zip(result.handedness, result.hand_landmarks):
        if not categories or len(landmarks) != LANDMARK_COUNT:
            continue
        best = max(categories, key=lambda category: category.score)
        if best.category_name not in HAND_ORDER:
            continue
        points = np.array([(point.x, point.y, point.z) for point in landmarks], dtype=np.float32)
        detections.append(HandDetection(best.category_name, best.score, points))

    for detection in sorted(detections, key=lambda hand: hand.confidence, reverse=True):
        slot = HAND_ORDER.index(detection.handedness)
        if not presence[slot]:
            coordinates[slot] = detection.landmarks
            presence[slot] = True

    return FrameLandmarks(coordinates, presence, tuple(detections))


class HandLandmarkExtractor:
    """Detect up to two hands from BGR frames with optional video tracking."""

    def __init__(self, model_path: Path = DEFAULT_MODEL, *, video: bool = False) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Hand Landmarker model missing at {model_path}. See README.md.")
        self._video = video
        self._landmarker = VISION.HandLandmarker.create_from_options(
            VISION.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(model_path), delegate=mp.tasks.BaseOptions.Delegate.CPU
                ),
                running_mode=VISION.RunningMode.VIDEO if video else VISION.RunningMode.IMAGE,
                num_hands=2,
            )
        )

    def __enter__(self) -> "HandLandmarkExtractor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self._landmarker.close()

    def extract(
        self,
        frame_bgr: NDArray[np.uint8],
        *,
        timestamp_ms: int | None = None,
        input_mirrored: bool = False,
    ) -> FrameLandmarks:
        """Process a frame. Video calls need increasing millisecond timestamps.

        Set input_mirrored if the source pixels were already mirrored. The output
        always uses the unmirrored image coordinates and the subject's handedness.
        """
        if self._video != (timestamp_ms is not None):
            raise ValueError("Supply timestamp_ms for video mode only.")
        if input_mirrored:
            frame_bgr = cv2.flip(frame_bgr, 1)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if timestamp_ms is None:
            result = self._landmarker.detect(image)
        else:
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        return pack_landmarks(result)
