"""Shared per-frame feature schema for ASL Citizen clips and future webcam input."""

from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

from hand_landmarks import DEFAULT_MODEL, LANDMARK_COUNT, FrameLandmarks, HandLandmarkExtractor


POSE_MODEL = DEFAULT_MODEL.with_name("pose_landmarker_lite.task")
POSE_POINTS = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}
POSE_CONFIDENCE = 0.5
MAX_FRAME_EDGE = 640
FRAME_COUNT = 30
HAND_POINTS = 2 * LANDMARK_COUNT
POINT_COUNT = HAND_POINTS + len(POSE_POINTS)
COORD_COUNT = POINT_COUNT * 3
FEATURE_COUNT = COORD_COUNT + POINT_COUNT + 1
MIN_SHOULDER_WIDTH = 0.08
FALLBACK_SHOULDER_WIDTH = 0.35


def resize_frame(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    height, width = frame.shape[:2]
    shrink = min(1.0, MAX_FRAME_EDGE / max(height, width))
    if shrink == 1.0:
        return frame
    return cv2.resize(
        frame, (max(1, round(width * shrink)), max(1, round(height * shrink))),
        interpolation=cv2.INTER_AREA,
    )


class BodyNormalizer:
    """Center and scale points around the visible shoulders in image space."""

    def __init__(self) -> None:
        self.anchor: tuple[np.ndarray, float] | None = None

    def encode(
        self,
        hands: FrameLandmarks,
        pose_xyz: NDArray[np.float32],
        pose_present: NDArray[np.bool_],
        image_shape: tuple[int, ...],
    ) -> NDArray[np.float32]:
        height, width = image_shape[:2]
        # MediaPipe x and y use different denominators. Express both in image-width units.
        axes = np.array([1, height / width, 1], dtype=np.float32)
        pose = pose_xyz * axes
        observed = False
        if pose_present[1:3].all():
            shoulders = pose[1:3]
            scale = float(np.linalg.norm(shoulders[0, :2] - shoulders[1, :2]))
            if scale >= MIN_SHOULDER_WIDTH:
                self.anchor = shoulders.mean(axis=0), scale
                observed = True
        origin, scale = self.anchor or (
            np.array([0.5, 0.5 * height / width, 0.0], dtype=np.float32),
            FALLBACK_SHOULDER_WIDTH,
        )

        hand_xyz = hands.coordinates.reshape(HAND_POINTS, 3) * axes
        hand_present = np.repeat(hands.presence, LANDMARK_COUNT) & np.isfinite(hand_xyz).all(axis=1)
        hand_xyz[:, :2] = (hand_xyz[:, :2] - origin[:2]) / scale
        # Hand depth is wrist-relative. Pose depth has its own origin.
        hand_xyz[:, 2] /= scale
        pose = (pose - origin) / scale

        present = np.concatenate((hand_present, pose_present))
        xyz = np.concatenate((hand_xyz, pose))
        xyz[~present] = 0
        output = np.empty(FEATURE_COUNT, dtype=np.float32)
        output[:COORD_COUNT] = xyz.ravel()
        output[COORD_COUNT:-1] = present
        output[-1] = observed
        return output


class UpperBodyFeatureExtractor:
    """Use one instance per clip or inference window with increasing timestamps."""

    def __init__(self, hand_model: Path = DEFAULT_MODEL, pose_model: Path = POSE_MODEL) -> None:
        self._resources = ExitStack()
        self._hand_model = hand_model
        self._pose_model = pose_model
        self._normalizer = BodyNormalizer()

    def __enter__(self) -> "UpperBodyFeatureExtractor":
        with ExitStack() as stack:
            self._hands = stack.enter_context(HandLandmarkExtractor(self._hand_model, video=True))
            self._pose = stack.enter_context(mp.tasks.vision.PoseLandmarker.create_from_options(
                mp.tasks.vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(self._pose_model), delegate=mp.tasks.BaseOptions.Delegate.CPU
                    ),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_poses=1,
                )
            ))
            self._resources = stack.pop_all()
        self._normalizer = BodyNormalizer()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._resources.close()

    def extract(
        self, frame_bgr: NDArray[np.uint8], timestamp_ms: int, *, input_mirrored: bool = False
    ) -> NDArray[np.float32]:
        frame_bgr = resize_frame(frame_bgr)
        if input_mirrored:
            frame_bgr = cv2.flip(frame_bgr, 1)

        hands = self._hands.extract(frame_bgr, timestamp_ms=timestamp_ms)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        pose_result = self._pose.detect_for_video(image, timestamp_ms)

        pose_xyz = np.zeros((len(POSE_POINTS), 3), dtype=np.float32)
        present = np.zeros(len(POSE_POINTS), dtype=np.bool_)
        if pose_result.pose_landmarks:
            landmarks = pose_result.pose_landmarks[0]
            for slot, index in enumerate(POSE_POINTS.values()):
                point = landmarks[index]
                xyz = (point.x, point.y, point.z)
                if (
                    point.visibility is not None and point.visibility >= POSE_CONFIDENCE
                    and point.presence is not None and point.presence >= POSE_CONFIDENCE
                    and np.isfinite(xyz).all()
                ):
                    pose_xyz[slot] = xyz
                    present[slot] = True
        return self._normalizer.encode(hands, pose_xyz, present, frame_bgr.shape)


def valid_sequences(array: np.ndarray) -> bool:
    """Validate the schema and enforce zero coordinates wherever the mask is absent."""
    if (
        array.ndim < 2 or array.shape[-2:] != (FRAME_COUNT, FEATURE_COUNT)
        or array.dtype != np.float32 or not np.isfinite(array).all()
    ):
        return False
    mask = array[..., COORD_COUNT:]
    if not ((mask == 0) | (mask == 1)).all():
        return False
    xyz = array[..., :COORD_COUNT].reshape(*array.shape[:-1], POINT_COUNT, 3)
    return not np.any(xyz[mask[..., :-1] == 0])
