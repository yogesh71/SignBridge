"""Hand detection experiments and motion-based clip window selection."""

from contextlib import ExitStack
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from hand_landmarks import DEFAULT_MODEL, FrameLandmarks, pack_landmarks
from phase3_features import BodyNormalizer, FRAME_COUNT, POSE_CONFIDENCE, POSE_MODEL, POSE_POINTS, resize_frame
from preprocess_dataset import FALLBACK_FPS, open_video


@dataclass(frozen=True)
class HandSettings:
    edge: int = 640
    detection: float = 0.5
    presence: float = 0.5
    tracking: float = 0.5
    video: bool = True
    correct_rgb: bool = True
    retry: bool = False
    wrist_gate: bool = False


EXPERIMENTS = {
    "baseline": HandSettings(),
    "thresholds": HandSettings(detection=0.35, presence=0.4, tracking=0.4),
    "small": HandSettings(edge=384),
    "native": HandSettings(edge=1280),
    "image": HandSettings(video=False),
    "image_thresholds": HandSettings(detection=0.35, presence=0.4, tracking=0.4, video=False),
    "center_retry": HandSettings(retry=True),
    "wrist_gated_retry": HandSettings(retry=True, wrist_gate=True),
    "bgr_control": HandSettings(correct_rgb=False),
}


def create_hand_task(settings: HandSettings, *, video: bool):
    vision = mp.tasks.vision
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(DEFAULT_MODEL), delegate=mp.tasks.BaseOptions.Delegate.CPU
        ),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=settings.detection,
        min_hand_presence_confidence=settings.presence,
        min_tracking_confidence=settings.tracking,
    ))


def scale_frame(frame: np.ndarray, edge: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if max(height, width) <= edge:
        return frame
    scale = edge / max(height, width)
    return cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


class QualityHands:
    def __init__(self, settings: HandSettings) -> None:
        self.settings = settings

    def __enter__(self) -> "QualityHands":
        with ExitStack() as stack:
            self._task = stack.enter_context(create_hand_task(self.settings, video=self.settings.video))
            if self.settings.retry:
                self._retry = stack.enter_context(create_hand_task(
                    HandSettings(detection=0.4, presence=0.45, video=False), video=False
                ))
            self._resources = stack.pop_all()
        return self

    def __exit__(self, *_exc):
        self._resources.close()

    def extract(
        self, bgr: np.ndarray, timestamp_ms: int, *, pose: tuple[np.ndarray, np.ndarray] | None = None
    ) -> FrameLandmarks:
        bgr = scale_frame(bgr, self.settings.edge)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if self.settings.correct_rgb else bgr
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.settings.video:
            result = self._task.detect_for_video(image, timestamp_ms)
        else:
            result = self._task.detect(image)
        can_retry = not self.settings.wrist_gate or (pose is not None and pose[1][5:7].any())
        if self.settings.retry and not result.hand_landmarks and can_retry:
            width = rgb.shape[1]
            inset = width // 8
            if inset:
                crop = np.ascontiguousarray(rgb[:, inset:width - inset])
                retry = self._retry.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                span = crop.shape[1] / width
                for hand in retry.hand_landmarks:
                    for point in hand:
                        point.x = point.x * span + inset / width
                        point.z *= span
                if self.settings.wrist_gate:
                    keep = []
                    for index, (hand, categories) in enumerate(zip(retry.hand_landmarks, retry.handedness)):
                        if categories and hand:
                            side = max(categories, key=lambda category: category.score).category_name
                            if wrist_matches(hand[0], side, pose, bgr.shape[0] / bgr.shape[1]):
                                keep.append(index)
                    retry.hand_landmarks = [retry.hand_landmarks[index] for index in keep]
                    retry.handedness = [retry.handedness[index] for index in keep]
                result = retry
        return pack_landmarks(result)


def wrist_matches(wrist, side: str, pose: tuple[np.ndarray, np.ndarray] | None, aspect: float) -> bool:
    if pose is None or side not in ("Left", "Right"):
        return False
    points, visible = pose
    slot = 5 if side == "Left" else 6
    if not visible[slot]:
        return False
    axes = np.array([1, aspect])
    width = np.linalg.norm((points[1, :2] - points[2, :2]) * axes) if visible[1:3].all() else 0.25
    radius = np.clip(0.28 * width, 0.055, 0.11)
    delta = (np.array([wrist.x, wrist.y]) - points[slot, :2]) * axes
    return bool(np.linalg.norm(delta) <= radius)


class MotionTrace:
    """Build a hand-detector-independent motion signal for a buffered clip."""

    def __init__(self, fps: float) -> None:
        self.lag = max(1, round(fps * 0.10))
        self._gray: list[np.ndarray] = []
        self.values: list[float] = []

    def append(self, bgr: np.ndarray) -> None:
        thumbnail = cv2.resize(bgr, (96, 72), interpolation=cv2.INTER_AREA)[6:65, 10:86]
        gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY).astype(np.int16)
        prior = self._gray[len(self.values) % self.lag] if len(self._gray) == self.lag else None
        if prior is None:
            self._gray.append(gray)
            energy = 0.0
        else:
            self._gray[len(self.values) % self.lag] = gray
            difference = gray - prior
            energy = float(np.mean(np.abs(difference - np.median(difference)) > 16))
        self.values.append(energy)


def scan_motion(path):
    capture = open_video(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else FALLBACK_FPS
        trace = MotionTrace(fps)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            trace.append(frame)
    finally:
        capture.release()
    if not trace.values:
        raise ValueError("Video has no decodable frames.")
    return np.asarray(trace.values), fps


def active_window(motion: np.ndarray, fps: float) -> tuple[int, int] | None:
    """Find a sustained motion envelope, including holds between movement bursts."""
    if len(motion) < max(4, round(0.3 * fps)):
        return None
    width = min(len(motion), max(1, round(0.12 * fps)))
    smooth = np.convolve(motion, np.ones(width) / width, mode="same")
    floor, peak = np.quantile(smooth, [0.2, 0.9])
    if peak < 0.009 or peak - floor < 0.005:
        return None
    moving = smooth > max(0.006, floor + 0.27 * (peak - floor))
    edges = np.flatnonzero(np.diff(np.r_[False, moving, False]))
    runs = [(start, end) for start, end in edges.reshape(-1, 2)
            if end - start >= max(2, round(0.13 * fps))]
    if not runs:
        return None
    return max(0, int(runs[0][0]) - round(0.10 * fps)), int(runs[-1][1]) - 1


def sampling_window(length: int, active: tuple[int, int] | None, fps: float) -> tuple[int, int]:
    """Trim only outer idle periods, adding margin and keeping at least 60% of the clip."""
    if active is None:
        return 0, length - 1
    margin = round(0.30 * fps)
    cap = int(0.20 * length)
    start = max(0, min(active[0] - margin, cap))
    end = min(length - 1, max(active[1] + margin, length - 1 - cap))
    return start, end


def indices_for(window: tuple[int, int]) -> np.ndarray:
    return np.rint(np.linspace(*window, FRAME_COUNT)).astype(np.int64)


def in_window(indices: np.ndarray, window: tuple[int, int] | None) -> np.ndarray:
    if window is None:
        return np.zeros(indices.shape, dtype=bool)
    return (indices >= window[0]) & (indices <= window[1])


def read_source_frames(path, indices: np.ndarray, edge: int) -> dict[int, np.ndarray]:
    """Decode requested frames in order and fit the longest edge without upscaling."""
    selected = set(indices.tolist())
    capture = open_video(path)
    frames = {}
    try:
        for index in range(int(max(selected)) + 1):
            if not capture.grab():
                raise ValueError(f"Could not decode through frame {index}.")
            if index in selected:
                ok, frame = capture.retrieve()
                if not ok or frame is None or frame.size == 0:
                    raise ValueError(f"Could not retrieve frame {index}.")
                frames[index] = scale_frame(frame, edge)
    finally:
        capture.release()
    return frames


class QualityFeatureExtractor:
    """Phase 3.1 frame encoder for offline clips and future buffered webcam input."""

    def __init__(self, settings: HandSettings) -> None:
        self.settings = settings

    def __enter__(self) -> "QualityFeatureExtractor":
        vision = mp.tasks.vision
        self.normalizer = BodyNormalizer()
        with ExitStack() as stack:
            self.hands = stack.enter_context(QualityHands(self.settings))
            self.pose = stack.enter_context(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(POSE_MODEL), delegate=mp.tasks.BaseOptions.Delegate.CPU
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                )
            ))
            self._resources = stack.pop_all()
        return self

    def __exit__(self, *_exc):
        self._resources.close()

    def extract(self, frame: np.ndarray, timestamp_ms: int, *, input_mirrored: bool = False) -> np.ndarray:
        if input_mirrored:
            frame = cv2.flip(frame, 1)
        body_frame = resize_frame(frame)
        rgb = cv2.cvtColor(body_frame, cv2.COLOR_BGR2RGB)
        result = self.pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        points = np.zeros((len(POSE_POINTS), 3), dtype=np.float32)
        present = np.zeros(len(POSE_POINTS), dtype=bool)
        if result.pose_landmarks:
            for slot, index in enumerate(POSE_POINTS.values()):
                point = result.pose_landmarks[0][index]
                xyz = (point.x, point.y, point.z)
                if (
                    point.visibility is not None and point.visibility >= POSE_CONFIDENCE
                    and point.presence is not None and point.presence >= POSE_CONFIDENCE
                    and np.isfinite(xyz).all()
                ):
                    points[slot] = xyz
                    present[slot] = True
        self.last_hands = self.hands.extract(frame, timestamp_ms, pose=(points, present))
        return self.normalizer.encode(self.last_hands, points, present, body_frame.shape)
