"""Buffered Phase 6 recognition, independent of capture and display."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import mediapipe as mp
import numpy as np
import torch

from evaluate_models import validate_freeze
from hand_quality import (
    HandSettings, MotionTrace, QualityFeatureExtractor, active_window, indices_for, sampling_window, scale_frame,
)
from phase3_features import COORD_COUNT, HAND_POINTS, valid_sequences
from sign_models import load_checkpoint
from train_models import ROOT, digest


FROZEN = ROOT / "outputs" / "models_phase5" / "final"


class State(str, Enum):
    IDLE = "Idle"
    SIGNING = "Signing"
    PROCESSING = "Processing"
    RECOGNIZED = "Recognized"
    UNCERTAIN = "Uncertain"


class Mode(str, Enum):
    MANUAL = "manual"
    AUTOMATIC = "auto"


@dataclass(frozen=True)
class TimedFrame:
    timestamp_ms: int
    image: np.ndarray
    thumbnail: np.ndarray
    raw: np.ndarray | None = None

    @classmethod
    def from_bgr(cls, timestamp_ms: int, bgr: np.ndarray, edge: int = 640, *, record_raw: bool = False):
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
            raise ValueError("Expected a nonempty uint8 BGR frame.")
        thumbnail = cv2.resize(bgr, (96, 72), interpolation=cv2.INTER_AREA)
        image = scale_frame(bgr, edge)
        source = bgr.copy() if image is bgr or record_raw else None
        return cls(timestamp_ms, source if image is bgr else image, thumbnail, source if record_raw else None)


@dataclass(frozen=True)
class Capture:
    event_id: int
    frames: tuple[TimedFrame, ...]
    fps: float
    boundary_ms: int
    finish_ms: int
    live: bool = False
    controls: str = "direct"
    rejection: str = ""


@dataclass(frozen=True)
class Candidate:
    gloss: str
    score: float


@dataclass(frozen=True)
class Prediction:
    event_id: int
    state: State
    candidates: tuple[Candidate, ...] = ()
    reason: str = ""
    hands: int = 0
    stable_votes: int = 0
    preprocessing_ms: float = 0.0
    landmarks_ms: float = 0.0
    model_ms: float = 0.0
    total_ms: float = 0.0

    @property
    def gloss(self) -> str | None:
        return self.candidates[0].gloss if self.state is State.RECOGNIZED and self.candidates else None


@dataclass(frozen=True)
class Sampling:
    window: tuple[int, int]
    active: tuple[int, int] | None
    indices: np.ndarray
    source_grid: np.ndarray | None = None


@dataclass(frozen=True)
class AttemptDetails:
    sampling: Sampling | None = None
    sequence: np.ndarray | None = None
    scores_diagnostic_only: bool = False
    error: str | None = None


def uniform_time_grid(frames: tuple[TimedFrame, ...]) -> np.ndarray:
    """Choose the nearest actual frame for each position on a regular capture clock."""
    times = np.asarray([frame.timestamp_ms for frame in frames])
    targets = np.linspace(times[0], times[-1], len(times))
    right = np.searchsorted(times, targets).clip(0, len(times) - 1)
    left = (right - 1).clip(0)
    return np.where(targets - times[left] <= times[right] - targets, left, right)


def sampling_plan(frames: tuple[TimedFrame, ...], fps: float, *, trim: bool, live: bool = False) -> Sampling:
    if not frames:
        raise ValueError("Cannot sample an empty frame buffer.")
    trace = MotionTrace(fps)
    grid = uniform_time_grid(frames) if live else np.arange(len(frames))
    for index in grid:
        trace.append(frames[index].thumbnail)
    active = active_window(np.asarray(trace.values), fps)
    window = sampling_window(len(frames), active, fps) if trim else (0, len(frames) - 1)
    return Sampling(window, active, grid[indices_for(window)], grid if live else None)


def stability_views(sequence: np.ndarray) -> np.ndarray:
    """Score the exact input and two small, order-preserving endpoint shifts."""
    n = len(sequence)
    slightly_later = indices_for((1, n - 1))
    slightly_earlier = indices_for((0, n - 2))
    return np.stack((sequence, sequence[slightly_later], sequence[slightly_earlier]))


def prediction_decision(scores: np.ndarray, threshold: float) -> tuple[State, int, str]:
    winner = int(scores[0].argmax())
    votes = int(np.count_nonzero(scores.argmax(axis=1) == winner))
    if scores[0, winner] < threshold:
        return State.UNCERTAIN, votes, "Below the confidence threshold"
    if votes < 2:
        return State.UNCERTAIN, votes, "Prediction changed across temporal views"
    return State.RECOGNIZED, votes, ""


def elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1e6


class InferenceEngine:
    """Load the frozen artifact, then score completed timestamped capture windows."""

    def __init__(self, directory: Path = FROZEN) -> None:
        frozen = validate_freeze(directory)
        self.model, checkpoint = load_checkpoint(directory / "model.pt")
        config = json.loads((directory / "preprocessing_config.json").read_text())
        mapping = json.loads((directory / "class_mapping.json").read_text())
        if (
            frozen["preprocessing"] != "phase3.1" or checkpoint["preprocessing"] != "phase3.1"
            or checkpoint["experiment"] != frozen["run"] or config != checkpoint["preprocessing_config"]
            or mapping != checkpoint["class_mapping"] or sorted(mapping.values()) != list(range(40))
            or (config["frames"], config["feature_count"]) != (30, 197)
        ):
            raise ValueError("Frozen model, class mapping, and Phase 3.1 configuration do not agree.")
        for group, base in (
            ("implementation_sha256", ROOT), ("phase31_implementation_sha256", ROOT),
            ("models_sha256", ROOT / "models"),
        ):
            for name, expected in config[group].items():
                if digest(base / name) != expected:
                    raise ValueError(f"Frozen preprocessing dependency differs: {name}")
        if config["versions"] != {"mediapipe": mp.__version__, "opencv": cv2.__version__, "numpy": np.__version__}:
            raise ValueError("Use the project environment matching frozen preprocessing versions.")
        self.config = config
        self.glosses = [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
        self.threshold = frozen["operating_point"]["threshold"]
        self.settings = HandSettings(**config["phase31"]["hand_settings"])
        self.edge = max(config["max_frame_edge"], self.settings.edge)
        self.trim = config["phase31"]["choice"]["trim"]
        self.minimum_hands = config["phase31"]["insufficient_coverage_frames"]

    def encode(self, capture: Capture, sampling: Sampling) -> np.ndarray:
        source_start = capture.frames[0].timestamp_ms
        vectors = {}
        with QualityFeatureExtractor(self.settings) as extractor:
            for index in np.unique(sampling.indices):
                frame = capture.frames[index]
                vectors[index] = extractor.extract(frame.image, frame.timestamp_ms - source_start)
        sequence = np.stack([vectors[index] for index in sampling.indices])
        if not valid_sequences(sequence):
            raise ValueError("Extracted features violate the frozen shape or mask contract.")
        return sequence

    def infer(self, capture: Capture) -> Prediction:
        return self.analyze(capture)[0]

    def analyze(self, capture: Capture, *, diagnostics: bool = False) -> tuple[Prediction, AttemptDetails]:
        start = perf_counter_ns()
        reason = capture.rejection
        if len(capture.frames) < 8 or capture.frames[-1].timestamp_ms - capture.frames[0].timestamp_ms < 250:
            reason = reason or "Capture is too short"
        if not capture.frames or (reason and not diagnostics):
            return (Prediction(capture.event_id, State.UNCERTAIN, reason=reason, total_ms=elapsed_ms(start)),
                    AttemptDetails())
        sampling = sampling_plan(capture.frames, capture.fps, trim=self.trim, live=capture.live)
        prep = elapsed_ms(start)
        if sampling.active is None:
            reason = reason or "No clear signing motion"
        if reason and not diagnostics:
            return (Prediction(capture.event_id, State.UNCERTAIN, reason=reason, preprocessing_ms=prep,
                               total_ms=elapsed_ms(start)), AttemptDetails(sampling))
        phase_start = perf_counter_ns()
        try:
            sequence = self.encode(capture, sampling)
        except (RuntimeError, ValueError, cv2.error) as error:
            if not diagnostics:
                raise
            return (Prediction(capture.event_id, State.UNCERTAIN, reason=reason or "Landmark processing failed",
                               preprocessing_ms=prep, landmarks_ms=elapsed_ms(phase_start), total_ms=elapsed_ms(start)),
                    AttemptDetails(sampling, error=str(error)))
        landmarks = elapsed_ms(phase_start)
        visible = sequence[:, COORD_COUNT:COORD_COUNT + HAND_POINTS].any(axis=1)
        hands = int(visible.sum())
        if hands < self.minimum_hands or len(np.unique(sampling.indices[visible])) < 4:
            reason = reason or "Too few frames with visible hands"
        if np.count_nonzero(sequence[:, -1]) < 15:
            reason = reason or "Keep both shoulders in frame"
        if reason and not diagnostics:
            return (Prediction(capture.event_id, State.UNCERTAIN, reason=reason, hands=hands,
                               preprocessing_ms=prep, landmarks_ms=landmarks, total_ms=elapsed_ms(start)),
                    AttemptDetails(sampling, sequence))
        phase_start = perf_counter_ns()
        try:
            with torch.inference_mode():
                scores = self.model(torch.from_numpy(stability_views(sequence))).softmax(dim=1).numpy()
        except (RuntimeError, ValueError) as error:
            if not diagnostics:
                raise
            return (Prediction(capture.event_id, State.UNCERTAIN, reason=reason or "Model scoring failed",
                               hands=hands, preprocessing_ms=prep, landmarks_ms=landmarks,
                               model_ms=elapsed_ms(phase_start), total_ms=elapsed_ms(start)),
                    AttemptDetails(sampling, sequence, error=str(error)))
        model_time = elapsed_ms(phase_start)
        state, votes, filter_reason = prediction_decision(scores, self.threshold)
        if reason:
            state = State.UNCERTAIN
        top = np.argsort(-scores[0], kind="stable")[:3]
        candidates = tuple(Candidate(self.glosses[index], float(scores[0, index])) for index in top)
        return (Prediction(capture.event_id, state, candidates, reason or filter_reason, hands, votes,
                           prep, landmarks, model_time, elapsed_ms(start)),
                AttemptDetails(sampling, sequence, scores_diagnostic_only=bool(reason)))


class Transcript:
    """Editable entries, with recognition commits idempotent by capture event."""

    def __init__(self) -> None:
        self.entries: list[str] = []
        self._last_committed = 0

    def commit(self, event_id: int, gloss: str) -> bool:
        if event_id <= self._last_committed:
            return False
        self._last_committed = event_id
        self.entries.append(gloss)
        return True

    def replace(self, index: int, value: str) -> bool:
        text = value.strip()
        if not text or not 0 <= index < len(self.entries):
            return False
        self.entries[index] = text
        return True

    def undo(self) -> None:
        if self.entries:
            self.entries.pop()

    def clear(self) -> None:
        self.entries.clear()


class RecognitionSession:
    """Turn motion or explicit controls into bounded, single-commit sign events."""

    def __init__(
        self, mode: Mode, fps: float, *, edge: int = 640, live: bool = False,
        record_raw: bool = False, timed: bool = False, take_seconds: float = 2.8, track_attempts: bool = False,
    ) -> None:
        if not np.isfinite(fps) or not 1 <= fps <= 120:
            raise ValueError("Provide a plausible positive camera or video FPS.")
        self.mode, self.fps, self.edge, self.live = mode, fps, edge, live
        if not 1 <= take_seconds <= 4.5:
            raise ValueError("Choose a timed capture duration between 1 and 4.5 seconds.")
        self.record_raw = record_raw
        self.track_attempts = track_attempts
        self.timed = timed
        self.take_ms = round(take_seconds * 1000)
        self._countdown_until: int | None = None
        self._take_until: int | None = None
        self.state = State.IDLE
        self.transcript = Transcript()
        self.result: Prediction | None = None
        self._motion = MotionTrace(fps)
        self._pre_roll: deque[TimedFrame] = deque(maxlen=min(60, round(0.35 * fps) + 3))
        self._capturing: list[TimedFrame] = []
        self._latest: TimedFrame | None = None
        self._onset: int | None = None
        self._quiet_since: int | None = None
        self._last_motion = 0
        self._start = 0
        self._armed = True
        self._event_id = 0
        self._pending: int | None = None
        self._result_until = 0

    def set_mode(self, mode: Mode) -> bool:
        if self.state in (State.SIGNING, State.PROCESSING):
            return False
        self.mode = mode
        self.state = State.IDLE
        self._onset = self._quiet_since = None
        self._countdown_until = None
        self._armed = True
        self._motion = MotionTrace(self.fps)
        return True

    def _start_event(self, now: int, frames: list[TimedFrame]) -> None:
        self._event_id += 1
        self._start = self._last_motion = now
        self._capturing = frames
        self.result = None
        self.state = State.SIGNING

    @property
    def countdown_ms(self) -> int:
        if self._countdown_until is None or self._latest is None:
            return 0
        return max(0, self._countdown_until - self._latest.timestamp_ms)

    def _finish(self, boundary: int, now: int, rejection: str = "") -> Capture:
        frames = tuple(self._capturing)
        span = frames[-1].timestamp_ms - frames[0].timestamp_ms
        fps = float(np.clip((len(frames) - 1) * 1000 / span, 1, 120)) if self.live and span else self.fps
        controls = "auto" if self.mode is Mode.AUTOMATIC else ("timed" if self.timed else "direct")
        capture = Capture(self._event_id, frames, fps, boundary, now, self.live, controls, rejection)
        self._capturing.clear()
        self._pending = capture.event_id
        self._onset = None
        self._take_until = None
        self.state = State.PROCESSING
        return capture

    def toggle_manual(self, timestamp_ms: int | None = None) -> Capture | None:
        if self.mode is not Mode.MANUAL or self._latest is None or self.state is State.PROCESSING:
            return None
        now = self._latest.timestamp_ms
        if self.timed:
            if self.state is State.SIGNING:
                return None
            if self._countdown_until is not None:
                self._countdown_until = None
            else:
                self.result = None
                self.state = State.IDLE
                self._countdown_until = max(now, timestamp_ms or now) + 1200
            return None
        if self.state is State.SIGNING:
            boundary = max(now, timestamp_ms) if timestamp_ms is not None else now
            return self._finish(boundary, boundary)
        self._start_event(now, [self._latest])
        return None

    def end_video(self) -> Capture | None:
        """Resolve a finite replay without inventing trailing quiet frames."""
        if self.live or self.state is not State.SIGNING or self._latest is None:
            return None
        now = self._latest.timestamp_ms
        if self.mode is Mode.MANUAL:
            return self._finish(now, now)
        return self._finish(self._last_motion, now, "Replay ended before a quiet sign boundary")

    def feed(self, bgr: np.ndarray, timestamp_ms: int) -> Capture | None:
        if self._latest is not None and timestamp_ms <= self._latest.timestamp_ms:
            raise ValueError("Frame timestamps must increase.")
        frame = TimedFrame.from_bgr(timestamp_ms, bgr, self.edge, record_raw=self.record_raw)
        self._latest = frame
        self._pre_roll.append(frame)
        while self._pre_roll and timestamp_ms - self._pre_roll[0].timestamp_ms > 350:
            self._pre_roll.popleft()
        if self.state in (State.RECOGNIZED, State.UNCERTAIN) and timestamp_ms >= self._result_until:
            self.state = State.IDLE

        if self._countdown_until is not None and timestamp_ms >= self._countdown_until:
            self._countdown_until = None
            self._take_until = timestamp_ms + self.take_ms
            self._start_event(timestamp_ms, [frame])
            return None
        if self._take_until is not None and timestamp_ms >= self._take_until:
            return self._finish(self._take_until, timestamp_ms)

        if self.mode is Mode.AUTOMATIC:
            self._motion.append(frame.thumbnail)
            energy = self._motion.values[-1]
            # Dropping a whole lag cycle preserves MotionTrace's ring indexing.
            if len(self._motion.values) >= 2 * self._motion.lag:
                del self._motion.values[:self._motion.lag]
            if energy < 0.008:
                self._quiet_since = timestamp_ms if self._quiet_since is None else self._quiet_since
                if timestamp_ms - self._quiet_since >= 450:
                    self._armed = True
            else:
                self._quiet_since = None
        else:
            energy = 0.0

        if self.state is State.SIGNING:
            self._capturing.append(frame)
            too_long = timestamp_ms - self._start >= 5_000 or len(self._capturing) >= 420
            if self.mode is Mode.AUTOMATIC:
                if energy >= 0.008:
                    self._last_motion = timestamp_ms
                elif timestamp_ms - self._last_motion >= 480:
                    return self._finish(self._last_motion, timestamp_ms)
            if too_long:
                self._armed = False
                reason = "No clear end before the capture limit"
                if self.record_raw or self.track_attempts:
                    return self._finish(timestamp_ms, timestamp_ms, reason)
                self._capturing.clear()
                self._onset = None
                self.result = Prediction(self._event_id, State.UNCERTAIN, reason=reason)
                self._result_until = timestamp_ms + 1600
                self.state = State.UNCERTAIN
        elif self.mode is Mode.AUTOMATIC and self._armed and self.state is not State.PROCESSING:
            if energy >= 0.012:
                self._onset = timestamp_ms if self._onset is None else self._onset
                if timestamp_ms - self._onset >= 100:
                    self._start_event(self._onset, list(self._pre_roll))
                    self._last_motion = timestamp_ms
            else:
                self._onset = None
        return None

    def resolve(self, result: Prediction) -> bool:
        if result.event_id != self._pending or result.state not in (State.RECOGNIZED, State.UNCERTAIN):
            return False
        self._pending = None
        self.result = result
        self.state = result.state
        self._result_until = (self._latest.timestamp_ms if self._latest else 0) + 1600
        if result.gloss:
            self.transcript.commit(result.event_id, result.gloss)
        return True
